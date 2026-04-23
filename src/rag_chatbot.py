# src/rag_chatbot.py
import os
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser


load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("Please set GROQ_API_KEY in .env file")

def get_transcript(video_id: str, languages=['en']) -> str:
    """Fetching transcript from YT video."""
    try:
        ytt_api = YouTubeTranscriptApi()
        transcript_data = ytt_api.fetch(video_id, languages=languages)
        transcript_list = transcript_data.to_raw_data()
        transcript = " ".join(chunk["text"] for chunk in transcript_list)
        return transcript
    except Exception as e:
        raise RuntimeError(f"Failed to get transcript: {e}")

def create_vector_store(transcript: str, chunk_size=1000, chunk_overlap=200):
    """Split transcript, embed, and return a FAISS vector store."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = splitter.create_documents([transcript])
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store

def build_rag_chain(video_id: str):
    """Complete RAG chain: fetch transcript -> vector store -> retriever -> LLM chain."""
    transcript = get_transcript(video_id)
    vector_store = create_vector_store(transcript)
    retriever = vector_store.as_retriever(
        search_type="similarity", search_kwargs={"k": 4}
    )

    llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=GROQ_API_KEY)

    prompt = PromptTemplate(
        template="""
        You are a helpful assistant.
        Answer ONLY from the provided transcript context.
        If the context is insufficient, just say "I don't know".

        Context:
        {context}

        Question: {question}
        """
    )

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    parallel_chain = RunnableParallel({
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough()
    })

    chain = parallel_chain | prompt | llm | StrOutputParser()
    return chain



if __name__ == "__main__":
    video_url_or_id = input("Enter YouTube video ID or full URL: ")
    if "youtube.com" in video_url_or_id or "youtu.be" in video_url_or_id:
        if "v=" in video_url_or_id:
            video_id = video_url_or_id.split("v=")[1].split("&")[0]
        else:
            video_id = video_url_or_id.split("/")[-1].split("?")[0]
    else:
        video_id = video_url_or_id

    print(f"\nProcessing video {video_id}...")
    try:
        chain = build_rag_chain(video_id)
        print("Ready! Ask questions about the video (type 'exit' to quit).")
        while True:
            question = input("\nYour question: ")
            if question.lower() in ["exit", "quit"]:
                break
            answer = chain.invoke(question)
            print(f"\nAnswer: {answer}")
    except Exception as e:
        print(f"Error: {e}")