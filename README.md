# YouTube RAG Chatbot

Ask questions about any YouTube video using RAG (Retrieval-Augmented Generation) with Llama 3.3 via Groq, FAISS, and HuggingFace embeddings.

## Features
- Fetches transcript from any YouTube video.
- Splits and embeds text using `all-MiniLM-L6-v2`.
- Stores chunks in FAISS for fast similarity search.
- Uses Llama 3.3 70B (Groq) to answer questions only  from the video transcript.

## Setup

1. Clone the repo.
2. Create a virtual environment (optional but recommended).
3. Install dependencies:
   ```bash
   pip install -r requirements.txt