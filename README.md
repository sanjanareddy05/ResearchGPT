# 📚 ResearchGPT

ResearchGPT is a Retrieval-Augmented Generation (RAG) system that enables semantic search and question answering across research papers using LangChain, FAISS, Sentence Transformers, Groq, and Llama 3.

## Features

* Upload and analyze research papers in PDF format
* Semantic search using vector embeddings
* Retrieval-Augmented Generation (RAG)
* Context-aware question answering with Llama 3
* Source citations with page references
* Interactive Streamlit interface
* Multi-document support

## Tech Stack

* Python
* LangChain
* FAISS
* Sentence Transformers
* Groq API
* Llama 3
* Streamlit

## Project Architecture

PDF Documents
↓
Document Loading
↓
Text Chunking
↓
Sentence Transformer Embeddings
↓
FAISS Vector Database
↓
Retriever
↓
Llama 3 (Groq)
↓
Answer Generation with Sources

## Installation

1. Clone the repository

```bash
git clone <your-github-link>
cd ResearchGPT
```

2. Create virtual environment

```bash
python -m venv venv
venv\Scripts\activate
```

3. Install dependencies

```bash
pip install -r requirements.txt
```

4. Add Groq API Key

Create a `.env` file:

```env
GROQ_API_KEY=your_api_key
```

5. Build Vector Index

```bash
python build_index.py
```

6. Run Application

```bash
streamlit run app.py
```

## Example Questions

* What is the main contribution of this paper?
* Summarize the methodology used.
* What are the limitations discussed?
* Explain the results section.