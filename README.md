# Nirmala Navigator

An AI-powered assistant that answers questions about Nirmala Memorial Foundation College of Commerce and Science using its official documents.

## How it works
- document.pdf is split into chunks and stored in a FAISS vector database
- When a user asks a question, the most relevant chunks are retrieved
- A local LLM (Ollama, llama3.2) generates the answer from those chunks
- Built with Streamlit

## Files
- app.py - main Streamlit application
- evaluate.py - evaluation script
- evaluation.csv - evaluation results
- document.pdf - source document
- Report.docx - project report

## Run locally
1. Install Ollama and pull the model: ollama pull llama3.2
2. pip install streamlit langchain faiss-cpu sentence-transformers
3. streamlit run app.py
