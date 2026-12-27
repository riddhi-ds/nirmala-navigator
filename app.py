import streamlit as st
import requests
import time
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("Nirmala Navigator")
st.write("Ask any question from your document.pdf")
st.caption("Runs 100% offline on your laptop using llama3.2 (3B). No cloud, no paid API.")

@st.cache_resource
def load_chunks():
    reader = PdfReader("document.pdf")
    chunks = []
    pages = []
    for page_no, page in enumerate(reader.pages, start=1):
        t = page.extract_text()
        if not t:
            continue
        for i in range(0, len(t), 800):
            chunks.append(t[i:i+1000])
            pages.append(page_no)
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform(chunks)
    return chunks, pages, vectorizer, matrix

try:
    chunks, pages, vectorizer, matrix = load_chunks()
    st.success(f"PDF loaded: {len(chunks)} parts ready")
except Exception as e:
    st.error(f"PDF error: {e}")
    st.stop()

question = st.text_input("Your question:")

if st.button("Ask") and question:
    start = time.time()
    q_vec = vectorizer.transform([question])
    scores = cosine_similarity(q_vec, matrix)[0]
    top = scores.argsort()[-4:][::-1]
    context = ""
    for idx in top:
        context += f"\n[Page {pages[idx]}]\n{chunks[idx]}\n"
    prompt = f"""You are Nirmala Navigator. Answer ONLY using the passages below.
If the answer is not in the passages, say exactly: I don't know from this document.
Do not guess. Do not add outside information.
Mention the page number like (Page X) after each fact.

Passages:
{context}

Question: {question}
Answer:"""
    with st.spinner("Thinking on your laptop..."):
        try:
            r = requests.post("http://localhost:11434/api/generate",
                json={"model": "llama3.2", "prompt": prompt, "stream": False},
                timeout=300)
            answer = r.json().get("response", "No answer from model")
        except Exception as e:
            answer = f"Ollama error: {e}. Is Ollama running?"
    elapsed = round(time.time() - start, 1)
    st.subheader("Answer")
    st.write(answer)
    st.info(f"Response time: {elapsed} seconds")
    st.subheader("Source passages used")
    for idx in top:
        with st.expander(f"Page {pages[idx]} - relevance {round(float(scores[idx]), 3)}"):
            st.write(chunks[idx])