import csv, time, requests
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

QUESTIONS = [
("Easy","Who was leading IIT Bhilai when this curriculum committee was made?"),
("Easy","How do I know this curriculum is not from 2015?"),
("Easy","Which institute is this curriculum document for?"),
("Easy","What degree programme is described in this document?"),
("Easy","How many semesters are there in the BTech programme?"),
("Medium","What are the different categories of courses in the curriculum?"),
("Medium","How many total credits are required to complete the degree?"),
("Medium","Which mathematics courses are included in the first year?"),
("Medium","Which programming or computer science courses are mentioned?"),
("Medium","What physics courses are part of the curriculum?"),
("Medium","What is the role of electives in this curriculum?"),
("Medium","Are humanities or social science courses included? Give examples."),
("Medium","What laboratory courses are mentioned in the document?"),
("Hard","How are credits distributed across different course categories?"),
("Hard","What is the difference between core courses and elective courses in this document?"),
("Hard","Which courses are common for all branches in the first year?"),
("Hard","How does the curriculum change from first year to later years?"),
("Hard","What options does a student have to choose subjects according to interest?"),
("Hard","Does the document mention projects or internships? Explain."),
("Hard","What are the main objectives or philosophy of this curriculum?"),
("Unanswerable","What is the hostel fee for first year students?"),
("Unanswerable","What was the JEE Advanced cutoff rank for IIT Bhilai?"),
("Unanswerable","Who is the current placement officer of IIT Bhilai?"),
("Unanswerable","What is the mess menu on Monday?"),
("Trick","My friend says this curriculum is for IIT Bombay. Is he correct?"),
]

reader = PdfReader("document.pdf")
chunks, pages = [], []
for i, page in enumerate(reader.pages, start=1):
    text = page.extract_text() or ""
    for j in range(0, len(text), 700):
        part = text[j:j+800].strip()
        if part:
            chunks.append(part); pages.append(i)

print(f"PDF loaded: {len(chunks)} parts")
vectorizer = TfidfVectorizer(stop_words="english")
matrix = vectorizer.fit_transform(chunks)

with open("evaluation.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["No","Category","Question","Answer","Time_seconds","Pages_used","Correct_Yes_No"])
    for no, (cat, question) in enumerate(QUESTIONS, start=1):
        print(f"Question {no}/25 chal raha hai...")
        start = time.time()
        qv = vectorizer.transform([question])
        scores = cosine_similarity(qv, matrix)[0]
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
        try:
            r = requests.post("http://localhost:11434/api/generate",
                json={"model":"llama3.2","prompt":prompt,"stream":False}, timeout=300)
            answer = r.json().get("response","No answer from model")
        except Exception as e:
            answer = f"Ollama error: {e}"
        elapsed = round(time.time()-start,1)
        writer.writerow([no,cat,question,answer,elapsed,
                         ", ".join(str(pages[i]) for i in top),""])
        f.flush()
        print(f"  Ho gaya, {elapsed} seconds")

print("DONE! evaluation.csv ban gayi")