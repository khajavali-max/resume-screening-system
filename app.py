import streamlit as st
import pdfplumber
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("AI Resume Screening System")

uploaded_file = st.file_uploader("Upload Resume PDF", type="pdf")

job_description = st.text_area("Paste Job Description")

if uploaded_file and job_description:

    with pdfplumber.open(uploaded_file) as pdf:
        resume_text = ""
        for page in pdf.pages:
            resume_text += page.extract_text() or ""

    resume_text = re.sub(r"[^a-zA-Z ]", "", resume_text.lower())
    job_description = re.sub(r"[^a-zA-Z ]", "", job_description.lower())

    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform([resume_text, job_description])

    score = cosine_similarity(vectors[0], vectors[1])[0][0]

    ats_score = round(score * 100, 2)

    st.success(f"ATS Score: {ats_score}%")
