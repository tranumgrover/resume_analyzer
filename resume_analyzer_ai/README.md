# AI Resume Analyzer

A polished AI/ML mini-project built with Python and Streamlit.

## Features
- Upload resume PDF
- Paste job description
- ATS-style match score
- TF-IDF + cosine similarity matching
- Missing keyword analysis
- Predicted role based on resume content
- Improvement suggestions
- Animated aesthetic UI

## Folder structure
```
resume_analyzer_ai/
│── app.py
│── requirements.txt
│── README.md
```

## Setup
```bash
pip install -r requirements.txt
streamlit run app.py
```

## How it works
1. Extracts text from uploaded resume PDF.
2. Cleans and preprocesses resume + job description text.
3. Converts both into TF-IDF vectors.
4. Uses cosine similarity to compute resume-job match score.
5. Shows matched skills, missing keywords, role prediction, and suggestions.

## Viva keywords
- Natural Language Processing
- Machine Learning
- TF-IDF Vectorization
- Cosine Similarity
- PDF Parsing
- ATS-style Resume Matching

## Sample teacher explanation
"This project analyzes a candidate's resume against a job description using NLP and ML techniques. It parses PDF text, vectorizes both texts using TF-IDF, computes cosine similarity for match scoring, identifies missing skills, and gives suggestions for improvement through an interactive dashboard."
