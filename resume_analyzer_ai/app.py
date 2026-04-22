import io
import re
from pathlib import Path

import pandas as pd
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="collapsed",
)


ROLE_KEYWORDS = {
    "Data Scientist": [
        "python", "pandas", "numpy", "machine learning", "deep learning", "tensorflow",
        "pytorch", "statistics", "data visualization", "sql", "scikit-learn", "nlp",
        "matplotlib", "power bi", "tableau"
    ],
    "Machine Learning Engineer": [
        "python", "machine learning", "deep learning", "tensorflow", "pytorch",
        "docker", "api", "deployment", "flask", "fastapi", "mlops", "aws",
        "feature engineering", "scikit-learn", "model serving"
    ],
    "Web Developer": [
        "html", "css", "javascript", "react", "node", "mongodb", "express",
        "api", "frontend", "backend", "git", "responsive design", "typescript"
    ],
    "Robotics / AI Engineer": [
        "python", "opencv", "ros", "arduino", "raspberry pi", "embedded systems",
        "computer vision", "sensor fusion", "robotics", "c++", "automation", "ai"
    ],
}


SUGGESTION_BANK = {
    "projects": "Add 2-3 measurable project bullets with tools used, dataset size, and outcomes.",
    "metrics": "Use numbers where possible, such as accuracy, latency reduction, users served, or model score.",
    "skills": "Add a dedicated skills section grouped by languages, frameworks, tools, and domains.",
    "experience": "Use action verbs and keep each bullet achievement-focused instead of responsibility-focused.",
    "keywords": "Mirror important job-description keywords naturally in your resume where they are genuinely relevant.",
    "format": "Keep headings clean, spacing consistent, and use a single-column ATS-friendly layout for better parsing.",
}


def load_css() -> None:
    css = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 15% 20%, rgba(120, 119, 198, 0.25), transparent 28%),
            radial-gradient(circle at 85% 15%, rgba(72, 187, 255, 0.24), transparent 24%),
            radial-gradient(circle at 70% 75%, rgba(168, 85, 247, 0.18), transparent 26%),
            linear-gradient(135deg, #0b1020 0%, #10192f 45%, #0b1220 100%);
        color: #f3f7ff;
    }

    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }

    .glass {
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.12);
        box-shadow: 0 12px 40px rgba(0, 0, 0, 0.28);
        backdrop-filter: blur(18px);
        border-radius: 28px;
        padding: 1.2rem 1.2rem;
        animation: riseUp 0.8s ease;
    }

    .hero {
        padding: 1.5rem 1.6rem;
        border-radius: 32px;
        background: linear-gradient(135deg, rgba(255,255,255,0.10), rgba(255,255,255,0.04));
        border: 1px solid rgba(255,255,255,0.12);
        box-shadow: 0 18px 60px rgba(0,0,0,0.28);
        overflow: hidden;
        position: relative;
        animation: fadeSlide 0.9s ease;
    }

    .hero::before {
        content: "";
        position: absolute;
        inset: -30% auto auto -10%;
        width: 240px;
        height: 240px;
        border-radius: 50%;
        background: rgba(56, 189, 248, 0.18);
        filter: blur(20px);
    }

    .hero h1 {
        font-size: 3rem;
        line-height: 1.05;
        margin: 0;
        color: #ffffff;
        letter-spacing: -1.2px;
    }

    .hero p {
        color: #d7e5ff;
        font-size: 1rem;
        margin-top: 0.8rem;
        max-width: 760px;
    }

    .badge-row {
        display: flex;
        gap: 0.6rem;
        flex-wrap: wrap;
        margin-top: 1rem;
    }

    .badge {
        padding: 0.45rem 0.8rem;
        border-radius: 999px;
        font-size: 0.85rem;
        color: #ecf7ff;
        background: rgba(255,255,255,0.08);
        border: 1px solid rgba(255,255,255,0.12);
    }

    .metric-card {
        background: linear-gradient(180deg, rgba(255,255,255,0.09), rgba(255,255,255,0.05));
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 24px;
        padding: 1rem 1rem;
        box-shadow: 0 8px 30px rgba(0,0,0,0.18);
        animation: riseUp 0.9s ease;
        min-height: 135px;
    }

    .metric-label {
        color: #cddcff;
        font-size: 0.95rem;
        margin-bottom: 0.4rem;
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 800;
        color: #ffffff;
    }

    .metric-sub {
        color: #b9c8e8;
        font-size: 0.9rem;
        margin-top: 0.35rem;
    }

    .section-title {
        font-size: 1.2rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 0.8rem;
    }

    .pill {
        display: inline-block;
        padding: 0.45rem 0.7rem;
        margin: 0.25rem 0.28rem 0 0;
        border-radius: 999px;
        font-size: 0.86rem;
        background: rgba(255, 255, 255, 0.09);
        border: 1px solid rgba(255, 255, 255, 0.13);
        color: #ecf5ff;
    }

    .pill.good {
        background: rgba(34, 197, 94, 0.16);
        border-color: rgba(34, 197, 94, 0.24);
    }

    .pill.warn {
        background: rgba(251, 191, 36, 0.16);
        border-color: rgba(251, 191, 36, 0.24);
    }

    .pill.info {
        background: rgba(56, 189, 248, 0.16);
        border-color: rgba(56, 189, 248, 0.24);
    }

    .tiny-note {
        color: #bed0ef;
        font-size: 0.88rem;
        margin-top: 0.6rem;
    }

    .score-wrap {
        margin-top: 0.75rem;
    }

    .score-track {
        width: 100%;
        height: 16px;
        border-radius: 999px;
        background: rgba(255,255,255,0.08);
        overflow: hidden;
        border: 1px solid rgba(255,255,255,0.08);
    }

    .score-fill {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #38bdf8, #8b5cf6 55%, #22c55e);
        box-shadow: 0 0 18px rgba(139, 92, 246, 0.55);
        animation: fillBar 1.3s ease forwards;
        transform-origin: left;
    }

    .footer-box {
        color: #c9d8f6;
        font-size: 0.92rem;
        text-align: center;
        padding: 1rem;
        margin-top: 1rem;
    }

    .stTextArea textarea, .stTextInput input {
        background: rgba(255,255,255,0.04) !important;
        color: #f8fbff !important;
        border-radius: 18px !important;
        border: 1px solid rgba(255,255,255,0.12) !important;
    }

    .stFileUploader {
        background: rgba(255,255,255,0.03);
        border-radius: 18px;
        padding: 0.5rem;
        border: 1px dashed rgba(255,255,255,0.18);
    }

    .stButton > button {
        border-radius: 16px;
        border: 1px solid rgba(255,255,255,0.12);
        background: linear-gradient(90deg, #38bdf8 0%, #8b5cf6 100%);
        color: white;
        font-weight: 700;
        padding: 0.75rem 1rem;
        box-shadow: 0 10px 30px rgba(56, 189, 248, 0.18);
    }

    @keyframes fillBar {
        from { width: 0; }
        to { width: var(--final-width); }
    }

    @keyframes fadeSlide {
        from { opacity: 0; transform: translateY(12px); }
        to { opacity: 1; transform: translateY(0); }
    }

    @keyframes riseUp {
        from { opacity: 0; transform: translateY(14px); }
        to { opacity: 1; transform: translateY(0); }
    }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def extract_text_from_pdf(file) -> str:
    pdf_bytes = file.read()
    reader = PdfReader(io.BytesIO(pdf_bytes))
    text_parts = []
    for page in reader.pages:
        text_parts.append(page.extract_text() or "")
    return "\n".join(text_parts)


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9+#\.\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_keywords(text: str) -> list[str]:
    text = clean_text(text)
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9+#\.]{1,}", text)
    filtered = [w for w in words if w not in ENGLISH_STOP_WORDS and len(w) > 2]
    return filtered


def extract_phrases(text: str) -> set[str]:
    lowered = clean_text(text)
    phrases = set()
    for role_terms in ROLE_KEYWORDS.values():
        for term in role_terms:
            if term in lowered:
                phrases.add(term)
    return phrases


def unique_preserve_order(items: list[str]) -> list[str]:
    seen = set()
    output = []
    for item in items:
        if item not in seen:
            seen.add(item)
            output.append(item)
    return output


def role_prediction(resume_text: str) -> tuple[str, dict[str, int]]:
    cleaned = clean_text(resume_text)
    scores = {}
    for role, keywords in ROLE_KEYWORDS.items():
        scores[role] = sum(1 for kw in keywords if kw in cleaned)
    best_role = max(scores, key=scores.get)
    return best_role, scores


def resume_strength(score: float) -> str:
    if score >= 75:
        return "Strong Match"
    if score >= 50:
        return "Moderate Match"
    return "Needs Improvement"


def generate_suggestions(missing_keywords: list[str], resume_text: str) -> list[str]:
    suggestions = []
    lower = clean_text(resume_text)
    if len(missing_keywords) >= 5:
        suggestions.append(SUGGESTION_BANK["keywords"])
    if "project" not in lower:
        suggestions.append(SUGGESTION_BANK["projects"])
    if not re.search(r"\b\d+%|\b\d+\b", lower):
        suggestions.append(SUGGESTION_BANK["metrics"])
    if "skill" not in lower and "tools" not in lower:
        suggestions.append(SUGGESTION_BANK["skills"])
    if "experience" in lower or "intern" in lower:
        suggestions.append(SUGGESTION_BANK["experience"])
    suggestions.append(SUGGESTION_BANK["format"])
    return unique_preserve_order(suggestions)[:5]


def analyze_resume(resume_text: str, jd_text: str):
    resume_clean = clean_text(resume_text)
    jd_clean = clean_text(jd_text)

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    tfidf = vectorizer.fit_transform([resume_clean, jd_clean])
    similarity = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
    match_score = round(float(similarity) * 100, 2)

    feature_names = vectorizer.get_feature_names_out()
    resume_vec = tfidf[0].toarray()[0]
    jd_vec = tfidf[1].toarray()[0]

    matched_terms = []
    for idx, term in enumerate(feature_names):
        if resume_vec[idx] > 0 and jd_vec[idx] > 0:
            matched_terms.append((term, float(resume_vec[idx] + jd_vec[idx])))
    matched_terms = [t for t, _ in sorted(matched_terms, key=lambda x: x[1], reverse=True)[:12]]

    resume_keywords = set(tokenize_keywords(resume_text)) | extract_phrases(resume_text)
    jd_keywords = set(tokenize_keywords(jd_text)) | extract_phrases(jd_text)

    common_keywords = sorted(jd_keywords & resume_keywords)
    missing_keywords = sorted(jd_keywords - resume_keywords)

    best_role, role_scores = role_prediction(resume_text)
    suggestions = generate_suggestions(missing_keywords, resume_text)

    return {
        "score": match_score,
        "label": resume_strength(match_score),
        "matched_terms": matched_terms,
        "common_keywords": common_keywords[:30],
        "missing_keywords": missing_keywords[:30],
        "best_role": best_role,
        "role_scores": role_scores,
        "suggestions": suggestions,
        "resume_word_count": len(tokenize_keywords(resume_text)),
        "jd_word_count": len(tokenize_keywords(jd_text)),
    }


def render_score_bar(score: float) -> None:
    st.markdown(
        f"""
        <div class="score-wrap">
            <div class="score-track">
                <div class="score-fill" style="--final-width: {min(score, 100)}%; width: {min(score,100)}%;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(title: str, value: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{title}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pills(items: list[str], kind: str = "info") -> None:
    if not items:
        st.markdown('<div class="tiny-note">No items to display.</div>', unsafe_allow_html=True)
        return
    html = "".join([f'<span class="pill {kind}">{item}</span>' for item in items])
    st.markdown(html, unsafe_allow_html=True)


def main() -> None:
    load_css()

    st.markdown(
        """
        <div class="hero">
            <h1>AI Resume Analyzer</h1>
            <p>
                Upload a resume, paste a job description, and get an ATS-style match score, keyword gap analysis,
                role prediction, and improvement tips — all in a polished, animated dashboard.
            </p>
            <div class="badge-row">
                <span class="badge">NLP + ML</span>
                <span class="badge">PDF Resume Parsing</span>
                <span class="badge">TF-IDF Matching</span>
                <span class="badge">Cosine Similarity</span>
                <span class="badge">Aesthetic UI</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    left, right = st.columns([1, 1])

    with left:
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Upload Resume</div>', unsafe_allow_html=True)
        uploaded_resume = st.file_uploader("Resume PDF", type=["pdf"], label_visibility="collapsed")
        st.markdown('<div class="tiny-note">Use a PDF resume for best extraction quality.</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Paste Job Description</div>', unsafe_allow_html=True)
        job_description = st.text_area(
            "Job Description",
            height=215,
            placeholder="Paste the job description here... skills, tools, requirements, responsibilities...",
            label_visibility="collapsed",
        )
        st.markdown('</div>', unsafe_allow_html=True)

    st.write("")
    analyze = st.button("Analyze Resume ✨", use_container_width=True)

    if analyze:
        if not uploaded_resume or not job_description.strip():
            st.warning("Please upload a resume PDF and paste a job description first.")
            return

        resume_text = extract_text_from_pdf(uploaded_resume)
        if not resume_text.strip():
            st.error("I could not extract text from this PDF. Try a text-based PDF instead of a scanned image PDF.")
            return

        results = analyze_resume(resume_text, job_description)

        st.write("")
        a, b, c, d = st.columns(4)
        with a:
            render_metric_card("Match Score", f"{results['score']}%", results["label"])
        with b:
            render_metric_card("Predicted Role", results["best_role"], "Closest role based on resume keywords")
        with c:
            render_metric_card("Matched Skills", str(len(results["common_keywords"])), "JD keywords found in resume")
        with d:
            render_metric_card("Missing Skills", str(len(results["missing_keywords"])), "Important keywords not detected")

        render_score_bar(results["score"])

        st.write("")
        col1, col2 = st.columns([1.05, 0.95])

        with col1:
            st.markdown('<div class="glass">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Matched Keywords</div>', unsafe_allow_html=True)
            render_pills(results["common_keywords"][:18], kind="good")
            st.markdown('<div class="section-title" style="margin-top:1rem;">Top Matching Terms</div>', unsafe_allow_html=True)
            render_pills(results["matched_terms"][:12], kind="info")
            st.markdown('</div>', unsafe_allow_html=True)

            st.write("")
            st.markdown('<div class="glass">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Resume Improvement Suggestions</div>', unsafe_allow_html=True)
            for idx, tip in enumerate(results["suggestions"], start=1):
                st.markdown(f"**{idx}.** {tip}")
            st.markdown('</div>', unsafe_allow_html=True)

        with col2:
            st.markdown('<div class="glass">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Missing Keywords</div>', unsafe_allow_html=True)
            render_pills(results["missing_keywords"][:18], kind="warn")
            st.markdown('<div class="tiny-note">These terms appear in the job description but were not strongly detected in the resume.</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

            st.write("")
            st.markdown('<div class="glass">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Role Match Breakdown</div>', unsafe_allow_html=True)
            role_df = pd.DataFrame(
                {"Role": list(results["role_scores"].keys()), "Score": list(results["role_scores"].values())}
            ).sort_values("Score", ascending=False)
            st.dataframe(role_df, hide_index=True, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        st.write("")
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Extracted Resume Preview</div>', unsafe_allow_html=True)
        preview = resume_text[:1800] + ("..." if len(resume_text) > 1800 else "")
        st.code(preview, language="markdown")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="footer-box">Built with Python, Streamlit, PyPDF, and scikit-learn • Perfect for college AI/ML project demos</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
