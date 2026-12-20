import os
import io
import csv
import datetime
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from parser import (
    extract_text_from_pdf,
    extract_text_from_docx,
    extract_text_from_txt,
    parse_resume
)
from matcher import extract_features_batch

# --- PAGE CONFIG ---
st.set_page_config(page_title="AI Resume Screener", page_icon="📄", layout="wide")

# --- WEEK 5: AUTHENTICATION & ACCESS CONTROL ---
USERS = {
    "admin": {"password": "admin123", "role": "Admin"},
    "recruiter": {"password": "hr123", "role": "Recruiter"}
}

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
    st.session_state.username = None
    st.session_state.role = None

if "screened_df" not in st.session_state:
    st.session_state.screened_df = None

if "decisions" not in st.session_state:
    st.session_state.decisions = {}

FEEDBACK_FILE = "recruiter_feedback.csv"

def save_feedback(candidate_name, filename, final_score, rf_prob, decision, notes, reviewer):
    file_exists = os.path.exists(FEEDBACK_FILE)
    with open(FEEDBACK_FILE, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "Timestamp", "Reviewer", "Candidate Name", "File",
                "Final Score (%)", "RF Match Prob (%)", "Recruiter Decision", "Notes"
            ])
        writer.writerow([
            datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            reviewer, candidate_name, filename, final_score, rf_prob, decision, notes
        ])

# --- LOGIN PAGE ---
if not st.session_state.authenticated:
    st.title("🔐 AI Resume Screening System — Recruiter Login")
    st.markdown("Sign in to access the screening dashboard, rank candidates, and submit hiring feedback.")

    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submit = st.form_submit_button("Login", type="primary")

        if submit:
            if username in USERS and USERS[username]["password"] == password:
                st.session_state.authenticated = True
                st.session_state.username = username
                st.session_state.role = USERS[username]["role"]
                st.rerun()
            else:
                st.error("Invalid username or password.")

    with st.expander("Demo Credentials"):
        st.write("**Admin:** `admin` / `admin123`")
        st.write("**Recruiter:** `recruiter` / `hr123`")
    st.stop()

# --- SIDEBAR (USER INFO & LOGOUT) ---
with st.sidebar:
    st.success(f"Logged in as **{st.session_state.username}** ({st.session_state.role})")
    if st.button("🚪 Logout"):
        st.session_state.authenticated = False
        st.session_state.username = None
        st.session_state.role = None
        st.rerun()

    st.divider()
    st.subheader("Month 2 Controls")
    min_score_filter = st.slider("Filter: Minimum Final Score (%)", 0, 100, 0)
    skill_filter = st.text_input("Filter: Must Include Skill (optional)", placeholder="e.g., python")

    if os.path.exists(FEEDBACK_FILE):
        with open(FEEDBACK_FILE, "rb") as f:
            st.download_button(
                label="📊 Download Feedback Dataset (CSV)",
                data=f.read(),
                file_name="recruiter_feedback.csv",
                mime="text/csv"
            )

# --- LOAD RANDOM FOREST MODEL (CACHED) ---
@st.cache_resource
def load_rf_model():
    path = "rf_ranker.pkl"
    return joblib.load(path) if os.path.exists(path) else None

rf_model = load_rf_model()

# --- MAIN DASHBOARD ---
st.title("📄 AI-Based Resume Screening & Ranking Dashboard")
st.markdown(
    "Upload **PDF, DOCX, or TXT** resumes, inspect AI-extracted insights, filter candidates, "
    "shortlist/reject applicants, and record feedback for model retraining."
)

if rf_model is None:
    st.warning("`rf_ranker.pkl` not found. Run `python train_models.py` first to enable Random Forest ranking scores.")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1. Job Posting / Description")
    jd_text = st.text_area(
        "Paste the Job Description here:",
        height=200,
        placeholder="e.g., Looking for an AI/ML Engineer skilled in Python, NLP, spaCy, BERT, Scikit-Learn..."
    )

with col2:
    st.subheader("2. Upload Candidate Resumes")
    uploaded_files = st.file_uploader(
        "Drag and drop one or more resumes (PDF, DOCX, TXT):",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True
    )

if st.button("🚀 Screen & Rank Candidates", type="primary"):
    if not jd_text.strip():
        st.warning("Please paste a Job Description first!")
    elif not uploaded_files:
        st.warning("Please upload at least one resume file!")
    else:
        with st.spinner("Parsing resumes and running batched TF-IDF, Word2Vec, BERT & Random Forest..."):
            raw_texts = []
            parsed_list = []
            filenames = []

            for file in uploaded_files:
                fname = file.name.lower()
                raw_bytes = file.read()

                if fname.endswith(".pdf"):
                    raw_text = extract_text_from_pdf(raw_bytes)
                elif fname.endswith(".docx"):
                    raw_text = extract_text_from_docx(io.BytesIO(raw_bytes))
                else:
                    raw_text = extract_text_from_txt(raw_bytes)

                filenames.append(file.name)
                raw_texts.append(raw_text)
                parsed_list.append(parse_resume(raw_text))

            # ONE single batch call for all uploaded resumes!
            feats_list = extract_features_batch(
                raw_texts,
                jd_text,
                resume_cleans=[p["cleaned_text"] for p in parsed_list],
                resume_skills_list=[p["skills"] for p in parsed_list]
            )

            # Batch Random Forest prediction
            rf_probs = [0.0] * len(uploaded_files)
            ai_decisions = ["N/A"] * len(uploaded_files)
            if rf_model is not None:
                X_batch = np.array([[
                    f["tfidf_score"], f["word2vec_score"], f["bert_score"], f["skill_score"]
                ] for f in feats_list])
                probs = rf_model.predict_proba(X_batch)[:, 1] * 100
                rf_probs = [round(float(p), 2) for p in probs]
                ai_decisions = ["Shortlist" if p >= 50.0 else "Reject" for p in rf_probs]

            results = []
            for i in range(len(uploaded_files)):
                parsed = parsed_list[i]
                feats = feats_list[i]
                results.append({
                    "File": filenames[i],
                    "Name": parsed["name"],
                    "Email": parsed["email"],
                    "Phone": parsed["phone"],
                    "Education": ", ".join(parsed["education"]),
                    "Exp (Yrs)": parsed["experience_years"],
                    "Final Score (%)": feats["final_score"],
                    "RF Match Prob (%)": rf_probs[i],
                    "AI Recommendation": ai_decisions[i],
                    "BERT (%)": feats["bert_score"],
                    "Word2Vec (%)": feats["word2vec_score"],
                    "TF-IDF (%)": feats["tfidf_score"],
                    "Skill Match (%)": feats["skill_score"],
                    "All Skills": ", ".join(parsed["skills"]) or "None",
                    "Matched Skills": ", ".join(feats["matched_skills"]) or "None",
                    "Missing Skills": ", ".join(feats["missing_skills"]) or "None"
                })

            df = pd.DataFrame(results).sort_values(by="Final Score (%)", ascending=False).reset_index(drop=True)
            df.index += 1
            st.session_state.screened_df = df
            st.success(f"Screened {len(uploaded_files)} resume(s) successfully!")

# --- WEEK 6, 7 & 8: FILTERING, RANKING, SHORTLISTING & FEEDBACK ---
if st.session_state.screened_df is not None:
    df = st.session_state.screened_df.copy()

    # Apply sidebar filters
    df = df[df["Final Score (%)"] >= min_score_filter]
    if skill_filter.strip():
        df = df[df["All Skills"].str.lower().str.contains(skill_filter.strip().lower(), na=False)]

    st.subheader(f"🏆 Candidate Ranking Leaderboard ({len(df)} shown)")
    st.dataframe(df, use_container_width=True)

    # Export full ranking report
    csv_report = df.to_csv(index_label="Rank").encode("utf-8")
    st.download_button(
        label="📥 Download Candidate Analytics Report (CSV)",
        data=csv_report,
        file_name="candidate_screening_report.csv",
        mime="text/csv"
    )

    st.divider()
    st.subheader("✅ Shortlist / Reject & Recruiter Feedback (For Model Retraining)")

    for idx, row in df.iterrows():
        key_base = f"{row['File']}_{idx}"
        with st.expander(f"#{idx} — {row['Name']} ({row['File']}) | Final Score: {row['Final Score (%)']}% | AI: {row['AI Recommendation']}"):
            c1, c2, c3 = st.columns(3)
            c1.write(f"**Email:** {row['Email']}")
            c1.write(f"**Phone:** {row['Phone']}")
            c2.write(f"**Education:** {row['Education']}")
            c2.write(f"**Experience:** {row['Exp (Yrs)']} yrs")
            c3.write(f"**Matched Skills:** {row['Matched Skills']}")
            c3.write(f"**Missing Skills:** {row['Missing Skills']}")

            decision = st.radio(
                "Recruiter Decision:",
                ["Pending", "Shortlist", "Hold", "Reject"],
                horizontal=True,
                key=f"dec_{key_base}"
            )
            notes = st.text_input("Feedback Notes (optional):", key=f"note_{key_base}")

            if st.button("Save Decision & Feedback", key=f"btn_{key_base}"):
                st.session_state.decisions[row["File"]] = decision
                save_feedback(
                    row["Name"], row["File"], row["Final Score (%)"],
                    row["RF Match Prob (%)"], decision, notes, st.session_state.username
                )
                st.success(f"Saved **{decision}** for {row['Name']} to `{FEEDBACK_FILE}`!")