import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from gensim.models import Word2Vec
from parser import extract_skills, clean_and_lemmatize

# Load pre-trained BERT model once
bert_model = SentenceTransformer("all-MiniLM-L6-v2")

# Keep single-pair helper for API & unit tests (api.py / test_pipeline.py)
def extract_features(resume_text, jd_text):
    return extract_features_batch([resume_text], jd_text)[0]

# FAST BATCH VERSION: Scores 220 resumes in ~5 seconds!
def extract_features_batch(resume_texts, jd_text, resume_cleans=None, resume_skills_list=None):
    n = len(resume_texts)
    if n == 0:
        return []

    jd_clean = clean_and_lemmatize(jd_text)
    jd_skills = set(extract_skills(jd_text))

    if resume_cleans is None:
        resume_cleans = [clean_and_lemmatize(t) for t in resume_texts]
    if resume_skills_list is None:
        resume_skills_list = [set(extract_skills(t)) for t in resume_texts]
    else:
        resume_skills_list = [set(s) for s in resume_skills_list]

    # 1. TF-IDF (Fit ONCE on all resumes + JD)
    corpus = resume_cleans + [jd_clean]
    try:
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(corpus)
        tfidf_scores = cosine_similarity(tfidf_matrix[:-1], tfidf_matrix[-1:]).flatten() * 100
    except ValueError:
        tfidf_scores = np.zeros(n)

    # 2. Word2Vec (Train ONCE on the whole batch instead of 220 times!)
    tokenized_resumes = [c.split() for c in resume_cleans]
    tokenized_jd = jd_clean.split()
    all_sentences = tokenized_resumes + [tokenized_jd]
    w2v = Word2Vec(
        sentences=all_sentences,
        vector_size=100,
        window=5,
        min_count=1,
        workers=4,
        epochs=10
    )

    def avg_vec(tokens):
        vecs = [w2v.wv[w] for w in tokens if w in w2v.wv]
        return np.mean(vecs, axis=0) if vecs else np.zeros(100)

    jd_vec = avg_vec(tokenized_jd).reshape(1, -1)
    res_vecs = np.array([avg_vec(toks) for toks in tokenized_resumes])
    w2v_scores = cosine_similarity(res_vecs, jd_vec).flatten() * 100

    # 3. BERT (Encode ALL resumes + JD in ONE fast batch!)
    all_embs = bert_model.encode(resume_texts + [jd_text], batch_size=32, show_progress_bar=False)
    bert_scores = cosine_similarity(all_embs[:-1], all_embs[-1:]).flatten() * 100

    # 4. Assemble results
    results = []
    for i in range(n):
        r_skills = resume_skills_list[i]
        matched = sorted(list(r_skills.intersection(jd_skills)))
        missing = sorted(list(jd_skills - r_skills))
        skill_score = round((len(matched) / len(jd_skills)) * 100, 2) if jd_skills else 0.0

        t_score = round(float(tfidf_scores[i]), 2)
        w_score = round(float(w2v_scores[i]), 2)
        b_score = round(float(bert_scores[i]), 2)

        final_score = round(
            (0.45 * b_score) + (0.30 * skill_score) + (0.15 * w_score) + (0.10 * t_score),
            2
        )

        results.append({
            "tfidf_score": t_score,
            "word2vec_score": w_score,
            "bert_score": b_score,
            "skill_score": skill_score,
            "final_score": final_score,
            "matched_skills": matched,
            "missing_skills": missing
        })

    return results