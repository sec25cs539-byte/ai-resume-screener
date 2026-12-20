import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from gensim.models import Word2Vec
from parser import extract_skills, clean_and_lemmatize

# Load pre-trained BERT model once
print("Loading BERT model (all-MiniLM-L6-v2)...")
bert_model = SentenceTransformer("all-MiniLM-L6-v2")

# 1. TF-IDF Keyword Similarity
def get_tfidf_score(resume_clean, jd_clean):
    if not resume_clean.strip() or not jd_clean.strip():
        return 0.0
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform([resume_clean, jd_clean])
    score = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
    return round(float(score) * 100, 2)

# 2. Word2Vec Semantic Similarity
def get_word2vec_score(resume_clean, jd_clean):
    tokens_r = resume_clean.split()
    tokens_j = jd_clean.split()
    if not tokens_r or not tokens_j:
        return 0.0

    # Train a lightweight Word2Vec model on the resume + JD vocabulary
    w2v = Word2Vec(
        sentences=[tokens_r, tokens_j],
        vector_size=100,
        window=5,
        min_count=1,
        workers=2,
        epochs=20
    )

    def avg_vector(tokens):
        vecs = [w2v.wv[w] for w in tokens if w in w2v.wv]
        return np.mean(vecs, axis=0) if vecs else np.zeros(100)

    v_r = avg_vector(tokens_r)
    v_j = avg_vector(tokens_j)
    score = cosine_similarity([v_r], [v_j])[0][0]
    return round(float(score) * 100, 2)

# 3. BERT Transformer Similarity
def get_bert_score(resume_text, jd_text):
    embeddings = bert_model.encode([resume_text, jd_text])
    score = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    return round(float(score) * 100, 2)

# 4. Extract All Features for Ranking & ML Classification
def extract_features(resume_text, jd_text):
    resume_clean = clean_and_lemmatize(resume_text)
    jd_clean = clean_and_lemmatize(jd_text)

    tfidf_score = get_tfidf_score(resume_clean, jd_clean)
    word2vec_score = get_word2vec_score(resume_clean, jd_clean)
    bert_score = get_bert_score(resume_text, jd_text)

    resume_skills = set(extract_skills(resume_text))
    jd_skills = set(extract_skills(jd_text))
    matched_skills = sorted(list(resume_skills.intersection(jd_skills)))
    missing_skills = sorted(list(jd_skills - resume_skills))

    skill_score = round((len(matched_skills) / len(jd_skills)) * 100, 2) if jd_skills else 0.0

    # Weighted hybrid score (used alongside Random Forest probability)
    final_score = round(
        (0.45 * bert_score) + (0.30 * skill_score) + (0.15 * word2vec_score) + (0.10 * tfidf_score),
        2
    )

    return {
        "tfidf_score": tfidf_score,
        "word2vec_score": word2vec_score,
        "bert_score": bert_score,
        "skill_score": skill_score,
        "final_score": final_score,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills
    }