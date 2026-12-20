import pytest
from fastapi.testclient import TestClient
from parser import parse_resume, clean_and_lemmatize, extract_skills
from matcher import extract_features
from api import app

client = TestClient(app)

def test_clean_and_lemmatize():
    cleaned = clean_and_lemmatize("The candidates are running NLP models successfully!")
    assert "the" not in cleaned.split()
    assert "run" in cleaned or "running" in cleaned

def test_extract_skills():
    skills = extract_skills("Experienced in Python, NLP, spaCy, and Accounting with GST.")
    assert "python" in skills
    assert "nlp" in skills
    assert "gst" in skills

def test_parse_resume():
    sample = "John Doe\njohn.doe@example.com\n+91 9876543210\nB.Tech in CS\n3 years experience in Python and BERT."
    parsed = parse_resume(sample)
    assert parsed["email"] == "john.doe@example.com"
    assert parsed["experience_years"] == 3.0
    assert "python" in parsed["skills"]

def test_matcher_scores():
    resume = "Python developer skilled in machine learning, nlp, spacy, and bert."
    jd = "Looking for AI engineer with python, nlp, and bert experience."
    feats = extract_features(resume, jd)
    assert 0 <= feats["final_score"] <= 100
    assert "python" in feats["matched_skills"]

def test_api_health_and_auth():
    res = client.get("/")
    assert res.status_code == 200
    assert res.json()["status"] == "online"

    # Unauthenticated request should be rejected
    bad_res = client.post("/screen-resume/", data={"job_description": "python"})
    assert bad_res.status_code in (401, 403)

    # Valid login should return JWT token
    tok_res = client.post("/token", data={"username": "admin", "password": "admin123"})
    assert tok_res.status_code == 200
    assert "access_token" in tok_res.json()