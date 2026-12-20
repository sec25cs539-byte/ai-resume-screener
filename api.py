import os
import io
import time
import datetime
import jwt
import joblib
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from parser import extract_text_from_pdf, extract_text_from_docx, extract_text_from_txt, parse_resume
from matcher import extract_features

# --- SECURITY CONFIG ---
SECRET_KEY = os.getenv("JWT_SECRET_KEY", "super-secret-change-in-production-2026")
ALGORITHM = "HS256"
TOKEN_EXPIRE_MINUTES = 60

USERS = {
    "admin": "admin123",
    "recruiter": "hr123"
}

limiter = Limiter(key_func=get_remote_address)
security = HTTPBearer()

app = FastAPI(
    title="AI Resume Screening & Ranking API (Secured)",
    description="JWT-authenticated, rate-limited REST API for parsing resumes and ranking candidates.",
    version="2.0.0"
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Load trained Random Forest model
RF_MODEL_PATH = "rf_ranker.pkl"
rf_model = joblib.load(RF_MODEL_PATH) if os.path.exists(RF_MODEL_PATH) else None

# --- JWT HELPERS ---
def create_access_token(username: str):
    payload = {
        "sub": username,
        "exp": datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=TOKEN_EXPIRE_MINUTES)
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)

def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    try:
        payload = jwt.decode(credentials.credentials, SECRET_KEY, algorithms=[ALGORITHM])
        return payload["sub"]
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token has expired.")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid authentication token.")

# --- ENDPOINTS ---
@app.get("/")
@limiter.limit("30/minute")
def health_check(request: Request):
    return {
        "status": "online",
        "rf_model_loaded": rf_model is not None,
        "security": "JWT + Rate Limiting enabled"
    }

@app.post("/token")
@limiter.limit("10/minute")
def login(request: Request, username: str = Form(...), password: str = Form(...)):
    if USERS.get(username) != password:
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    token = create_access_token(username)
    return {"access_token": token, "token_type": "bearer"}

@app.post("/screen-resume/")
@limiter.limit("15/minute")
async def screen_resume(
    request: Request,
    job_description: str = Form(...),
    resume_file: UploadFile = File(...),
    user: str = Depends(verify_token)
):
    start_time = time.perf_counter()
    filename = resume_file.filename.lower()
    file_bytes = await resume_file.read()

    if filename.endswith(".pdf"):
        raw_text = extract_text_from_pdf(file_bytes)
    elif filename.endswith(".docx"):
        raw_text = extract_text_from_docx(io.BytesIO(file_bytes))
    elif filename.endswith(".txt"):
        raw_text = extract_text_from_txt(file_bytes)
    else:
        raise HTTPException(status_code=400, detail="Unsupported file format. Upload PDF, DOCX, or TXT.")

    parsed = parse_resume(raw_text)
    features = extract_features(raw_text, job_description)

    rf_match_prob = None
    rf_decision = "N/A (Run train_models.py first)"
    if rf_model is not None:
        X = np.array([[
            features["tfidf_score"],
            features["word2vec_score"],
            features["bert_score"],
            features["skill_score"]
        ]])
        rf_match_prob = round(float(rf_model.predict_proba(X)[0][1]) * 100, 2)
        rf_decision = "Shortlisted" if rf_match_prob >= 50.0 else "Rejected"

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    return {
        "requested_by": user,
        "filename": resume_file.filename,
        "inference_time_ms": latency_ms,
        "candidate": {
            "name": parsed["name"],
            "email": parsed["email"],
            "phone": parsed["phone"],
            "education": parsed["education"],
            "experience_years": parsed["experience_years"],
            "skills": parsed["skills"]
        },
        "scores": features,
        "random_forest_match_prob": rf_match_prob,
        "recommendation": rf_decision
    }