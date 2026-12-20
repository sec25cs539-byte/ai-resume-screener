import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report
from matcher import extract_features

# Labeled multi-industry benchmark dataset (Resume Text, JD Text, Ground Truth: 1 = Match, 0 = Reject)
DATASET = [
    ("Python developer skilled in machine learning, nlp, spacy, bert, scikit-learn, pandas.",
     "Looking for AI/ML engineer proficient in python, nlp, bert, and scikit-learn.", 1),
    ("Senior accountant with 5 years in tally, gst, auditing, balance sheet reconciliation, excel.",
     "Hiring accountant experienced in auditing, gst, tally, and financial modeling.", 1),
    ("Data analyst with strong sql, python, pandas, power bi, tableau, and excel reporting.",
     "Seeking data analyst with sql, python, pandas, and power bi skills.", 1),
    ("Full stack developer skilled in react, javascript, html, css, django, postgresql, docker.",
     "Hiring full stack engineer with react, javascript, django, and postgresql.", 1),
    ("HR specialist in recruitment, talent acquisition, onboarding, payroll, employee relations.",
     "Looking for HR manager with recruitment, onboarding, and payroll experience.", 1),
    ("Digital marketer experienced in seo, sem, content marketing, google analytics, crm.",
     "Seeking marketing executive skilled in seo, google analytics, and content marketing.", 1),
    ("Graphic designer expert in photoshop, illustrator, wireframing, branding.",
     "Looking for AI/ML engineer proficient in python, nlp, bert, and scikit-learn.", 0),
    ("Python backend developer experienced in django, postgresql, docker, aws.",
     "Hiring accountant experienced in auditing, gst, tally, and financial modeling.", 0),
    ("HR generalist handling recruitment, onboarding, payroll, and employee relations.",
     "Seeking data analyst with sql, python, pandas, and power bi skills.", 0),
    ("Mechanical engineer skilled in autocad, solidworks, thermodynamics, manufacturing.",
     "Hiring full stack engineer with react, javascript, django, and postgresql.", 0),
    ("Accountant with bookkeeping, taxation, gst, quickbooks, accounts payable.",
     "Looking for HR manager with recruitment, onboarding, and payroll experience.", 0),
    ("Java developer experienced in spring boot, sql, git, microservices, aws.",
     "Seeking marketing executive skilled in seo, google analytics, and content marketing.", 0),
]

FEATURE_NAMES = ["TF-IDF Score", "Word2Vec Score", "BERT Score", "Skill Match Score"]

print("Extracting NLP features for dataset...")
X = []
y = []
for resume_text, jd_text, label in DATASET:
    feats = extract_features(resume_text, jd_text)
    X.append([feats["tfidf_score"], feats["word2vec_score"], feats["bert_score"], feats["skill_score"]])
    y.append(label)

X = np.array(X)
y = np.array(y)

# Train / Test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42, stratify=y)

# Train Random Forest Classifier
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# Evaluate on test set
y_pred = rf_model.predict(X_test)
print("\n=== RANDOM FOREST EVALUATION METRICS ===")
print(f"Precision : {precision_score(y_test, y_pred, zero_division=0) * 100:.2f}%")
print(f"Recall    : {recall_score(y_test, y_pred, zero_division=0) * 100:.2f}%")
print(f"F1-Score  : {f1_score(y_test, y_pred, zero_division=0) * 100:.2f}%")
print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))

# Feature Importance Analysis (Week 4 requirement!)
print("=== FEATURE IMPORTANCE ANALYSIS ===")
for name, imp in sorted(zip(FEATURE_NAMES, rf_model.feature_importances_), key=lambda x: x[1], reverse=True):
    print(f"{name:20s}: {imp * 100:.2f}%")

# Save trained model to disk
joblib.dump(rf_model, "rf_ranker.pkl")
print("\nSaved trained model as 'rf_ranker.pkl'!")