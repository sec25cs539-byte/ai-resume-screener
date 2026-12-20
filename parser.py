import fitz  # PyMuPDF
import docx  # python-docx
import re
import spacy
from spacy.matcher import PhraseMatcher

nlp = spacy.load("en_core_web_sm")

# Multi-industry Skills Database
SKILLS_DB = [
    # Tech & AI/ML
    "python", "java", "c++", "sql", "machine learning", "deep learning",
    "nlp", "natural language processing", "tensorflow", "pytorch", "keras",
    "scikit-learn", "pandas", "numpy", "spacy", "nltk", "bert", "transformers",
    "html", "css", "javascript", "react", "flask", "django", "fastapi",
    "git", "github", "docker", "aws", "data analysis", "computer vision",
    "opencv", "streamlit", "rest api", "mongodb", "postgresql", "word2vec",
    # Finance & Accounting
    "accounting", "bookkeeping", "financial analysis", "taxation", "gst",
    "auditing", "tally", "quickbooks", "sap", "financial modeling",
    "accounts payable", "accounts receivable", "payroll", "budgeting",
    "balance sheet", "reconciliation", "gaap", "ifrs", "excel", "power bi", "tableau",
    # Business, HR & Marketing
    "project management", "agile", "scrum", "recruitment", "talent acquisition",
    "onboarding", "employee relations", "hris", "seo", "sem", "content marketing",
    "social media marketing", "google analytics", "crm", "salesforce", "communication"
]

EDUCATION_KEYWORDS = [
    "b.tech", "b.e", "b.sc", "b.com", "b.a", "bca", "bba", "bachelor",
    "m.tech", "m.e", "m.sc", "m.com", "m.a", "mca", "mba", "master",
    "ph.d", "phd", "doctorate", "diploma", "high school"
]

# 1. Multi-Format Text Extraction (PDF, DOCX, TXT)
def extract_text_from_pdf(pdf_source):
    if isinstance(pdf_source, (bytes, bytearray)):
        doc = fitz.open(stream=pdf_source, filetype="pdf")
    else:
        doc = fitz.open(pdf_source)
    return "\n".join([page.get_text() for page in doc])

def extract_text_from_docx(docx_source):
    doc = docx.Document(docx_source)
    return "\n".join([para.text for para in doc.paragraphs])

def extract_text_from_txt(txt_source):
    if isinstance(txt_source, (bytes, bytearray)):
        return txt_source.decode("utf-8", errors="ignore")
    with open(txt_source, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

# 2. Explicit Text Cleaning (Stop-word Removal + Lemmatization)
def clean_and_lemmatize(text):
    doc = nlp(text.lower())
    cleaned_tokens = [
        token.lemma_
        for token in doc
        if not token.is_stop and not token.is_punct and not token.is_space and token.is_alpha
    ]
    return " ".join(cleaned_tokens)

# 3. Information Extraction (Name, Contact, Education, Experience, Skills)
def extract_name(text):
    first_lines = "\n".join(text.strip().splitlines()[:5])
    doc = nlp(first_lines)
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            return ent.text.strip()
    for line in text.splitlines():
        if line.strip():
            return line.strip()[:50]
    return "Not found"

def extract_contact_info(text):
    email = re.findall(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', text)
    phone = re.findall(r'\+?\d[\d -]{8,12}\d', text)
    return {
        "email": email[0] if email else "Not found",
        "phone": phone[0] if phone else "Not found"
    }

def extract_education(text):
    text_lower = text.lower()
    found = [deg.upper() for deg in EDUCATION_KEYWORDS if re.search(r'\b' + re.escape(deg) + r'\b', text_lower)]
    return sorted(list(set(found))) if found else ["Not specified"]

def extract_experience_years(text):
    matches = re.findall(r'(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)', text.lower())
    if matches:
        return max([float(m) for m in matches])
    return 0.0

def extract_skills(text):
    matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
    patterns = [nlp.make_doc(skill) for skill in SKILLS_DB]
    matcher.add("SKILLS", patterns)
    doc = nlp(text)
    matches = matcher(doc)
    return sorted(list({doc[start:end].text.lower() for _, start, end in matches}))

# 4. Complete Structured Parser
def parse_resume(text):
    contact = extract_contact_info(text)
    return {
        "name": extract_name(text),
        "email": contact["email"],
        "phone": contact["phone"],
        "education": extract_education(text),
        "experience_years": extract_experience_years(text),
        "skills": extract_skills(text),
        "cleaned_text": clean_and_lemmatize(text)
    }