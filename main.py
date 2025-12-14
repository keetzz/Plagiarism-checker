from fastapi import FastAPI, HTTPException, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
import re
import numpy as np
# NOTE: Removed NLTK import. Using 're' for tokenization below.
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import requests 
from io import BytesIO 

# --- Document Parsing Libraries ---
try:
    from docx import Document
except ImportError:
    Document = None

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None
# ----------------------------------

# --- Pydantic Data Models ---
class PlagiarismResult(BaseModel):
    """Schema for a single plagiarized sentence result."""
    text: str
    similarity: float
    source: str 
    source_url: str 

class PlagiarismReport(BaseModel):
    """Schema for the final report returned to the frontend."""
    originality: float
    plagiarized_sentences: list[PlagiarismResult]

# --- Configuration and Model Loading ---

MODEL_NAME = 'all-MiniLM-L6-v2'
ST_MODEL = None
SIMILARITY_THRESHOLD = 0.75 

# Get API Keys securely from Environment Variables
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GOOGLE_CSE_ID = os.getenv("GOOGLE_CSE_ID")

app = FastAPI(title="Plagiarism Checker API")

# --- CORS MIDDLEWARE FIX ---
origins = ["*"] 

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# ---------------------------

@app.on_event("startup")
def load_models():
    """Load the heavy AI model once at startup."""
    global ST_MODEL
    try:
        ST_MODEL = SentenceTransformer(MODEL_NAME)
        print(f"Loaded Sentence Transformer model: {MODEL_NAME}")
    except Exception as e:
        print(f"Error loading Sentence Transformer: {e}. Service will be degraded.")

# --- Document Text Extraction Functions ---

def extract_text_from_docx(file_content: bytes) -> str:
    """Extracts text from a DOCX file buffer."""
    if Document is None:
        raise HTTPException(status_code=500, detail="DOCX parsing library not installed.")
    
    document = Document(BytesIO(file_content))
    return "\n".join([paragraph.text for paragraph in document.paragraphs])

def extract_text_from_pdf(file_content: bytes) -> str:
    """Extracts text from a PDF file buffer."""
    if PdfReader is None:
        raise HTTPException(status_code=500, detail="PDF parsing library not installed.")

    reader = PdfReader(BytesIO(file_content))
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

# --- Core Plagiarism Functions ---

def preprocess_text(text: str) -> list[str]:
    """
    Cleans text and splits it into sentences using pure regex (FIXED NLTK ISSUE).
    """
    # 1. Clean up newlines and normalize whitespace
    text = re.sub(r'[\r\n]+', ' ', text.strip())
    
    # 2. Use Regex to split sentences (splits at . ? ! followed by space or end-of-string)
    sentences = re.split(r'(?<=[.?!])\s+', text)
    
    processed_sentences = [
        re.sub(r'\s+', ' ', s.lower().strip())
        for s in sentences
    ]
    
    # Filter sentences that are too short (less than 3 words)
    return [s for s in processed_sentences if len(s.split()) >= 3]


def check_semantic_similarity(text1: str, text2: str) -> float:
    """Calculates semantic similarity using Sentence Transformers."""
    if ST_MODEL is None:
        return 0.0

    embeddings = ST_MODEL.encode([text1, text2])
    vector_a = embeddings[0]
    vector_b = embeddings[1]
    
    similarity = np.dot(vector_a, vector_b) / (np.linalg.norm(vector_a) * np.linalg.norm(vector_b))
    return float(similarity)

def get_online_snippets(sentence: str) -> list[dict]:
    """Uses Google Custom Search API to fetch search results (M 1.4)."""
    if not GOOGLE_API_KEY or not GOOGLE_CSE_ID:
        print("WARNING: Google API keys not set. Skipping live search.")
        return [] 

    url = "https://www.googleapis.com/customsearch/v1"
    params = {
        'key': GOOGLE_API_KEY,
        'cx': GOOGLE_CSE_ID,
        'q': sentence,
        'num': 5,
        'safe': 'active'
    }
    
    try:
        response = requests.get(url, params=params, timeout=5)
        response.raise_for_status() 
        data = response.json()
        
        snippets = []
        if 'items' in data:
            for item in data['items']:
                snippets.append({
                    "text": item.get('snippet', ''),
                    "source": item.get('displayLink', 'Unknown Source'),
                    "link": item.get('link', '#')
                })
        return snippets
        
    except requests.exceptions.RequestException as e:
        print(f"Error during Google Search API call: {e}")
        return []


async def perform_plagiarism_check(input_text: str) -> PlagiarismReport:
    """Central function containing the core AI logic."""
    if ST_MODEL is None:
        raise HTTPException(status_code=503, detail="AI Model not loaded. Service unavailable.")

    input_sentences = preprocess_text(input_text)
    plagiarized_sentences = []

    total_sentences = len(input_sentences) 

    for input_sentence in input_sentences:
        
        search_results = get_online_snippets(input_sentence)
        if not search_results: continue
        
        # M 1.5: Compare input against all snippets
        max_similarity = 0.0
        best_match = None
        
        comparison_texts = [input_sentence] + [res['text'] for res in search_results]
        
        # Encode all texts in one batch for speed
        embeddings = ST_MODEL.encode(comparison_texts)
        input_embedding = embeddings[0]
        snippet_embeddings = embeddings[1:]
        
        for i, snippet_embedding in enumerate(snippet_embeddings):
            # Calculate Cosine Similarity
            similarity = np.dot(input_embedding, snippet_embedding) / \
                         (np.linalg.norm(input_embedding) * np.linalg.norm(snippet_embedding))
            
            if similarity > max_similarity:
                max_similarity = similarity
                best_match = search_results[i]
        
        # M 4.D: Flag Plagiarism
        if max_similarity >= SIMILARITY_THRESHOLD and best_match:
            plagiarized_sentences.append(
                PlagiarismResult(
                    text=input_sentence,
                    similarity=round(max_similarity, 4),
                    source=best_match['source'],
                    source_url=best_match['link']
                )
            )

    # --- Result Analyzer (M 4.D) ---
    plagiarized_count = len(plagiarized_sentences)
    
    if total_sentences == 0:
        originality_score = 100.0
    else:
        plagiarism_score = (plagiarized_count / total_sentences) * 100
        originality_score = round(100.0 - plagiarism_score, 2)

    return PlagiarismReport(
        originality=originality_score,
        plagiarized_sentences=plagiarized_sentences
    )

# --- FastAPI Endpoints ---

@app.get("/")
def health_check():
    """Health check endpoint."""
    return {"status": "ok", "message": "Plagiarism Checker API is running."}

@app.post("/check", response_model=PlagiarismReport)
async def check_plagiarism_unified(
    text: str = Form(None), # For text area input
    file: UploadFile = File(None) # For file upload
):
    """Handles both direct text input (via form field 'text') and file uploads (M 2.5)."""
    input_text = ""
    
    if file:
        file_content = await file.read()
        
        if file.filename.endswith('.docx'):
            input_text = extract_text_from_docx(file_content)
        elif file.filename.endswith('.pdf'):
            input_text = extract_text_from_pdf(file_content)
        elif file.filename.endswith('.txt'):
            input_text = file_content.decode('utf-8')
        else:
            raise HTTPException(status_code=400, detail="Unsupported file type. Please upload .txt, .docx, or .pdf.")
            
    elif text:
        input_text = text
    
    if not input_text:
        raise HTTPException(status_code=400, detail="Input (text or file content) cannot be empty.")
        
    return await perform_plagiarism_check(input_text)
