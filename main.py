from fastapi import FastAPI, UploadFile, File, HTTPException
import pdfplumber
import io
import re
from pydantic import BaseModel
from typing import List
import torch 

# --- Import the transformers pipeline ---
from transformers import pipeline

# --- NEW: Import SentenceTransformers ---
from sentence_transformers import SentenceTransformer, util

# --- Model 1: Zero-Shot Classifier ---
try:
    print("Loading Zero-Shot Classification model (facebook/bart-large-mnli)...")
    classifier = pipeline("zero-shot-classification", 
                            model="facebook/bart-large-mnli")
    print("Classifier model loaded successfully.")
except Exception as e:
    print(f"Error loading classifier: {e}")
    classifier = None

# --- Model 2: Question Answering (T5) ---
try:
    print("Loading Question-Answering model (google/flan-t5-base)...")
    qa_pipeline = pipeline("text2text-generation", 
                           model="google/flan-t5-base")
    print("Q&A model loaded successfully.")
except Exception as e:
    print(f"Error loading Q&A model: {e}")
    qa_pipeline = None

# --- Model 3: Summarization (BART) ---
try:
    print("Loading Summarization model (facebook/bart-large-cnn)...")
    summarizer = pipeline("summarization", 
                          model="facebook/bart-large-cnn")
    print("Summarization model loaded successfully.")
except Exception as e:
    print(f"Error loading Summarization model: {e}")
    summarizer = None

# --- NEW: Model 4: Sentence-BERT (SBERT) ---
try:
    print("Loading Sentence-BERT model (all-MiniLM-L6-v2)...")
    sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
    print("SBERT model loaded successfully.")
except Exception as e:
    print(f"Error loading SBERT model: {e}")
    sbert_model = None


# 1. FastAPI App Instance
app = FastAPI(
    title="Legal Document Analyzer API",
    description="An AI-powered API for analyzing and verifying legal documents using BART, T5, and BERT.",
    version="0.1.0"
)

# 2. Pydantic Models (for structured data)
class RawTextInput(BaseModel):
    text: str

class Clause(BaseModel):
    title: str
    text: str

class ClauseListInput(BaseModel):
    clauses: List[Clause]

class ClassifiedClause(BaseModel):
    title: str
    text: str
    clause_type: str
    confidence: float

class QAInput(BaseModel):
    context: str
    question: str

# --- NEW: Pydantic Model for Comparison ---
class ComparisonInput(BaseModel):
    text1: str
    text2: str

# 3. Root and Health endpoints
@app.get("/")
def read_root():
    return {"status": "Legal Analyzer API is running!"}

@app.get("/health")
def health_check():
    return {"status": "ok", "message": "API is healthy"}

# 4. PDF Extraction Endpoint
@app.post("/api/v1/extract_text")
async def extract_text_from_pdf(file: UploadFile = File(...)):
    # ... (same code as before)
    if file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload a PDF.")
    try:
        file_content = await file.read()
        with io.BytesIO(file_content) as pdf_stream:
            with pdfplumber.open(pdf_stream) as pdf:
                full_text = ""
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        full_text += page_text + "\n\n"
            if not full_text:
                raise HTTPException(status_code=404, detail="No text found in the PDF.")
            return {
                "filename": file.filename,
                "content_type": file.content_type,
                "extracted_text": full_text
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing PDF: {str(e)}")


# 5. Clause Segmentation Endpoint
def segment_into_clauses(raw_text: str) -> list[dict]:
    # ... (same code as before)
    pattern = r'\n\s*((?:\d+\.|[A-Z]\.)\s+[A-Za-z ]{5,})\n'
    parts = re.split(pattern, raw_text)
    clauses = []
    intro_text = parts[0].strip()
    if intro_text:
        clauses.append({"title": "Introduction", "text": intro_text})
    for i in range(1, len(parts), 2):
        if i + 1 < len(parts):
            title = parts[i].strip()
            text = parts[i+1].strip()
            if text:
                clauses.append({"title": title, "text": text})
    if not clauses and raw_text:
        clauses.append({"title": "Full Document", "text": raw_text.strip()})
    return clauses

@app.post("/api/v1/segment_clauses")
async def segment_clauses_endpoint(input_data: RawTextInput):
    # ... (same code as before)
    try:
        clauses = segment_into_clauses(input_data.text)
        if not clauses:
            raise HTTPException(status_code=404, detail="No clauses could be segmented from the text.")
        return {
            "segment_count": len(clauses),
            "clauses": clauses
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error segmenting text: {str(e)}")


# 6. Clause Classification Endpoint
@app.post("/api/v1/classify_clauses", response_model=List[ClassifiedClause])
async def classify_clauses_endpoint(input_data: ClauseListInput):
    # ... (same code as before)
    if not classifier:
        raise HTTPException(status_code=503, detail="Classifier model is not loaded.")
    candidate_labels = [
        "Termination", "Confidentiality", "Payment Terms", 
        "Governing Law", "Liability", "Non-compete", 
        "Introduction", "Other"
    ]
    classified_clauses = []
    for clause in input_data.clauses:
        text_to_classify = clause.text[:1024]
        try:
            result = classifier(text_to_classify, candidate_labels)
            classified_clause = ClassifiedClause(
                title=clause.title,
                text=clause.text,
                clause_type=result['labels'][0],
                confidence=result['scores'][0]
            )
            classified_clauses.append(classified_clause)
        except Exception as e:
             classified_clauses.append(ClassifiedClause(
                title=clause.title,
                text=clause.text,
                clause_type=f"Error: {str(e)}",
                confidence=0.0
            ))
    return classified_clauses

# 7. Q&A Endpoint
@app.post("/api/v1/ask_question")
async def ask_question_endpoint(input_data: QAInput):
    # ... (same code as before)
    if not qa_pipeline:
         raise HTTPException(status_code=503, detail="Q&A model is not loaded.")
    try:
        prompt = f"""
        Given the following contract text:
        ---
        {input_data.context}
        ---
        Answer the following question: {input_data.question}
        """
        result = qa_pipeline(prompt, max_length=100)
        return {
            "question": input_data.question,
            "answer": result[0]['generated_text']
        }
    except Exception as e:
        raise HTTPException(status_code=500, detailf="Error during Q&A: {str(e)}")

# 8. Summarization Endpoint
@app.post("/api/v1/summarize")
async def summarize_endpoint(input_data: RawTextInput):
    # ... (same code as before)
    if not summarizer:
         raise HTTPException(status_code=503, detail="Summarization model is not loaded.")
    try:
        max_input_length = 1024
        truncated_text = input_data.text[:max_input_length*4] 
        result = summarizer(
            truncated_text, 
            max_length=150,
            min_length=30,
            do_sample=False
        )
        return {
            "original_text_length": len(input_data.text),
            "summary": result[0]['summary_text']
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during summarization: {str(e)}")

# 9. --- NEW ENDPOINT (Blueprint Step 5 - Similarity) ---
@app.post("/api/v1/compare_text")
async def compare_text_endpoint(input_data: ComparisonInput):
    """
    Compares two strings of text and returns a semantic similarity score.
    Uses Sentence-BERT.
    """
    if not sbert_model:
         raise HTTPException(status_code=503, detail="SBERT model is not loaded.")

    try:
        # Generate embeddings ("fingerprints") for both texts
        embedding1 = sbert_model.encode(input_data.text1, convert_to_tensor=True)
        embedding2 = sbert_model.encode(input_data.text2, convert_to_tensor=True)
        
        # Calculate cosine similarity
        similarity_score = util.cos_sim(embedding1, embedding2)
        
        # The result is a 2D tensor, so we extract the single value
        score = similarity_score.item() 
        
        # Set a threshold for "tampering"
        is_similar = bool(score > 0.90) # You can adjust this 0.90 threshold

        return {
            "text1": input_data.text1,
            "text2": input_data.text2,
            "similarity_score": score,
            "is_semantically_similar": is_similar,
            "threshold": 0.90
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during similarity comparison: {str(e)}")