from fastapi import FastAPI, UploadFile, File, HTTPException
import pdfplumber
import io
import re
from pydantic import BaseModel
from typing import List, Optional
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

class ComparisonInput(BaseModel):
    text1: str
    text2: str

# --- (NEW) MODELS FOR MASTER ENDPOINT ---
class AnalysisDetails(BaseModel):
    segment_count: int
    classified_clauses: List[ClassifiedClause]

class FullAnalysisResponse(BaseModel):
    filename: str
    original_text_length: int
    summary: str
    analysis: AnalysisDetails
# --- (END NEW MODELS) ---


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
    
    # --- THIS IS THE FIXED REGEX ---
    # It now looks for "HEADNOTE:", "JUDGE J.--", "Per...", AND your original pattern
    pattern = r'\n\s*((?:--(?:Section|Article).*?)|(?:[A-Z ]{5,}:)|(?:[A-Z ]+ J\.(?:--|:))|(?:Per [A-Z].*?:)|(?:(?:\d+\.|[A-Z]\.)\s+[A-Za-z ]{5,}))\s*\n'
    parts = re.split(pattern, raw_text)
    clauses = []
    
    intro_text = parts[0].strip()
    if intro_text:
        clauses.append({"title": "Introduction", "text": intro_text})
        
    for i in range(1, len(parts), 2):
        if i + 1 < len(parts):
            title = parts[i].strip()
            text = parts[i+1].strip()
            if text: # Only add if there is text
                clauses.append({"title": title, "text": text})

    # If no clauses were found at all, just return the whole doc
    if not clauses and raw_text:
        clauses.append({"title": "Full Document", "text": raw_text.strip()})
        
    return clauses

@app.post("/api/v1/segment_clauses")
async def segment_clauses_endpoint(input_data: RawTextInput):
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
        raise HTTPException(status_code=500, detail=f"Error during Q&A: {str(e)}")

# 8. Summarization Endpoint (WITH THE CRASH FIX)
@app.post("/api/v1/summarize")
async def summarize_endpoint(input_data: RawTextInput):
    """
    Summarizes the input text.
    Automatically handles long documents by "chunking" them.
    Handles very short texts gracefully.
    """
    if not summarizer:
        raise HTTPException(status_code=503, detail="Summarization model is not loaded.")

    try:
        full_text = input_data.text.strip()
        model_max_length_proxy = 3000 
        
        # 1. If text is short, just summarize it directly.
        if len(full_text) <= model_max_length_proxy:
            print("--- Text is short, summarizing directly. ---")
            
            text_word_count = len(full_text.split())
            current_max_length = 150 # <-- THIS IS THE FIX
            
            # --- ROBUST MIN_LENGTH FIX 1 ---
            current_min_length = 30
            if text_word_count <= 50:
                current_min_length = 5
            # Final safety check
            if text_word_count <= current_min_length:
                current_min_length = text_word_count - 1 if text_word_count > 1 else 1
            if current_min_length >= current_max_length:
                current_min_length = int(current_max_length / 2)
            # --- END FIX ---

            result = summarizer(
                full_text, 
                max_length=current_max_length, # <-- THIS IS THE FIX
                min_length=current_min_length, 
                do_sample=False,
                truncation=True
            )
            if not result or 'summary_text' not in result[0]:
                raise HTTPException(status_code=500, detail="Model failed to produce a summary.")
            
            return {
                "original_text_length": len(full_text),
                "summary": result[0]['summary_text'],
                "note": "Summarized as a single text."
            }

        # 2. If text is long, start the "Chunk and Summarize" process
        else:
            print(f"--- Text is long ({len(full_text)} chars). Starting chunk-and-summarize. ---")
            
            chunks = [full_text[i:i + model_max_length_proxy] for i in range(0, len(full_text), model_max_length_proxy)]
            print(f"Split text into {len(chunks)} chunks.")
            
            intermediate_summaries = []
            for i, chunk in enumerate(chunks):
                if not chunk.strip():
                    print(f"Skipping chunk {i+1} (empty).")
                    continue
                
                print(f"Summarizing chunk {i+1}/{len(chunks)}...")
                
                chunk_word_count = len(chunk.split())
                current_max_length = 120 # <-- THIS IS THE FIX

                # --- ROBUST MIN_LENGTH FIX 2 ---
                current_min_length = 20
                if chunk_word_count <= 40:
                    current_min_length = 5
                # Final safety check
                if chunk_word_count <= current_min_length:
                    current_min_length = chunk_word_count - 1 if chunk_word_count > 1 else 1
                if current_min_length >= current_max_length:
                    current_min_length = int(current_max_length / 2)
                # --- END FIX ---

                chunk_result = summarizer(
                    chunk, 
                    max_length=current_max_length, # <-- THIS IS THE FIX
                    min_length=current_min_length, 
                    do_sample=False,
                    truncation=True
                )
                if chunk_result and 'summary_text' in chunk_result[0]:
                    intermediate_summaries.append(chunk_result[0]['summary_text'])
            
            if not intermediate_summaries:
                raise HTTPException(status_code=500, detail="Failed to generate any intermediate summaries.")

            print("Combining intermediate summaries for final pass...")
            combined_text = " ".join(intermediate_summaries)
            
            combined_word_count = len(combined_text.split())
            current_max_length = 150 # <-- THIS IS THE FIX

            # --- ROBUST MIN_LENGTH FIX 3 ---
            current_min_length = 30
            if combined_word_count <= 50:
                current_min_length = 5
            # Final safety check
            if combined_word_count <= current_min_length:
                current_min_length = combined_word_count - 1 if combined_word_count > 1 else 1
            if current_min_length >= current_max_length:
                current_min_length = int(current_max_length / 2)
            # --- END FIX ---

            print("Running final summarization pass...")
            final_result = summarizer(
                combined_text,
                max_length=current_max_length, # <-- THIS IS THE FIX
                min_length=current_min_length, 
                do_sample=False,
                truncation=True 
            )
            
            if not final_result or 'summary_text' not in final_result[0]:
                raise HTTPException(status_code=500, detail="Model failed to produce a final summary.")

            return {
                "original_text_length": len(full_text),
                "summary": final_result[0]['summary_text'],
                "note": f"Full document summarized from {len(chunks)} chunks."
            }
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during summarization: {str(e)}")

# 9. Comparison Endpoint
@app.post("/api/v1/compare_text")
async def compare_text_endpoint(input_data: ComparisonInput):
    if not sbert_model:
         raise HTTPException(status_code=503, detail="SBERT model is not loaded.")
    try:
        embedding1 = sbert_model.encode(input_data.text1, convert_to_tensor=True)
        embedding2 = sbert_model.encode(input_data.text2, convert_to_tensor=True)
        similarity_score = util.cos_sim(embedding1, embedding2)
        score = similarity_score.item() 
        is_similar = bool(score > 0.90)
        return {
            "text1": input_data.text1,
            "text2": input_data.text2,
            "similarity_score": score,
            "is_semantically_similar": is_similar,
            "threshold": 0.90
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during similarity comparison: {str(e)}")


# 10. --- (NEW) MASTER "ANALYZE DOCUMENT" ENDPOINT (WITH ALL FIXES) ---
@app.post("/api/v1/analyze_document", response_model=FullAnalysisResponse)
async def analyze_document_endpoint(
    summarize: bool = True, # <-- ADDED FOR OPTIONAL SUMMARY
    file: UploadFile = File(...)
    ):
    """
    Automated pipeline:
    1. Upload a PDF.
    2. Extracts text.
    3. Summarizes the full text (optional, via ?summarize=true/false).
    4. Segments the text into clauses.
    5. Classifies each clause.
    6. Returns a single, complete analysis.
    """
    
    # --- Step 1: Extract Text ---
    if file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload a PDF.")
    try:
        print("Master: Extracting text...")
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
        print(f"Master: Text extraction complete ({len(full_text)} chars).")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing PDF: {str(e)}")

    
    # --- Step 2: Summarize Text (NOW OPTIONAL AND WITH CRASH FIX) ---
    summary = "" # Default to empty string
    
    if summarize: # <-- CHECK THE QUERY PARAMETER
        if not summarizer:
            print("Master: Summarizer model not loaded, skipping summary.")
            summary = "Error: Summarizer model is not loaded."
        else:
            try:
                print("Master: Starting summarization...")
                full_text_for_summary = full_text.strip()
                model_max_length_proxy = 3000 # More conservative
                
                if len(full_text_for_summary) <= model_max_length_proxy:
                    # --- ROBUST MIN_LENGTH FIX 1 ---
                    text_word_count = len(full_text_for_summary.split())
                    current_max_length = 150 # <-- THIS IS THE FIX
                    current_min_length = 30
                    if text_word_count <= 50:
                        current_min_length = 5
                    if text_word_count <= current_min_length:
                        current_min_length = text_word_count - 1 if text_word_count > 1 else 1
                    if current_min_length >= current_max_length:
                        current_min_length = int(current_max_length / 2)
                    # --- END FIX ---
                    
                    result = summarizer(full_text_for_summary, max_length=current_max_length, min_length=current_min_length, do_sample=False, truncation=True)
                    if result and 'summary_text' in result[0]:
                        summary = result[0]['summary_text']
                else:
                    # Chunking logic
                    chunks = [full_text_for_summary[i:i + model_max_length_proxy] for i in range(0, len(full_text_for_summary), model_max_length_proxy)]
                    intermediate_summaries = []
                    for i, chunk in enumerate(chunks):
                        if not chunk.strip(): 
                            print(f"Master: Skipping chunk {i+1} (empty).")
                            continue
                        
                        print(f"Master: Summarizing chunk {i+1}/{len(chunks)}...")
                        
                        # --- ROBUST MIN_LENGTH FIX 2 ---
                        chunk_word_count = len(chunk.split())
                        current_max_length = 120 # <-- THIS IS THE FIX
                        current_min_length = 20
                        if chunk_word_count <= 40:
                            current_min_length = 5
                        if chunk_word_count <= current_min_length:
                            current_min_length = chunk_word_count - 1 if chunk_word_count > 1 else 1
                        if current_min_length >= current_max_length:
                            current_min_length = int(current_max_length / 2)
                        # --- END FIX ---
                        
                        chunk_result = summarizer(chunk, max_length=current_max_length, min_length=current_min_length, do_sample=False, truncation=True)
                        if chunk_result and 'summary_text' in chunk_result[0]:
                            intermediate_summaries.append(chunk_result[0]['summary_text'])
                    
                    if intermediate_summaries:
                        combined_text = " ".join(intermediate_summaries)
                        
                        # --- ROBUST MIN_LENGTH FIX 3 ---
                        combined_word_count = len(combined_text.split())
                        current_max_length = 150 # <-- THIS IS THE FIX
                        current_min_length = 30
                        if combined_word_count <= 50:
                            current_min_length = 5
                        if combined_word_count <= current_min_length:
                            current_min_length = combined_word_count - 1 if combined_word_count > 1 else 1
                        if current_min_length >= current_max_length:
                            current_min_length = int(current_max_length / 2)
                        # --- END FIX ---
                        
                        final_result = summarizer(combined_text, max_length=current_max_length, min_length=current_min_length, do_sample=False, truncation=True)
                        if final_result and 'summary_text' in final_result[0]:
                            summary = final_result[0]['summary_text']
                
                if not summary: # If something failed
                     summary = "Error: Model failed to produce a final summary."
                print("Master: Summarization complete.")
            except Exception as e:
                print(f"Master: Error during summarization: {e}")
                summary = f"Error during summarization: {str(e)}" # Return error in summary
    else:
        print("Master: Skipping summarization as requested.")
        summary = "Summarization was skipped by the user."

    
    # --- Step 3: Segment Clauses (USING THE FIXED REGEX) ---
    try:
        print("Master: Starting segmentation...")
        segmented_clauses_dict = segment_into_clauses(full_text)
        print(f"Master: Segmentation complete ({len(segmented_clauses_dict)} segments found).")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during segmentation part: {str(e)}")

    
    # --- Step 4: Classify Clauses ---
    classified_clauses_list = []
    if not classifier:
        print("Master: Classifier model not loaded, skipping classification.")
        classified_clauses_list.append(ClassifiedClause(title="Error", text="Classifier model not loaded", clause_type="Error", confidence=0.0))
    else:
        try:
            print("Master: Starting classification...")
            candidate_labels = [
                "Termination", "Confidentiality", "Payment Terms", 
                "Governing Law", "Liability", "Non-compete", 
                "Introduction", "Other"
            ]
            for clause_dict in segmented_clauses_dict:
                text_to_classify = clause_dict.get("text", "")[:1024]
                clause_title = clause_dict.get("title", "Untitled")
                
                if not text_to_classify.strip(): # Skip empty clauses
                     print(f"Master: Skipping clause '{clause_title}' (empty).")
                     continue
                    
                result = classifier(text_to_classify, candidate_labels)
                classified_clause = ClassifiedClause(
                    title=clause_title,
                    text=clause_dict.get("text", ""),
                    clause_type=result['labels'][0],
                    confidence=result['scores'][0]
                )
                classified_clauses_list.append(classified_clause)
            print("Master: Classification complete.")
        except Exception as e:
            print(f"Master: Error during classification: {e}")
            classified_clauses_list = [ClassifiedClause(title="Error", text=f"Error during classification: {str(e)}", clause_type="Error", confidence=0.0)]

    
    # --- Step 5: Assemble and Return Final Response ---
    analysis_details = AnalysisDetails(
        segment_count=len(classified_clauses_list),
        classified_clauses=classified_clauses_list
    )
    
    return FullAnalysisResponse(
        filename=file.filename,
        original_text_length=len(full_text),
        summary=summary,
        analysis=analysis_details
    )