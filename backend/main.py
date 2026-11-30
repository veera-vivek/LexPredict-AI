import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
try:
    import torch
except Exception as e:
    pass

import io
import re
from typing import Optional, List
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from pypdf import PdfReader
from PIL import Image
import docx
import winocr

try:
    from backend.model_service import predictor_service
except ImportError:
    from model_service import predictor_service

app = FastAPI(
    title="LexPredict - Supreme Court Decision Forecasting API",
    description="FastAPI service for NLP-driven judicial outcome prediction and topic analysis.",
    version="1.0.0"
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "*"
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic Schemas
class CasePredictionRequest(BaseModel):
    facts: str = Field(..., min_length=10, description="Factual narrative of the legal case")
    decision_type: str = Field(default="majority opinion", description="Type of Supreme Court ruling")
    disposition: str = Field(default="Pending / Under Review (Predict from Facts Alone)", description="Action taken on the lower court ruling")
    first_party: str = Field(default="Petitioner", description="Name of the appellant / first party")
    second_party: str = Field(default="Respondent", description="Name of the appellee / second party")
    model: str = Field(default="voting_ensemble", description="Selected ML model identifier")

class TextParseRequest(BaseModel):
    text: str = Field(..., min_length=5, description="Raw case text to parse metadata from")

# Landmark cases for 1-click exploration
SAMPLE_CASES: List[dict] = [
    {
        "id": "miranda-v-arizona",
        "title": "Miranda v. Arizona (1966)",
        "year": 1966,
        "first_party": "Ernesto Miranda",
        "second_party": "State of Arizona",
        "decision_type": "majority opinion",
        "disposition": "reversed",
        "issue_area": "Criminal Procedure",
        "actual_winner": "Ernesto Miranda (Petitioner)",
        "facts": (
            "On March 13, 1963, Ernesto Miranda was arrested in his house and brought to the police station "
            "where he was questioned by police officers in connection with a kidnapping and rape. "
            "After two hours of interrogation, the police obtained a written confession from Miranda. "
            "The written confession was admitted into evidence at trial despite the objection of the defense attorney "
            "because the police officers had not advised Miranda of his constitutional right to have an attorney present "
            "during the interrogation, violating the Fifth Amendment privilege against self-incrimination."
        )
    },
    {
        "id": "brown-v-board",
        "title": "Brown v. Board of Education (1954)",
        "year": 1954,
        "first_party": "Oliver Brown et al.",
        "second_party": "Board of Education of Topeka",
        "decision_type": "majority opinion",
        "disposition": "reversed",
        "issue_area": "Civil Rights",
        "actual_winner": "Oliver Brown et al. (Petitioner)",
        "facts": (
            "African American students in Topeka, Kansas had been denied admittance to certain public schools "
            "based on laws allowing public schools to be segregated by race. They argued that such segregation "
            "violated the Equal Protection Clause of the Fourteenth Amendment. The plaintiffs were denied relief "
            "in the lower courts based on the separate but equal doctrine established in Plessy v. Ferguson, "
            "which held that state-sanctioned segregation of public facilities was constitutional so long as "
            "facilities were equal in quality."
        )
    },
    {
        "id": "citizens-united",
        "title": "Citizens United v. Federal Election Commission (2010)",
        "year": 2010,
        "first_party": "Citizens United",
        "second_party": "Federal Election Commission",
        "decision_type": "majority opinion",
        "disposition": "reversed",
        "issue_area": "First Amendment",
        "actual_winner": "Citizens United (Petitioner)",
        "facts": (
            "Citizens United sought an injunction against the Federal Election Commission to prevent the application "
            "of the Bipartisan Campaign Reform Act to its film Hillary: The Movie. The Movie expressed opinions about "
            "whether Senator Hillary Clinton would make a good president. In an attempt to regulate big money campaign "
            "contributions, the BCRA applied a variety of restrictions upon electioneering communications and prohibited "
            "corporations and labor unions from using general treasury funds for election advocacy."
        )
    },
    {
        "id": "riley-v-california",
        "title": "Riley v. California (2014)",
        "year": 2014,
        "first_party": "David Leon Riley",
        "second_party": "State of California",
        "decision_type": "majority opinion",
        "disposition": "reversed",
        "issue_area": "Fourth Amendment / Privacy",
        "actual_winner": "David Leon Riley (Petitioner)",
        "facts": (
            "David Riley belonged to a gang and was stopped while driving with expired registration tags. "
            "During a search of his car incident to arrest, police discovered concealed firearms. "
            "Officers seized Riley's digital smartphone and searched its contents without obtaining a search warrant, "
            "uncovering digital photos and videos connecting him to a prior shooting incident. "
            "The defense moved to suppress the digital evidence as a violation of the Fourth Amendment warrant requirement."
        )
    }
]

FRONTEND_DIST = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend", "dist"))

if os.path.exists(FRONTEND_DIST):
    assets_dir = os.path.join(FRONTEND_DIST, "assets")
    if os.path.exists(assets_dir):
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/")
    def read_root():
        index_file = os.path.join(FRONTEND_DIST, "index.html")
        if os.path.exists(index_file):
            return FileResponse(index_file)
        return {"service": "LexPredict API", "status": "operational", "docs_url": "/docs"}
else:
    @app.get("/")
    def read_root():
        return {"service": "LexPredict API", "status": "operational", "docs_url": "/docs"}

@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": predictor_service.bundle is not None
    }

@app.get("/api/metadata")
def get_metadata():
    try:
        data = predictor_service.get_metadata()
        data["sample_cases"] = SAMPLE_CASES
        return data
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve metadata: {str(e)}")

@app.post("/api/predict")
def predict_case(request: CasePredictionRequest):
    try:
        print(f"\n[INFERENCE REQUEST] Facts: {request.facts[:60]}... (len: {len(request.facts)})")
        print(f"[INFERENCE PARAMS] P1: '{request.first_party}' | P2: '{request.second_party}' | Disp: '{request.disposition}' | Model: '{request.model}'")

        if not request.facts or len(request.facts.strip()) < 10:
            raise HTTPException(status_code=400, detail="Case facts must contain at least 10 characters.")

        result = predictor_service.predict(
            facts=request.facts,
            decision_type=request.decision_type,
            disposition=request.disposition,
            first_party=request.first_party,
            second_party=request.second_party,
            selected_model=request.model
        )
        print(f"[INFERENCE RESULT] Winner: '{result['prediction']['winner_party']}' | Win%: {result['prediction']['win_probability_pct']}% | Confidence: {result['prediction']['confidence_score']}% | Risk: {result['prediction']['risk_assessment']}")
        return {
            "status": "success",
            "data": result
        }
    except HTTPException:
        raise
    except Exception as e:
        print(f"[INFERENCE ERROR] {e}")
        raise HTTPException(status_code=500, detail=f"Inference execution error: {str(e)}")

def clean_party_string(s: str) -> str:
    """Removes common legal boilerplate from party name candidates."""
    s = re.sub(r'^(In re|Matter of|State of|Commonwealth of|United States of)\s+', '', s, flags=re.IGNORECASE)
    s = re.sub(r'[\(\[\{].*?[\)\]\}]', '', s)
    s = re.sub(r'\b(Petitioner|Respondent|Appellant|Appellee|Plaintiff|Defendant|et al\.?)\b', '', s, flags=re.IGNORECASE)
    s = re.sub(r'[^a-zA-Z\s\.,\'-]', '', s)
    return s.strip()

def parse_case_metadata_from_text(raw_text: str) -> dict:
    """Heuristic extraction of case caption, parties, disposition, and decision type from text."""
    hints = {
        "case_name": "",
        "first_party": "",
        "second_party": "",
        "disposition": "Pending / Under Review (Predict from Facts Alone)",
        "decision_type": "majority opinion",
        "detected_sections": []
    }
    if not raw_text:
        return hints

    # 1. Search for caption: "X v. Y" or "X vs. Y" or "X versus Y"
    caption_match = re.search(
        r'([A-Z][a-zA-Z0-9\s\.,\'-]{2,40}?)\s+(?:v\.?|vs\.?|versus|AGAINST)\s+([A-Z][a-zA-Z0-9\s\.,\'-]{2,40}?)(?:\n|\r|\.|\,|$)',
        raw_text
    )
    if caption_match:
        p1 = clean_party_string(caption_match.group(1))
        p2 = clean_party_string(caption_match.group(2))
        if len(p1) > 2 and len(p2) > 2:
            hints["first_party"] = p1
            hints["second_party"] = p2
            hints["case_name"] = f"{p1} v. {p2}"

    # Explicit labels if caption regex missed:
    if not hints["first_party"]:
        p1_match = re.search(r'\b(?:petitioner|appellant|plaintiff|complainant)\s*[:\-]\s*([A-Za-z0-9\s\.,\'-]{2,35})', raw_text, re.IGNORECASE)
        if p1_match:
            hints["first_party"] = clean_party_string(p1_match.group(1))
    if not hints["second_party"]:
        p2_match = re.search(r'\b(?:respondent|appellee|defendant|accused)\s*[:\-]\s*([A-Za-z0-9\s\.,\'-]{2,35})', raw_text, re.IGNORECASE)
        if p2_match:
            hints["second_party"] = clean_party_string(p2_match.group(1))

    if not hints["case_name"] and hints["first_party"] and hints["second_party"]:
        hints["case_name"] = f"{hints['first_party']} v. {hints['second_party']}"

    # 2. Disposition detection
    text_lower = raw_text.lower()
    if "reversed and remanded" in text_lower:
        hints["disposition"] = "reversed and remanded"
    elif "reversed in part" in text_lower:
        hints["disposition"] = "reversed in part"
    elif "vacated and remanded" in text_lower or "vacated" in text_lower or "remanded" in text_lower:
        hints["disposition"] = "vacated and remanded"
    elif any(k in text_lower for k in ["reversed", "quashed", "set aside", "overruled", "overturned"]):
        hints["disposition"] = "reversed"
    elif any(k in text_lower for k in ["affirmed", "upheld", "dismissed the appeal", "appeal dismissed"]):
        hints["disposition"] = "affirmed"

    # 3. Decision Type detection
    if "per curiam" in text_lower:
        hints["decision_type"] = "per curiam"
    elif "plurality" in text_lower:
        hints["decision_type"] = "plurality opinion"
    elif "equally divided" in text_lower:
        hints["decision_type"] = "equally divided"
    elif "dismissal" in text_lower or "dismissed" in text_lower:
        hints["decision_type"] = "dismissal"

    # 4. Extract citations
    try:
        hints["detected_sections"] = predictor_service.extract_legal_sections(raw_text)
    except Exception:
        hints["detected_sections"] = []

    return hints

@app.post("/api/parse-case-text")
def parse_case_text(payload: TextParseRequest):
    """
    Intelligently inspects raw case facts/text and extracts caption, parties,
    disposition, decision type, and statutory citations.
    """
    parsed = parse_case_metadata_from_text(payload.text)
    return {
        "status": "success",
        "data": parsed
    }

@app.post("/api/upload-document")
async def upload_document(file: UploadFile = File(...)):
    """
    High-fidelity extraction supporting PDF, DOCX, TXT, CSV, and image documents via native OCR.
    """
    try:
        filename = file.filename or "uploaded_document"
        base_name, ext = os.path.splitext(filename)
        ext = ext.lower()
        contents = await file.read()

        extracted_text = ""
        metadata_hints = {
            "case_name": base_name.replace("_", " ").replace("-", " ").title(),
            "first_party": "",
            "second_party": "",
            "detected_file_type": ext
        }

        # 1. PDF Extraction
        if ext == ".pdf":
            try:
                pdf_reader = PdfReader(io.BytesIO(contents))
                pages_text = []
                for page in pdf_reader.pages[:25]:  # Read up to 25 pages
                    t = page.extract_text()
                    if t and t.strip():
                        pages_text.append(t.strip())
                extracted_text = "\n\n".join(pages_text).strip()
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"PDF parsing failed: {str(e)}")

        # 2. Word (.docx) Extraction
        elif ext == ".docx":
            try:
                doc = docx.Document(io.BytesIO(contents))
                paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
                for table in doc.tables:
                    for row in table.rows:
                        row_t = " | ".join([c.text.strip() for c in row.cells if c.text.strip()])
                        if row_t:
                            paragraphs.append(row_t)
                extracted_text = "\n\n".join(paragraphs).strip()
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"DOCX parsing failed: {str(e)}")

        # 3. Plain Text / Markdown / CSV
        elif ext in [".txt", ".md", ".rtf", ".text"]:
            extracted_text = contents.decode("utf-8", errors="ignore").strip()

        elif ext == ".csv":
            import csv
            csv_str = contents.decode("utf-8", errors="ignore")
            reader = csv.DictReader(io.StringIO(csv_str))
            first_row = next(reader, None)
            if first_row and 'facts' in first_row:
                extracted_text = first_row.get('facts', '')
                metadata_hints["first_party"] = first_row.get("first_party", "")
                metadata_hints["second_party"] = first_row.get("second_party", "")
                metadata_hints["case_name"] = first_row.get("name", metadata_hints["case_name"])
            else:
                extracted_text = csv_str[:4000]

        # 4. Scanned Images OCR (PNG, JPG, JPEG, WEBP, BMP)
        elif ext in [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"]:
            try:
                img = Image.open(io.BytesIO(contents))
                ocr_res = await winocr.recognize_pil(img, 'en')
                extracted_text = ocr_res.text.strip()
                if not extracted_text:
                    extracted_text = "No readable text detected in the uploaded image. Please ensure the image is clear and well-lit."
            except Exception as ocr_err:
                raise HTTPException(status_code=400, detail=f"Image OCR processing failed: {str(ocr_err)}")

        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported format '{ext}'. Please upload a PDF, DOCX, TXT, CSV, or Image (PNG/JPG)."
            )

        if not extracted_text:
            raise HTTPException(status_code=400, detail="The document contained no readable text.")

        # Parse metadata hints using unified heuristic parser
        auto_parsed = parse_case_metadata_from_text(extracted_text)
        if auto_parsed.get("case_name") and not metadata_hints["case_name"]:
            metadata_hints["case_name"] = auto_parsed["case_name"]
        if auto_parsed.get("first_party") and not metadata_hints["first_party"]:
            metadata_hints["first_party"] = auto_parsed["first_party"]
        if auto_parsed.get("second_party") and not metadata_hints["second_party"]:
            metadata_hints["second_party"] = auto_parsed["second_party"]
        metadata_hints["disposition"] = auto_parsed.get("disposition", "Pending / Under Review (Predict from Facts Alone)")
        metadata_hints["decision_type"] = auto_parsed.get("decision_type", "majority opinion")
        metadata_hints["detected_sections"] = auto_parsed.get("detected_sections", [])

        return {
            "status": "success",
            "filename": filename,
            "file_size_kb": round(len(contents) / 1024, 1),
            "extracted_text": extracted_text,
            "extracted_character_count": len(extracted_text),
            "metadata_hints": metadata_hints
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"File extraction error: {str(e)}")

# Fallback SPA routing
if os.path.exists(FRONTEND_DIST):
    @app.get("/{full_path:path}")
    async def serve_spa_fallback(full_path: str):
        if full_path.startswith("api") or full_path.startswith("docs") or full_path.startswith("openapi.json"):
            raise HTTPException(status_code=404, detail="Not found")
        index_file = os.path.join(FRONTEND_DIST, "index.html")
        if os.path.exists(index_file):
            return FileResponse(index_file)
        raise HTTPException(status_code=404, detail="Not found")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
