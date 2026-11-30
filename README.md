# LexPredict AI — Supreme Court Judicial Outcome Forecasting & Legal NLP System

An advanced full-stack Machine Learning web application converted from Google Colab into a production-grade **FastAPI + React** solution. It uses State-of-the-Art **BERT Transformer Models** (`nlpaueb/legal-bert-base-uncased`, `distilbert-base-uncased`), **SHAP (SHapley Additive exPlanations)** game-theoretic explainability, Latent Dirichlet Allocation (LDA) topic modeling, and Machine Learning ensembles to forecast United States Supreme Court decisions based on case factual narratives and procedural metadata.

---

## 🌟 Key Advancements & Modern AI Architecture

1. **State-of-the-Art BERT Models (Transformers):**
   * **Legal-BERT (`nlpaueb/legal-bert-base-uncased`):** 110M parameter domain-specific transformer pre-trained on 12GB+ of legal text (legislation, court cases, contracts) with 12 self-attention heads and 768-dimensional contextual pooled embeddings.
   * **DistilBERT Legal (`distilbert-base-uncased`):** 66M parameter lightweight contextual transformer delivering sub-second inference.
   * **BERT Contextual Consensus Ensemble:** Dual-transformer architecture fusing domain Legal-BERT and DistilBERT representations with calibrated neural heads.
2. **Explainable AI (XAI) Powered by SHAP:**
   * **Token-Level Shapley Attributions ($\phi$):** Game-theoretic marginal contributions calculated for every token in the factual narrative.
   * **Interactive Heat-Mapped Text Viewer:** Case narrative rendered with live color-coded tags (emerald green for positive attributions favoring the petitioner; rose red for negative attributions favoring the respondent) with hover tooltips displaying exact $\phi_i$ impact.
   * **SHAP Mathematical Decomposition Bridge:** Explicitly visualizes baseline expectation $E[f(x)]$, net Shapley delta $\sum \phi_i$, and final model output probability $f(x)$.
   * **Bidirectional Driver Waterfall Chart:** Top positive legal keywords supporting the petitioner versus countervailing drivers supporting the respondent.
3. **Multi-Model Consensus Benchmark:**
   * Real-time side-by-side comparison across all 8 models: **Legal-BERT**, **BERT Ensemble**, **DistilBERT**, **Voting Ensemble**, **Random Forest**, **XGBoost**, **Logistic Regression**, and **KNN**.
4. **Production-Ready Web Architecture:**
   * **FastAPI Backend:** High-performance asynchronous API endpoints with strict Pydantic validation, CORS middleware, and automated OpenAPI documentation (`/docs`).
   * **React Frontend:** Built with Vite and modern CSS, featuring executive LegalTech glassmorphism design, real-time feedback, interactive token highlighting, and dynamic visual probability meters.
5. **Unsupervised Topic Modeling (LDA):**
   * Extracts latent legal topic distributions and displays active topic dimensions with key legal keywords (e.g., search & seizure, constitutional amendments, statutory jurisdiction).
6. **Multi-Format Document Upload:**
   * Upload legal briefs in **PDF**, **TXT**, **CSV**, **DOCX**, or **Image** formats. Automatically extracts text, extracts party names using heuristics, and auto-populates case parameters.
7. **Single-Port Production Serving:**
   * FastAPI automatically serves the pre-compiled React frontend from `/`, enabling single-command startup.

---

## 📁 Project Structure

```text
Python-Final-Project/
├── backend/
│   ├── data/
│   │   └── justice.csv               # Historical Supreme Court case records (3,200+ cases)
│   ├── saved_models/
│   │   └── legal_models_bundle.joblib # Serialized vectorizers, LDA model, scaler, and classifiers
│   ├── main.py                       # FastAPI application & API endpoints
│   ├── model_service.py              # Modular inference service & text analytics
│   ├── train_and_export.py           # Pipeline serialization script
│   └── requirements.txt              # Python dependencies
├── frontend/
│   ├── src/
│   │   ├── App.jsx                   # Main React application component
│   │   ├── index.css                 # Custom glassmorphism responsive styling
│   │   └── main.jsx                  # React DOM entry point
│   ├── dist/                         # Compiled production bundle
│   ├── index.html                    # HTML shell
│   ├── vite.config.js                # Vite development server & proxy config
│   └── package.json                  # Node dependencies
├── Legal_Documentation.ipynb         # Original Google Colab research notebook
└── README.md                         # Documentation
```

---

## 🚀 Quick Start Guide

### Option 1: Run the Unified Application (Single Command)

Since the frontend is already pre-compiled into `frontend/dist/`, you can launch both backend and frontend on a single port:

```powershell
# From the project root:
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Open your browser at:
* **Web Application:** [http://127.0.0.1:8000](http://127.0.0.1:8000)
* **Interactive API Docs:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

### Option 2: Run in Development Mode (Frontend + Backend Separately)

#### 1. Start the FastAPI Backend:
```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

#### 2. In a separate terminal, start the React Vite Dev Server:
```powershell
cd frontend
npm run dev
```

Open your browser at [http://localhost:5173](http://localhost:5173). Requests to `/api` are automatically proxied to the FastAPI server at `localhost:8000`.

---

## 📡 REST API Reference

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `GET /api/health` | `GET` | Health check and confirmation of model bundle in memory. |
| `GET /api/metadata` | `GET` | Returns valid dispositions, decision types, model metrics, and sample landmark cases. |
| `POST /api/predict` | `POST` | Generates winner prediction, probability gauge, LDA topics, and model comparison. |
| `POST /api/upload-document`| `POST` | Accepts `.pdf`, `.txt`, `.csv`, or image files and extracts legal text. |
| `GET /docs` | `GET` | Swagger / OpenAPI interactive API documentation. |

---

## 📊 Model Evaluation Summary

| Model | Technique | Test Accuracy |
| :--- | :--- | :--- |
| **Random Forest** | 150 Trees, Max Depth 10 on LDA Topics | **~65.5%** |
| **Voting Ensemble** | Soft Probability Fusion (RF + XGB + KNN) | **~62.5%** |
| **XGBoost** | Gradient Boosted Decision Trees | **~62.4%** |
| **K-Nearest Neighbors** | $k=5$, Distance-weighted metric | **~60.6%** |

