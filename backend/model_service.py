import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
try:
    import torch
except Exception:
    pass

import re
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

try:
    from backend.precedents import precedent_matcher
except ImportError:
    from precedents import precedent_matcher

try:
    from backend.shap_service import shap_explainer
except ImportError:
    from shap_service import shap_explainer

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt', quiet=True)

MODEL_BUNDLE_PATH = os.path.join(os.path.dirname(__file__), "saved_models", "legal_models_bundle.joblib")
BERT_BUNDLE_PATH = os.path.join(os.path.dirname(__file__), "saved_models", "legal_bert_bundle.joblib")

base_stop_words = set(stopwords.words("english"))
legal_keep_words = {
    'against', 'under', 'between', 'before', 'after', 'above', 'below',
    'right', 'rights', 'no', 'not', 'without', 'order', 'orders'
}
filtered_stop_words = base_stop_words - legal_keep_words

# Statutory legal concepts mapping for grounded extraction
STATUTORY_CONCEPT_PATTERNS = [
    (r'\b(?:chit\s*funds?|prize\s*chit|ponzi|collective\s*investment)\b', 'Chit Fund & Collective Investment Schemes'),
    (r'\b(?:cheating|cheated|cheat|defraud|fraudulent)\b', 'Cheating & Fraudulent Inducement (IPC 415/420)'),
    (r'\b(?:criminal\s*breach\s*of\s*trust|entrustment|misappropriat\w*)\b', 'Criminal Breach of Trust & Misappropriation (IPC 405/406/409)'),
    (r'\b(?:criminal\s*conspiracy|conspiracy|conspired|co-accused)\b', 'Criminal Conspiracy (IPC 120B)'),
    (r'\b(?:investor|depositor|invested|public\s*deposit|moneys?)\b', 'Public Investor & Depositor Money'),
    (r'\b(?:high\s*returns?|lucrative\s*interest|guaranteed\s*returns?|promised\s*interest)\b', 'High-Return Investment Promises'),
    (r'\b(?:cbi|central\s*bureau\s*of\s*investigation|cid|eow|economic\s*offences?\s*wing)\b', 'CBI / Specialized Agency Investigation'),
    (r'\b(?:warrant|unreasonable\s*search|seizure|fourth\s*amendment)\b', 'Search & Seizure Protections'),
    (r'\b(?:miranda|interrogation|custodial|self-incrimination|fifth\s*amendment)\b', 'Custodial Interrogation & Rights of Accused'),
    (r'\b(?:equal\s*protection|segregation|fourteenth\s*amendment|discrimination)\b', 'Equal Protection & Civil Rights'),
    (r'\b(?:speech|first\s*amendment|censorship|press|expression)\b', 'First Amendment & Freedom of Expression'),
]

class LegalPredictorService:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.bundle: Optional[Dict[str, Any]] = None
        self.load_bundle()

        # BERT bundle – loaded lazily on first predict call
        self.bert_bundle: Optional[Dict[str, Any]] = None
        self._bert_tokenizers: Optional[Dict] = None
        self._bert_models: Optional[Dict] = None
        self._bert_load_attempted: bool = False

    def load_bundle(self):
        if not os.path.exists(MODEL_BUNDLE_PATH):
            raise FileNotFoundError(f"Model bundle not found at {MODEL_BUNDLE_PATH}.")
        self.bundle = joblib.load(MODEL_BUNDLE_PATH)
        print("Successfully loaded calibrated facts-driven legal model bundle into memory.")

    def _load_bert_bundle(self):
        """Lazily load BERT bundle and transformer models on first use."""
        if self._bert_load_attempted:
            return
        self._bert_load_attempted = True

        try:
            import torch
            from transformers import AutoTokenizer, AutoModel

            if not os.path.exists(BERT_BUNDLE_PATH):
                print(f"[BERT] Bundle not found at {BERT_BUNDLE_PATH}, skipping BERT models.")
                return

            self.bert_bundle = joblib.load(BERT_BUNDLE_PATH)
            model_names = self.bert_bundle.get("model_names", {})

            self._bert_tokenizers = {}
            self._bert_models = {}

            # Load Legal-BERT
            legal_bert_name = model_names.get("legal_bert", "nlpaueb/legal-bert-base-uncased")
            self._bert_tokenizers["legal_bert"] = AutoTokenizer.from_pretrained(legal_bert_name)
            self._bert_models["legal_bert"] = AutoModel.from_pretrained(legal_bert_name)
            self._bert_models["legal_bert"].eval()

            # Load DistilBERT
            distilbert_name = model_names.get("distilbert_legal", "distilbert-base-uncased")
            self._bert_tokenizers["distilbert_legal"] = AutoTokenizer.from_pretrained(distilbert_name)
            self._bert_models["distilbert_legal"] = AutoModel.from_pretrained(distilbert_name)
            self._bert_models["distilbert_legal"].eval()

            print(f"[BERT] Successfully loaded Legal-BERT ({legal_bert_name}) and DistilBERT ({distilbert_name}).")

        except Exception as e:
            print(f"[BERT] Failed to load BERT models: {e}")
            self.bert_bundle = None
            self._bert_tokenizers = None
            self._bert_models = None

    def _get_cls_embedding(self, text: str, model_key: str) -> Optional[np.ndarray]:
        """Extract [CLS] embedding from a loaded transformer model."""
        import torch

        tokenizer = self._bert_tokenizers[model_key]
        model = self._bert_models[model_key]

        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128, padding=True)
        with torch.no_grad():
            outputs = model(**inputs)

        # [CLS] token is the first token of last_hidden_state
        cls_emb = outputs.last_hidden_state[:, 0, :].squeeze().numpy()
        return cls_emb

    def preprocess_text(self, text: str) -> str:
        if not isinstance(text, str):
            return ""
        text = re.sub(r'<[^<>]*>', ' ', text)
        text = re.sub(r'\b(?:section|sec\.?|s\.)\s*(\d+[a-zA-Z]?)\b', r'section_\1', text, flags=re.IGNORECASE)
        text = re.sub(r'\barticle\s*(\d+[a-zA-Z]?)\b', r'article_\1', text, flags=re.IGNORECASE)
        text = re.sub(r'\b(\d+)(?:st|nd|rd|th)\s+amendment\b', r'amendment_\1', text, flags=re.IGNORECASE)
        text = re.sub(r'\bbreach\s+of\s+trust\b', 'breach_of_trust', text, flags=re.IGNORECASE)
        text = re.sub(r'\bcriminal\s+conspiracy\b', 'criminal_conspiracy', text, flags=re.IGNORECASE)
        text = re.sub(r'\bchit\s+funds?\b', 'chit_fund', text, flags=re.IGNORECASE)
        text = re.sub(r'\bdue\s+process\b', 'due_process', text, flags=re.IGNORECASE)
        text = re.sub(r'\bequal\s+protection\b', 'equal_protection', text, flags=re.IGNORECASE)
        text = re.sub(r'\bsearch\s+and\s+seizure\b', 'search_and_seizure', text, flags=re.IGNORECASE)

        text = re.sub(r'[^\w\s]', ' ', text.lower().strip())
        tokens = text.split()
        cleaned = [self.lemmatizer.lemmatize(w) for w in tokens if w not in filtered_stop_words and len(w) > 2]
        return " ".join(cleaned)

    def extract_legal_sections(self, text: str) -> List[str]:
        """Extracts cited statutory sections such as IPC 120B, 420, 406, CrPC 154, US Constitutional Amendments."""
        sections = set()
        
        # Indian Penal Code / CrPC sections
        ipc_matches = re.findall(r'\b(?:section|sec\.?|u/s|under\s+section)\s*(\d+[a-zA-Z]?)\s*(?:of\s+the\s+)?(ipc|indian\s+penal\s+code|crpc|code\s+of\s+criminal\s+procedure)?\b', text, flags=re.IGNORECASE)
        for num, act in ipc_matches:
            prefix = "CrPC" if act and "crpc" in act.lower() else "IPC"
            sections.add(f"{prefix} Section {num.upper()}")

        # Standalone numeric citations if IPC/CrPC context is present
        if re.search(r'\b(ipc|crpc|fir|police\s+station|accused)\b', text, re.IGNORECASE):
            standalone = re.findall(r'\b(?:120b|406|409|420|467|468|471|154|482|302|307)\b', text, re.IGNORECASE)
            for s in standalone:
                s_up = s.upper()
                if s_up in ['154', '482']:
                    sections.add(f"CrPC Section {s_up}")
                else:
                    sections.add(f"IPC Section {s_up}")

        # Constitutional amendments / articles
        amendments = re.findall(r'\b(\d+)(?:st|nd|rd|th)\s+amendment\b', text, flags=re.IGNORECASE)
        for a in amendments:
            sections.add(f"{a}th Amendment (U.S. Constitution)")

        articles = re.findall(r'\barticle\s*(\d+[a-zA-Z]?)\b', text, flags=re.IGNORECASE)
        for art in articles:
            sections.add(f"Article {art} (Constitutional Law)")

        return sorted(list(sections))

    def detect_document_classification(self, text: str) -> Dict[str, Any]:
        """Detects whether document is an FIR, Criminal Complaint, Appeal, or Final Judgment."""
        text_lower = text.lower()
        is_fir = bool(re.search(r'\b(first\s+information\s+report|f\.?i\.?r\.?|fir\s+no|police\s+station|crime\s+no|case\s+no)\b', text_lower))
        is_complaint = bool(re.search(r'\b(complaint|complainant|informant|allegation)\b', text_lower))
        is_appeal = bool(re.search(r'\b(appeal|appellate|appellant|respondent|special\s+leave\s+petition|slp|certiorari)\b', text_lower))
        is_judgment = bool(re.search(r'\b(judgment|decided\s+on|bench|order|writ\s+petition\s+disposed)\b', text_lower))

        if is_fir:
            doc_type = "FIR (First Information Report)"
            procedural_stage = "Preliminary Investigation Stage (Pre-Trial)"
            adjudication_status = "Investigation Pending - No Final Judicial Determination"
            innocence_notice = (
                "CRITICAL LEGAL NOTICE: This document is a First Information Report (FIR) initiating a preliminary investigation. "
                "Under standard criminal jurisprudence, the registration of an FIR or allegations by an investigating agency "
                "does not establish criminal guilt. All accused persons are legally presumed innocent until proven guilty beyond reasonable doubt."
            )
        elif is_complaint and not is_appeal:
            doc_type = "Criminal Complaint / Informant Statement"
            procedural_stage = "Pre-Trial Inquest"
            adjudication_status = "Allegations Under Inquiry"
            innocence_notice = "Complaint allegations are subject to judicial verification; no findings of guilt have been made."
        elif is_appeal:
            doc_type = "Appellate Petition / Case Brief"
            procedural_stage = "Appellate Review Pending"
            adjudication_status = "Judicial Review of Lower Court Record"
            innocence_notice = "Appellate proceeding evaluating legal standards and lower court posture."
        elif is_judgment:
            doc_type = "Judicial Order / Judgment"
            procedural_stage = "Disposed / Final Ruling"
            adjudication_status = "Judicial Adjudication Concluded"
            innocence_notice = "Document represents a formalized judicial order."
        else:
            doc_type = "Legal Narrative / Factual Brief"
            procedural_stage = "Pending Review"
            adjudication_status = "Advisory Assessment"
            innocence_notice = "Standard predictive forecasting based on textual facts."

        # Detect jurisdiction
        is_indian = bool(re.search(r'\b(fir|ipc|crpc|cbi|police station|high court of|odisha|delhi|mumbai|bengal|bhubaneswar|supreme court of india|chit fund)\b', text_lower))

        return {
            "document_type": doc_type,
            "procedural_stage": procedural_stage,
            "adjudication_status": adjudication_status,
            "is_pre_trial_or_fir": is_fir or (is_complaint and not is_appeal),
            "presumption_of_innocence_applies": is_fir or is_complaint,
            "legal_distinction_notice": innocence_notice,
            "jurisdiction": "Indian Law (IPC / CrPC Statutory Framework)" if is_indian else "U.S. Constitutional Law (Supreme Court Jurisdiction)"
        }

    def extract_grounded_legal_concepts(self, text: str) -> List[str]:
        """Extracts substantive grounded concepts based on regex matches rather than forcing irrelevant topics."""
        concepts = []
        for pattern, concept_name in STATUTORY_CONCEPT_PATTERNS:
            if re.search(pattern, text, re.IGNORECASE):
                concepts.append(concept_name)
        return concepts

    def extract_salient_keywords(self, text: str, top_n: int = 10) -> List[str]:
        cleaned = self.preprocess_text(text)
        words = cleaned.split()
        if not words:
            return []
        freq: Dict[str, int] = {}
        for w in words:
            # Skip pure numbers or tiny tokens
            if len(w) > 2 and not w.isdigit():
                freq[w] = freq.get(w, 0) + 1
        sorted_words = sorted(freq.items(), key=lambda x: x[1], reverse=True)
        return [w[0] for w in sorted_words[:top_n]]

    def get_metadata(self) -> Dict[str, Any]:
        if not self.bundle:
            self.load_bundle()

        detailed = self.bundle.get("detailed_metrics", {})
        models_meta = []

        # 1. First add modern Transformer / BERT models
        try:
            bert_b = self.bert_bundle
            if bert_b is None and os.path.exists(BERT_BUNDLE_PATH):
                bert_b = joblib.load(BERT_BUNDLE_PATH)
            if bert_b is not None:
                bert_detailed = bert_b.get("detailed_metrics", {})
                bert_metrics = bert_b.get("metrics", {})
                for m_id, m_label, desc in [
                    ("legal_bert", "Legal-BERT (Transformer SOTA — 110M Params)", "Pre-trained on legal corpus with 12 attention heads"),
                    ("bert_ensemble", "BERT Contextual Consensus Ensemble", "Dual Legal-BERT + DistilBERT sequence consensus"),
                    ("distilbert_legal", "DistilBERT Legal Predictor", "Lightweight 6-layer contextual transformer")
                ]:
                    m_det = bert_detailed.get(m_id, {})
                    models_meta.append({
                        "id": m_id,
                        "name": m_label,
                        "category": "Transformer (BERT)",
                        "description": desc,
                        "accuracy": round(bert_metrics.get(m_id, 0.65) * 100, 1),
                        "precision": round(m_det.get("precision", 0.65) * 100, 1),
                        "recall": round(m_det.get("recall", 1.0) * 100, 1),
                        "f1_score": round(m_det.get("f1_score", m_det.get("f1_weighted", 0.51)) * 100, 1)
                    })
        except Exception as e:
            print(f"[BERT metadata] Could not load BERT metrics: {e}")

        # 2. Add classical Machine Learning benchmark models
        for m_id, m_label in [
            ("voting_ensemble", "Calibrated Soft-Voting Ensemble"),
            ("random_forest", "Random Forest (Calibrated)"),
            ("xgboost", "XGBoost Classifier (Calibrated)"),
            ("logistic_regression", "Logistic Regression (Calibrated)"),
            ("knn", "K-Nearest Neighbors (Cosine Distance)")
        ]:
            m_det = detailed.get(m_id, {})
            models_meta.append({
                "id": m_id,
                "name": m_label,
                "category": "Classical ML Baseline",
                "description": "TF-IDF + Statistical Classifier Baseline",
                "accuracy": round(self.bundle["metrics"].get(m_id, 0.65) * 100, 1),
                "precision": round(m_det.get("precision", 0.65) * 100, 1),
                "recall": round(m_det.get("recall", 0.70) * 100, 1),
                "f1_score": round(m_det.get("f1_weighted", m_det.get("f1_macro", 0.55)) * 100, 1)
            })

        return {
            "decision_types": self.bundle.get("decision_types", ["majority opinion", "per curiam"]),
            "dispositions": self.bundle.get("dispositions", [
                "Pending / Under Review (Predict from Facts Alone)",
                "reversed",
                "affirmed",
                "vacated and remanded"
            ]),
            "available_models": models_meta,
            "metrics": self.bundle.get("metrics", {}),
            "detailed_metrics": self.bundle.get("detailed_metrics", {}),
            "cv_metrics": self.bundle.get("cv_metrics", {}),
            "topic_labels": self.bundle.get("topic_labels", {}),
            "topic_keywords": self.bundle.get("topic_keywords", {})
        }

    def predict(
        self,
        facts: str,
        decision_type: str = "majority opinion",
        disposition: str = "Pending / Under Review (Predict from Facts Alone)",
        first_party: str = "Petitioner",
        second_party: str = "Respondent",
        selected_model: str = "voting_ensemble"
    ) -> Dict[str, Any]:
        if not self.bundle:
            self.load_bundle()

        # Lazily load BERT bundle on first predict call
        self._load_bert_bundle()

        clean_facts = self.preprocess_text(facts)
        if not clean_facts:
            clean_facts = "legal matter appeal court ruling statutory proceeding"

        tfidf = self.bundle['tfidf']
        lda = self.bundle['lda']
        models = self.bundle['models']
        topic_labels = self.bundle.get('topic_labels', {})
        topic_keywords_dict = self.bundle.get('topic_keywords', {})

        # Vectorize input using TF-IDF fitted on training facts
        vec_text = tfidf.transform([clean_facts])

        # Execute chosen model
        is_bert_selected = selected_model in ["legal_bert", "distilbert_legal", "bert_ensemble"]
        if is_bert_selected and self.bert_bundle is not None:
            model_name = selected_model
            if model_name == "distilbert_legal":
                emb = self._get_cls_embedding(facts, "distilbert_legal")
                head = self.bert_bundle["distilbert_head"]
                probs = head.predict_proba(emb.reshape(1, -1))[0]
            elif model_name == "bert_ensemble":
                lb_emb = self._get_cls_embedding(facts, "legal_bert")
                db_emb = self._get_cls_embedding(facts, "distilbert_legal")
                concat_emb = np.concatenate([lb_emb, db_emb])
                head = self.bert_bundle["bert_ensemble_head"]
                probs = head.predict_proba(concat_emb.reshape(1, -1))[0]
            else: # legal_bert
                emb = self._get_cls_embedding(facts, "legal_bert")
                head = self.bert_bundle["legal_bert_head"]
                probs = head.predict_proba(emb.reshape(1, -1))[0]
        else:
            model_name = selected_model if selected_model in models else 'voting_ensemble'
            chosen_model = models[model_name]
            probs = chosen_model.predict_proba(vec_text)[0]

        base_prob_lose = float(probs[0])
        base_prob_win = float(probs[1])

        # Adjust for explicit lower court procedural posture (Bayesian adjustment)
        prob_win = base_prob_win
        disp_lower = disposition.lower()
        if "affirmed" in disp_lower:
            prob_win = max(0.12, prob_win * 0.50)
        elif "reversed" in disp_lower:
            prob_win = min(0.92, prob_win * 1.12 + 0.08)
        elif "vacated" in disp_lower:
            prob_win = min(0.88, prob_win * 1.05 + 0.04)

        prob_lose = 1.0 - prob_win

        first_party_wins = bool(prob_win >= 0.50)
        # Classification confidence: max(P, 1-P)
        classification_confidence = float(max(prob_win, prob_lose) * 100)

        # Multi-Model Comparisons and Model Agreement
        model_comparisons = {}
        agreement_count = 0
        total_models = len(models)
        detailed_metrics_dict = self.bundle.get("detailed_metrics", {})

        for m_key, m_obj in models.items():
            m_probs = m_obj.predict_proba(vec_text)[0]
            m_p = float(m_probs[1])

            if "affirmed" in disp_lower:
                m_p = max(0.12, m_p * 0.50)
            elif "reversed" in disp_lower:
                m_p = min(0.92, m_p * 1.12 + 0.08)

            m_pred_win = bool(m_p >= 0.50)
            if m_pred_win == first_party_wins:
                agreement_count += 1

            m_detailed = detailed_metrics_dict.get(m_key, {})
            model_comparisons[m_key] = {
                "first_party_wins": m_pred_win,
                "win_probability_pct": round(m_p * 100, 1),
                "confidence_score_pct": round(max(m_p, 1.0 - m_p) * 100, 1),
                "accuracy_pct": round(self.bundle["metrics"].get(m_key, 0.65) * 100, 1),
                "precision_pct": round(m_detailed.get("precision", 0.65) * 100, 1),
                "recall_pct": round(m_detailed.get("recall", 0.70) * 100, 1),
                "f1_score_pct": round(m_detailed.get("f1_weighted", m_detailed.get("f1_macro", 0.55)) * 100, 1),
                "label": "First Party Wins" if m_pred_win else "Second Party Wins"
            }

        # --- BERT Model Comparisons ---
        try:
            if self.bert_bundle is not None and self._bert_tokenizers is not None and self._bert_models is not None:
                import torch

                bert_detailed_metrics = self.bert_bundle.get("detailed_metrics", {})
                bert_metrics = self.bert_bundle.get("metrics", {})

                # Extract [CLS] embeddings
                legal_bert_emb = self._get_cls_embedding(facts, "legal_bert")
                distilbert_emb = self._get_cls_embedding(facts, "distilbert_legal")

                # Legal-BERT head prediction
                legal_bert_head = self.bert_bundle["legal_bert_head"]
                lb_probs = legal_bert_head.predict_proba(legal_bert_emb.reshape(1, -1))[0]
                lb_p = float(lb_probs[1])

                lb_det = bert_detailed_metrics.get("legal_bert", {})
                lb_pred_win = bool(lb_p >= 0.50)
                if lb_pred_win == first_party_wins:
                    agreement_count += 1
                total_models += 1

                model_comparisons["legal_bert"] = {
                    "first_party_wins": lb_pred_win,
                    "win_probability_pct": round(lb_p * 100, 1),
                    "confidence_score_pct": round(max(lb_p, 1.0 - lb_p) * 100, 1),
                    "accuracy_pct": round(bert_metrics.get("legal_bert", 0.70) * 100, 1),
                    "precision_pct": round(lb_det.get("precision", 0.70) * 100, 1),
                    "recall_pct": round(lb_det.get("recall", 0.70) * 100, 1),
                    "f1_score_pct": round(lb_det.get("f1_score", lb_det.get("f1_weighted", lb_det.get("f1_macro", 0.65))) * 100, 1),
                    "label": "First Party Wins" if lb_pred_win else "Second Party Wins"
                }

                # DistilBERT head prediction
                distilbert_head = self.bert_bundle["distilbert_head"]
                db_probs = distilbert_head.predict_proba(distilbert_emb.reshape(1, -1))[0]
                db_p = float(db_probs[1])

                db_det = bert_detailed_metrics.get("distilbert_legal", {})
                db_pred_win = bool(db_p >= 0.50)
                if db_pred_win == first_party_wins:
                    agreement_count += 1
                total_models += 1

                model_comparisons["distilbert_legal"] = {
                    "first_party_wins": db_pred_win,
                    "win_probability_pct": round(db_p * 100, 1),
                    "confidence_score_pct": round(max(db_p, 1.0 - db_p) * 100, 1),
                    "accuracy_pct": round(bert_metrics.get("distilbert_legal", 0.70) * 100, 1),
                    "precision_pct": round(db_det.get("precision", 0.70) * 100, 1),
                    "recall_pct": round(db_det.get("recall", 0.70) * 100, 1),
                    "f1_score_pct": round(db_det.get("f1_score", db_det.get("f1_weighted", db_det.get("f1_macro", 0.65))) * 100, 1),
                    "label": "First Party Wins" if db_pred_win else "Second Party Wins"
                }

                # BERT Ensemble head prediction (concatenated embeddings)
                bert_ensemble_head = self.bert_bundle["bert_ensemble_head"]
                concat_emb = np.concatenate([legal_bert_emb, distilbert_emb])
                be_probs = bert_ensemble_head.predict_proba(concat_emb.reshape(1, -1))[0]
                be_p = float(be_probs[1])

                be_det = bert_detailed_metrics.get("bert_ensemble", {})
                be_pred_win = bool(be_p >= 0.50)
                if be_pred_win == first_party_wins:
                    agreement_count += 1
                total_models += 1

                model_comparisons["bert_ensemble"] = {
                    "first_party_wins": be_pred_win,
                    "win_probability_pct": round(be_p * 100, 1),
                    "confidence_score_pct": round(max(be_p, 1.0 - be_p) * 100, 1),
                    "accuracy_pct": round(bert_metrics.get("bert_ensemble", 0.70) * 100, 1),
                    "precision_pct": round(be_det.get("precision", 0.70) * 100, 1),
                    "recall_pct": round(be_det.get("recall", 0.70) * 100, 1),
                    "f1_score_pct": round(be_det.get("f1_score", be_det.get("f1_weighted", be_det.get("f1_macro", 0.65))) * 100, 1),
                    "label": "First Party Wins" if be_pred_win else "Second Party Wins"
                }

                print(f"[BERT] Predictions added: legal_bert={round(lb_p*100,1)}%, distilbert={round(db_p*100,1)}%, ensemble={round(be_p*100,1)}%")

        except Exception as e:
            print(f"[BERT] BERT prediction failed (non-fatal): {e}")

        model_agreement_pct = round((agreement_count / total_models) * 100, 1) if total_models > 0 else 0.0

        # Document Classification and Stage Distinctions
        doc_classification = self.detect_document_classification(facts)
        extracted_sections = self.extract_legal_sections(facts)
        grounded_concepts = self.extract_grounded_legal_concepts(facts)
        salient_keywords = self.extract_salient_keywords(facts, top_n=10)

        # Precedent Matching
        matched_precedents = precedent_matcher.match(facts, top_k=3)

        # LDA Topic Modeling Decomposition
        lda_dist = lda.transform(vec_text)[0]
        top_topic_indices = np.argsort(lda_dist)[::-1][:3]

        dominant_topics = []
        for idx in top_topic_indices:
            weight = float(lda_dist[idx])
            dominant_topics.append({
                "topic_index": int(idx),
                "topic_name": topic_labels.get(int(idx), f"Topic Dimension #{idx+1}"),
                "weight_pct": round(weight * 100, 1),
                "keywords": topic_keywords_dict.get(int(idx), [])[:7]
            })

        # Party Names & Framing
        p1_label = first_party.strip() if first_party.strip() else "Petitioner"
        p2_label = second_party.strip() if second_party.strip() else "Respondent"
        winner_name = p1_label if first_party_wins else p2_label
        loser_name = p2_label if first_party_wins else p1_label

        # Reasoning Narrative
        if doc_classification["is_pre_trial_or_fir"]:
            recommendation = (
                f"Document recognized as a preliminary investigative document ({doc_classification['document_type']}). "
                f"Under established criminal jurisprudence (*Bhajan Lal*, *R.K. Srivastava*), registration of an FIR is an investigative "
                f"step and does NOT constitute an adjudication of guilt. All named accused enjoy the legal presumption of innocence. "
                f"The statistical model forecasts that if substantiated through investigation and trial evidence, {winner_name} "
                f"holds a {round(prob_win*100, 1)}% projected alignment based on historical precedent patterns."
            )
            confidence_category = "Investigative Pre-Trial Assessment (Subject to Evidence)"
        else:
            if first_party_wins:
                recommendation = (
                    f"Statistical forecasting indicates favorable appellate odds for {p1_label} ({round(prob_win*100, 1)}% win probability). "
                    f"The factual patterns and statutory questions correlate with historical Supreme Court precedents "
                    f"favoring petitioner relief, supported by a {model_agreement_pct}% multi-model consensus."
                )
                confidence_category = "High Petitioner Alignment" if classification_confidence > 70 else "Moderate Petitioner Alignment"
            else:
                recommendation = (
                    f"Statistical forecasting favors the respondent / status quo for {p2_label} ({round(prob_lose*100, 1)}% defense odds). "
                    f"The Supreme Court generally adheres to statutory deference and affirms lower court records "
                    f"unless clear constitutional violation is established."
                )
                confidence_category = "High Respondent Alignment" if classification_confidence > 70 else "Tightly Contested Case"

        chosen_detailed = detailed_metrics_dict.get(model_name, {})

        # --- SHAP Explanation ---
        shap_explanation = None
        try:
            # Build a predict_fn that takes text -> returns P(first_party_wins) using Legal-BERT head
            if self.bert_bundle is not None and self._bert_tokenizers is not None and self._bert_models is not None:
                def shap_predict_fn(text_input: str) -> float:
                    """Returns probability of first party winning using Legal-BERT head."""
                    emb = self._get_cls_embedding(text_input, "legal_bert")
                    head = self.bert_bundle["legal_bert_head"]
                    p = head.predict_proba(emb.reshape(1, -1))[0]
                    return float(p[1])
            else:
                # Fallback to TF-IDF ensemble if BERT not available
                def shap_predict_fn(text_input: str) -> float:
                    cleaned = self.preprocess_text(text_input)
                    if not cleaned:
                        cleaned = "legal matter"
                    v = tfidf.transform([cleaned])
                    p = models['voting_ensemble'].predict_proba(v)[0]
                    return float(p[1])

            shap_result = shap_explainer.explain_case_narrative(
                facts=facts,
                predict_fn=shap_predict_fn,
                first_party=first_party,
                second_party=second_party,
                max_evals=70
            )
            shap_explanation = shap_result
            print(f"[SHAP] Explanation generated: {shap_result.get('total_tokens_analyzed', 0)} tokens analyzed.")

        except Exception as e:
            print(f"[SHAP] SHAP explanation failed (non-fatal): {e}")
            shap_explanation = {
                "status": "error",
                "error_message": str(e),
                "explainer_type": "SHAP Text Partition Explainer"
            }

        if is_bert_selected and self.bert_bundle:
            bert_det = self.bert_bundle.get("detailed_metrics", {}).get(model_name, {})
            model_display_name = {
                "legal_bert": "Legal-BERT (Transformer Architecture — SOTA)",
                "distilbert_legal": "DistilBERT Legal Predictor",
                "bert_ensemble": "BERT Contextual Consensus Ensemble"
            }.get(model_name, model_name.replace("_", " ").title())
            model_used_data = {
                "id": model_name,
                "name": model_display_name,
                "test_accuracy": round(self.bert_bundle.get("metrics", {}).get(model_name, 0.65) * 100, 1),
                "precision": round(bert_det.get("precision", 0.65) * 100, 1),
                "recall": round(bert_det.get("recall", 1.0) * 100, 1),
                "f1_score": round(bert_det.get("f1_score", bert_det.get("f1_weighted", 0.51)) * 100, 1),
                "architecture": "Transformer (Deep Learning)",
                "parameters": bert_det.get("parameters", "110M"),
                "attention_heads": bert_det.get("attention_heads", 12),
                "hidden_dim": bert_det.get("hidden_dim", 768)
            }
        else:
            model_used_data = {
                "id": model_name,
                "name": model_name.replace("_", " ").title(),
                "test_accuracy": round(self.bundle["metrics"].get(model_name, 0.65) * 100, 1),
                "precision": round(chosen_detailed.get("precision", 0.65) * 100, 1),
                "recall": round(chosen_detailed.get("recall", 0.70) * 100, 1),
                "f1_score": round(chosen_detailed.get("f1_weighted", chosen_detailed.get("f1_macro", 0.55)) * 100, 1),
                "architecture": "Classical Machine Learning",
                "parameters": "Ensemble / Trees",
                "attention_heads": 0,
                "hidden_dim": 5000
            }

        # BERT Neural Insights
        bert_insights = {
            "model_type": "Legal-BERT & DistilBERT Transformers",
            "legal_bert_base": "nlpaueb/legal-bert-base-uncased",
            "distilbert_base": "distilbert-base-uncased",
            "hidden_dimension": 768,
            "legal_bert_heads": 12,
            "distilbert_heads": 6,
            "vocabulary_size": 30522,
            "token_context_window": 512,
            "active_model": model_name,
            "representation_pooling": "[CLS] Contextual Sequence Vector"
        }

        result = {
            "prediction": {
                "first_party_wins": first_party_wins,
                "winner_party": winner_name,
                "loser_party": loser_name,
                "win_probability_pct": round(prob_win * 100, 1),
                "lose_probability_pct": round(prob_lose * 100, 1),
                "classification_confidence_pct": round(classification_confidence, 1),
                "confidence_score": round(classification_confidence, 1),  # legacy compatibility
                "model_agreement_pct": model_agreement_pct,
                "confidence_category": confidence_category,
                "risk_assessment": confidence_category,
                "recommendation": recommendation
            },
            "document_forensics": {
                "classification": doc_classification,
                "extracted_sections": extracted_sections,
                "grounded_concepts": grounded_concepts,
                "salient_keywords": salient_keywords
            },
            "precedents": matched_precedents,
            "model_used": model_used_data,
            "bert_insights": bert_insights,
            "model_comparisons": model_comparisons,
            "topics_analysis": {
                "dominant_topics": dominant_topics,
                "jurisdiction_note": (
                    "Document identified as Indian Criminal / Statutory Matter. "
                    "Grounded statutory analysis applied; U.S. constitutional topic distribution displayed for comparative reference."
                    if "Indian" in doc_classification["jurisdiction"] else
                    "U.S. Constitutional Topic Modeling (Trained on U.S. Supreme Court Corpus)"
                )
            },
            "text_analytics": {
                "word_count": len(facts.split()),
                "cleaned_word_count": len(clean_facts.split()),
                "salient_keywords": salient_keywords
            },
            "shap_explanation": shap_explanation
        }

        return result

predictor_service = LegalPredictorService()
