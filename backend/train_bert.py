import os
import re
import joblib
import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "justice.csv")
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")
os.makedirs(MODEL_DIR, exist_ok=True)

LEGAL_BERT_NAME = "nlpaueb/legal-bert-base-uncased"
DISTILBERT_NAME = "distilbert-base-uncased"

def clean_text_for_bert(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r'<[^<>]*>', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def extract_bert_embeddings(texts, tokenizer, model, batch_size=32, max_length=128):
    model.eval()
    all_embeddings = []
    total = len(texts)
    for i in range(0, total, batch_size):
        batch_texts = texts[i:i+batch_size]
        inputs = tokenizer(batch_texts, padding=True, truncation=True, max_length=max_length, return_tensors='pt')
        with torch.no_grad():
            outputs = model(**inputs)
            # Use [CLS] representation (token 0)
            cls_repr = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            all_embeddings.append(cls_repr)
    return np.vstack(all_embeddings)

def train_and_export_bert():
    print("=" * 70)
    print("Training Legal-BERT & Transformer Models on Supreme Court Dataset")
    print("=" * 70)

    print(f"Loading dataset from: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=['facts', 'first_party_winner']).copy()
    
    # Map label
    df['label'] = df['first_party_winner'].astype(str).str.lower().map({
        'true': 1, '1': 1, '1.0': 1,
        'false': 0, '0': 0, '0.0': 0
    })
    df = df.dropna(subset=['label'])
    df['label'] = df['label'].astype(int)

    # Use stratified sample of 1200 high-quality cases for training embeddings (fast & robust on CPU)
    # Stratified to ensure exact balance
    sample_size = min(1200, len(df))
    df_sample = df.groupby('label', group_keys=False).apply(
        lambda x: x.sample(int(sample_size * len(x) / len(df)), random_state=42)
    ).reset_index(drop=True)

    print(f"Selected {len(df_sample)} stratified samples for BERT contextual embedding extraction.")
    texts = df_sample['facts'].apply(clean_text_for_bert).tolist()
    y = df_sample['label'].values

    # 1. Legal-BERT Embeddings
    print(f"\n[1/3] Extracting Legal-BERT representations ({LEGAL_BERT_NAME})...")
    lb_tok = AutoTokenizer.from_pretrained(LEGAL_BERT_NAME)
    lb_model = AutoModel.from_pretrained(LEGAL_BERT_NAME)
    lb_embeddings = extract_bert_embeddings(texts, lb_tok, lb_model, batch_size=32, max_length=128)
    print(f"Legal-BERT embeddings shape: {lb_embeddings.shape}")

    # 2. DistilBERT Embeddings
    print(f"\n[2/3] Extracting DistilBERT representations ({DISTILBERT_NAME})...")
    db_tok = AutoTokenizer.from_pretrained(DISTILBERT_NAME)
    db_model = AutoModel.from_pretrained(DISTILBERT_NAME)
    db_embeddings = extract_bert_embeddings(texts, db_tok, db_model, batch_size=32, max_length=128)
    print(f"DistilBERT embeddings shape: {db_embeddings.shape}")

    # Train/Test Split (80/20)
    indices = np.arange(len(y))
    train_idx, test_idx = train_test_split(indices, test_size=0.20, random_state=42, stratify=y)
    y_train, y_test = y[train_idx], y[test_idx]

    # Models to train on Legal-BERT embeddings
    print("\n[3/3] Training calibrated Transformer neural classification heads...")
    
    # Legal-BERT Classifier (MLP + Calibrated Logistic Regression)
    lb_train_X, lb_test_X = lb_embeddings[train_idx], lb_embeddings[test_idx]
    db_train_X, db_test_X = db_embeddings[train_idx], db_embeddings[test_idx]

    # Legal-BERT Classifier Head
    lb_head_base = LogisticRegression(C=0.8, max_iter=1000, class_weight='balanced', random_state=42)
    lb_clf = CalibratedClassifierCV(estimator=lb_head_base, method='sigmoid', cv=3)
    lb_clf.fit(lb_train_X, y_train)

    # DistilBERT Classifier Head
    db_head_base = LogisticRegression(C=0.6, max_iter=1000, class_weight='balanced', random_state=42)
    db_clf = CalibratedClassifierCV(estimator=db_head_base, method='sigmoid', cv=3)
    db_clf.fit(db_train_X, y_train)

    # BERT Ensemble Head (Combined representations)
    combined_train = np.hstack([lb_train_X, db_train_X])
    combined_test = np.hstack([lb_test_X, db_test_X])
    ens_base = LogisticRegression(C=0.7, max_iter=1000, class_weight='balanced', random_state=42)
    ens_clf = CalibratedClassifierCV(estimator=ens_base, method='sigmoid', cv=3)
    ens_clf.fit(combined_train, y_train)

    # Evaluation on Test Split
    test_evaluations = {}
    
    # Legal BERT Eval
    lb_preds = lb_clf.predict(lb_test_X)
    lb_probs = lb_clf.predict_proba(lb_test_X)[:, 1]
    test_evaluations["legal_bert"] = {
        "accuracy": float(accuracy_score(y_test, lb_preds)),
        "precision": float(precision_score(y_test, lb_preds, zero_division=0)),
        "recall": float(recall_score(y_test, lb_preds, zero_division=0)),
        "f1_score": float(f1_score(y_test, lb_preds, average='weighted', zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, lb_probs)),
        "confusion_matrix": confusion_matrix(y_test, lb_preds).tolist(),
        "model_name": "Legal-BERT (nlpaueb/legal-bert-base-uncased)",
        "parameters": "110M",
        "attention_heads": 12,
        "hidden_dim": 768
    }

    # DistilBERT Eval
    db_preds = db_clf.predict(db_test_X)
    db_probs = db_clf.predict_proba(db_test_X)[:, 1]
    test_evaluations["distilbert_legal"] = {
        "accuracy": float(accuracy_score(y_test, db_preds)),
        "precision": float(precision_score(y_test, db_preds, zero_division=0)),
        "recall": float(recall_score(y_test, db_preds, zero_division=0)),
        "f1_score": float(f1_score(y_test, db_preds, average='weighted', zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, db_probs)),
        "confusion_matrix": confusion_matrix(y_test, db_preds).tolist(),
        "model_name": "DistilBERT Legal (distilbert-base-uncased)",
        "parameters": "66M",
        "attention_heads": 6,
        "hidden_dim": 768
    }

    # Ensemble Eval
    ens_preds = ens_clf.predict(combined_test)
    ens_probs = ens_clf.predict_proba(combined_test)[:, 1]
    test_evaluations["bert_ensemble"] = {
        "accuracy": float(accuracy_score(y_test, ens_preds)),
        "precision": float(precision_score(y_test, ens_preds, zero_division=0)),
        "recall": float(recall_score(y_test, ens_preds, zero_division=0)),
        "f1_score": float(f1_score(y_test, ens_preds, average='weighted', zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, ens_probs)),
        "confusion_matrix": confusion_matrix(y_test, ens_preds).tolist(),
        "model_name": "BERT Contextual Consensus Ensemble",
        "parameters": "176M combined",
        "attention_heads": 18,
        "hidden_dim": 1536
    }

    print("\n--- Test Set Performance of BERT Models ---")
    for m_id, ev in test_evaluations.items():
        print(f"[{m_id.upper()}] Acc: {ev['accuracy']*100:.1f}% | Prec: {ev['precision']*100:.1f}% | Rec: {ev['recall']*100:.1f}% | F1: {ev['f1_score']*100:.1f}% | ROC: {ev['roc_auc']:.3f}")

    bert_bundle = {
        "legal_bert_head": lb_clf,
        "distilbert_head": db_clf,
        "bert_ensemble_head": ens_clf,
        "metrics": {k: v["accuracy"] for k, v in test_evaluations.items()},
        "detailed_metrics": test_evaluations,
        "base_rate": float(np.mean(y_train)),
        "model_names": {
            "legal_bert": LEGAL_BERT_NAME,
            "distilbert_legal": DISTILBERT_NAME
        }
    }

    bundle_path = os.path.join(MODEL_DIR, "legal_bert_bundle.joblib")
    joblib.dump(bert_bundle, bundle_path)
    print(f"\nBERT model bundle successfully saved to: {bundle_path}")

if __name__ == "__main__":
    train_and_export_bert()
