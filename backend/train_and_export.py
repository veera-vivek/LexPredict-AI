import os
import re
import joblib
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt', quiet=True)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "saved_models")
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "justice.csv")
os.makedirs(MODEL_DIR, exist_ok=True)

lemmatizer = WordNetLemmatizer()
base_stop_words = set(stopwords.words("english"))
legal_keep_words = {
    'against', 'under', 'between', 'before', 'after', 'above', 'below',
    'right', 'rights', 'no', 'not', 'without', 'order', 'orders'
}
filtered_stop_words = base_stop_words - legal_keep_words

# Domain topic labels corresponding to the 10 LDA components
LDA_TOPIC_LABELS = {
    0: "Criminal Procedure & Rights of the Accused",
    1: "Federal Regulatory Statutes & Administrative Law",
    2: "First Amendment (Free Speech, Religion & Press)",
    3: "Civil Rights, Equal Protection & Discrimination",
    4: "Labor Law, Union Rights & Employment Relations",
    5: "Appellate Jurisdiction & Federal Court Authority",
    6: "Corporate Law, Taxation & Securities Regulation",
    7: "Fourteenth Amendment Due Process & Personal Liberty",
    8: "Fourth Amendment Privacy, Search & Seizure",
    9: "Federalism, State Powers & Intergovernmental Relations"
}

def preprocess_legal_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r'<[^<>]*>', ' ', text)
    
    # Standardize citations and statutory sections
    text = re.sub(r'\b(?:section|sec\.?|s\.)\s*(\d+[a-zA-Z]?)\b', r'section_\1', text, flags=re.IGNORECASE)
    text = re.sub(r'\barticle\s*(\d+[a-zA-Z]?)\b', r'article_\1', text, flags=re.IGNORECASE)
    text = re.sub(r'\b(\d+)(?:st|nd|rd|th)\s+amendment\b', r'amendment_\1', text, flags=re.IGNORECASE)
    
    # Preserve key legal bigrams
    text = re.sub(r'\bbreach\s+of\s+trust\b', 'breach_of_trust', text, flags=re.IGNORECASE)
    text = re.sub(r'\bcriminal\s+conspiracy\b', 'criminal_conspiracy', text, flags=re.IGNORECASE)
    text = re.sub(r'\bchit\s+funds?\b', 'chit_fund', text, flags=re.IGNORECASE)
    text = re.sub(r'\bdue\s+process\b', 'due_process', text, flags=re.IGNORECASE)
    text = re.sub(r'\bequal\s+protection\b', 'equal_protection', text, flags=re.IGNORECASE)
    text = re.sub(r'\bsearch\s+and\s+seizure\b', 'search_and_seizure', text, flags=re.IGNORECASE)

    text = re.sub(r'[^\w\s]', ' ', text.lower().strip())
    tokens = text.split()
    cleaned = [lemmatizer.lemmatize(w) for w in tokens if w not in filtered_stop_words and len(w) > 2]
    return " ".join(cleaned)

def train_and_export():
    print(f"Loading data from {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)
    cols_needed = ['facts', 'first_party_winner']
    df = df.dropna(subset=cols_needed).copy()

    df['first_party_winner'] = df['first_party_winner'].astype(str).str.lower().map({
        'true': 1, '1': 1, '1.0': 1,
        'false': 0, '0': 0, '0.0': 0
    })
    df = df.dropna(subset=['first_party_winner'])
    df['first_party_winner'] = df['first_party_winner'].astype(int)

    print(f"Total valid samples: {len(df)}")
    class_counts = df['first_party_winner'].value_counts()
    print(f"Class Distribution: Class 1 (Petitioner Wins): {class_counts.get(1, 0)}, Class 0 (Respondent Wins): {class_counts.get(0, 0)}")

    print("Preprocessing legal text with statutory and citation preservation...")
    df['facts_clean'] = df['facts'].apply(preprocess_legal_text)

    decision_types = sorted(df['decision_type'].dropna().unique().tolist()) if 'decision_type' in df.columns else [
        "majority opinion", "per curiam", "plurality opinion", "equally divided", "dismissal"
    ]
    dispositions = [
        "Pending / Under Review (Predict from Facts Alone)",
        "reversed",
        "affirmed",
        "vacated and remanded",
        "reversed and remanded",
        "reversed in part"
    ]

    # Stratified Train/Test Split (80% train, 20% test) to prevent data leakage
    y = df['first_party_winner'].values
    train_idx, test_idx = train_test_split(
        np.arange(len(df)),
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    train_df = df.iloc[train_idx]
    test_df = df.iloc[test_idx]

    # TF-IDF Vectorization fit ONLY on train split
    print("Fitting TF-IDF Vectorizer on training split (5,000 features)...")
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    X_train_tfidf = tfidf.fit_transform(train_df['facts_clean'])
    X_test_tfidf = tfidf.transform(test_df['facts_clean'])

    y_train = y[train_idx]
    y_test = y[test_idx]

    # Unsupervised LDA Topic Modeling on training corpus
    print("Fitting Latent Dirichlet Allocation (10 components) on training corpus...")
    lda = LatentDirichletAllocation(n_components=10, random_state=42, max_iter=20, learning_decay=0.7)
    lda.fit(X_train_tfidf)

    feature_names = tfidf.get_feature_names_out()
    topic_keywords = {}
    for topic_idx, topic in enumerate(lda.components_):
        top_indices = topic.argsort()[:-10:-1]
        topic_keywords[topic_idx] = [str(feature_names[i]) for i in top_indices]

    print("\n--- 5-Fold Stratified Cross-Validation Benchmark ---")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    model_factories = {
        'logistic_regression': lambda: LogisticRegression(C=1.2, max_iter=1000, class_weight='balanced'),
        'random_forest': lambda: RandomForestClassifier(n_estimators=150, max_depth=16, min_samples_split=4, class_weight='balanced', random_state=42, n_jobs=-1),
        'xgboost': lambda: XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.08, scale_pos_weight=0.55, random_state=42, eval_metric='logloss'),
        'knn': lambda: KNeighborsClassifier(n_neighbors=9, weights='distance', metric='cosine'),
    }

    cv_results = {}
    for m_name, factory in model_factories.items():
        fold_accs, fold_precs, fold_recs, fold_f1s, fold_rocs = [], [], [], [], []
        for f_train, f_val in skf.split(X_train_tfidf, y_train):
            m = factory()
            m.fit(X_train_tfidf[f_train], y_train[f_train])
            val_preds = m.predict(X_train_tfidf[f_val])
            if hasattr(m, "predict_proba"):
                val_probs = m.predict_proba(X_train_tfidf[f_val])[:, 1]
            else:
                val_probs = val_preds

            fold_accs.append(accuracy_score(y_train[f_val], val_preds))
            fold_precs.append(precision_score(y_train[f_val], val_preds, zero_division=0))
            fold_recs.append(recall_score(y_train[f_val], val_preds, zero_division=0))
            fold_f1s.append(f1_score(y_train[f_val], val_preds, average='weighted', zero_division=0))
            try:
                fold_rocs.append(roc_auc_score(y_train[f_val], val_probs))
            except Exception:
                fold_rocs.append(0.5)

        cv_results[m_name] = {
            "cv_accuracy_mean": float(np.mean(fold_accs)),
            "cv_accuracy_std": float(np.std(fold_accs)),
            "cv_precision_mean": float(np.mean(fold_precs)),
            "cv_recall_mean": float(np.mean(fold_recs)),
            "cv_f1_weighted": float(np.mean(fold_f1s)),
            "cv_roc_auc": float(np.mean(fold_rocs))
        }
        print(f"[{m_name.upper()}] CV Acc: {np.mean(fold_accs):.4f} +/- {np.std(fold_accs):.4f} | F1: {np.mean(fold_f1s):.4f} | ROC-AUC: {np.mean(fold_rocs):.4f}")

    print("\nTraining final calibrated models on training split...")
    lr_base = LogisticRegression(C=1.2, max_iter=1000, class_weight='balanced')
    rf_base = RandomForestClassifier(n_estimators=150, max_depth=16, min_samples_split=4, class_weight='balanced', random_state=42, n_jobs=-1)
    xgb_base = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.08, scale_pos_weight=0.55, random_state=42, eval_metric='logloss')
    knn_base = KNeighborsClassifier(n_neighbors=9, weights='distance', metric='cosine')

    voting_base = VotingClassifier(
        estimators=[
            ('lr', LogisticRegression(C=1.2, max_iter=1000, class_weight='balanced')),
            ('rf', RandomForestClassifier(n_estimators=150, max_depth=16, min_samples_split=4, class_weight='balanced', random_state=42, n_jobs=-1)),
            ('xgb', XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.08, scale_pos_weight=0.55, random_state=42, eval_metric='logloss'))
        ],
        voting='soft'
    )

    print("Fitting calibrated models with 3-fold probability calibration (Sigmoid)...")
    lr_cal = CalibratedClassifierCV(estimator=lr_base, method='sigmoid', cv=3)
    lr_cal.fit(X_train_tfidf, y_train)

    rf_cal = CalibratedClassifierCV(estimator=rf_base, method='sigmoid', cv=3)
    rf_cal.fit(X_train_tfidf, y_train)

    xgb_cal = CalibratedClassifierCV(estimator=xgb_base, method='sigmoid', cv=3)
    xgb_cal.fit(X_train_tfidf, y_train)

    knn_cal = CalibratedClassifierCV(estimator=knn_base, method='sigmoid', cv=3)
    knn_cal.fit(X_train_tfidf, y_train)

    voting_cal = CalibratedClassifierCV(estimator=voting_base, method='sigmoid', cv=3)
    voting_cal.fit(X_train_tfidf, y_train)

    final_models = {
        'voting_ensemble': voting_cal,
        'random_forest': rf_cal,
        'xgboost': xgb_cal,
        'logistic_regression': lr_cal,
        'knn': knn_cal
    }

    print("\n--- Held-Out Test Set Evaluation (20% Stratified) ---")
    test_metrics = {}
    for name, model in final_models.items():
        preds = model.predict(X_test_tfidf)
        probs = model.predict_proba(X_test_tfidf)[:, 1]
        cm = confusion_matrix(y_test, preds).tolist()
        acc = float(accuracy_score(y_test, preds))
        prec = float(precision_score(y_test, preds, zero_division=0))
        rec = float(recall_score(y_test, preds, zero_division=0))
        f1_w = float(f1_score(y_test, preds, average='weighted', zero_division=0))
        f1_m = float(f1_score(y_test, preds, average='macro', zero_division=0))
        auc = float(roc_auc_score(y_test, probs))

        test_metrics[name] = {
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1_weighted': f1_w,
            'f1_macro': f1_m,
            'roc_auc': auc,
            'confusion_matrix': cm
        }
        print(f"TEST [{name.upper()}]: Accuracy={acc:.4f}, Precision={prec:.4f}, Recall={rec:.4f}, F1-w={f1_w:.4f}, ROC-AUC={auc:.4f}")

    legacy_metrics = {name: m['accuracy'] for name, m in test_metrics.items()}

    bundle = {
        'tfidf': tfidf,
        'decision_types': decision_types,
        'dispositions': dispositions,
        'lda': lda,
        'topic_keywords': topic_keywords,
        'topic_labels': LDA_TOPIC_LABELS,
        'models': final_models,
        'metrics': legacy_metrics,
        'detailed_metrics': test_metrics,
        'cv_metrics': cv_results
    }

    bundle_path = os.path.join(MODEL_DIR, "legal_models_bundle.joblib")
    joblib.dump(bundle, bundle_path)
    print(f"\nBundle successfully exported to {bundle_path}!")

if __name__ == "__main__":
    train_and_export()
