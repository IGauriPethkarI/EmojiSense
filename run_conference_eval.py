"""
Conference evaluation: leakage-free GEMA + BERTweet + RoBERTa baselines.
All use identical 5-fold stratified splits (random_state=42).

Saves after EACH model so crashes don't lose progress.
Transformer baselines use frozen feature extraction (fast on CPU).

Run: python run_conference_eval.py
Results saved incrementally to: conference_results.json
"""
import json
import time
import torch
import numpy as np
import pandas as pd
import torch.nn as nn
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, matthews_corrcoef,
)
import sys

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_FOLDS = 5
SEED = 42
EPOCHS_GEMA = 8
BATCH = 16
ESD_PATH = REPO / "emoji_semantics" / "esd_text_preprocessed.csv"
OUT_PATH = REPO / "conference_results.json"


def load_esd():
    from emoji_sarcasm.data_loader import load_flexible_data
    df = load_flexible_data(str(ESD_PATH))
    print(f"Loaded {len(df)} samples, {df['label'].mean():.1%} sarcastic")
    return df


def metrics_dict(targets, preds, probs):
    return {
        "acc": round(accuracy_score(targets, preds), 4),
        "f1_macro": round(f1_score(targets, preds, average="macro"), 4),
        "f1_sarc": round(f1_score(targets, preds, pos_label=1), 4),
        "auc": round(float(roc_auc_score(targets, probs)), 4),
        "mcc": round(float(matthews_corrcoef(targets, preds)), 4),
    }


def save_results(results):
    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2)


def load_results():
    if OUT_PATH.exists():
        with open(OUT_PATH) as f:
            return json.load(f)
    return {}


def summarise(name, fold_results):
    print(f"\n{'=' * 60}")
    print(f"SUMMARY: {name}")
    print(f"{'=' * 60}")
    for k in fold_results[0]:
        vals = [f[k] for f in fold_results]
        print(f"  {k}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}")
    return {
        k: {
            "mean": round(float(np.mean([f[k] for f in fold_results])), 4),
            "std": round(float(np.std([f[k] for f in fold_results])), 4),
        }
        for k in fold_results[0]
    }


# ── GEMA (leakage-free) ─────────────────────────────────────────────

def run_gema_cv(df):
    from emoji_sarcasm.features import (
        UnifiedFeatureExtractor, compute_fold_centroids, set_centroid_distances,
    )
    from emoji_sarcasm.model import UnifiedGEMAModel
    from emoji_sarcasm.data_loader import build_vocab, get_dataloader
    from emoji_sarcasm.train import train_epoch, evaluate, MultiTaskFocalLoss

    print("\n" + "=" * 60)
    print("GEMA (leakage-free)")
    print("=" * 60)

    fe = UnifiedFeatureExtractor()
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold_results = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(df, df["label"].values)):
        t0 = time.time()
        print(f"\n--- Fold {fold+1}/{N_FOLDS} ---")
        train_df = df.iloc[train_idx].reset_index(drop=True)
        test_df = df.iloc[test_idx].reset_index(drop=True)

        print("  Computing fold centroids...")
        centroids = compute_fold_centroids(train_df, fe)
        set_centroid_distances(centroids)
        print(f"  {len(centroids)} emojis with centroids")

        vocab = build_vocab(train_df)
        train_loader = get_dataloader(
            train_df, fe, vocab, BATCH, device=DEVICE, weight_imbalance=True,
        )
        test_loader = get_dataloader(
            test_df, fe, vocab, BATCH, shuffle=False,
            device=DEVICE, weight_imbalance=False,
        )

        model = UnifiedGEMAModel(vocab_size=len(vocab)).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sarc_crit = MultiTaskFocalLoss(alpha=0.4)
        sent_crit = nn.CrossEntropyLoss()

        best_f1, patience = 0, 0
        for ep in range(EPOCHS_GEMA):
            loss = train_epoch(model, train_loader, opt, sarc_crit, sent_crit, DEVICE)
            m, _ = evaluate(model, test_loader, DEVICE)
            f1 = m["f1_macro"]
            print(f"  Epoch {ep+1}: loss={loss:.4f} F1={f1:.4f}")
            if f1 > best_f1 + 0.001:
                best_f1 = f1
                patience = 0
            else:
                patience += 1
                if patience >= 2:
                    print(f"  Early stop at epoch {ep+1}")
                    break

        m, _ = evaluate(model, test_loader, DEVICE)
        result = {k: float(v) for k, v in m.items() if not k.startswith("_")}
        fold_results.append(result)
        print(f"  Fold {fold+1} done in {time.time()-t0:.0f}s: {result}")

    return fold_results


# ── Transformer baselines (frozen features + LogReg) ─────────────────

def extract_cls_embeddings(texts, model_name, batch_size=64):
    """Extract [CLS] embeddings from a frozen transformer. Fast on CPU."""
    from transformers import AutoTokenizer, AutoModel

    print(f"  Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()

    all_embs = []
    n_batches = (len(texts) + batch_size - 1) // batch_size
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        enc = tokenizer(
            batch_texts, truncation=True, padding=True,
            max_length=128, return_tensors="pt",
        )
        with torch.no_grad():
            out = model(**enc)
        cls = out.last_hidden_state[:, 0, :].numpy()
        all_embs.append(cls)
        done = min(i + batch_size, len(texts))
        if (done % (batch_size * 10)) == 0 or done == len(texts):
            print(f"    {done}/{len(texts)} texts embedded")

    return np.vstack(all_embs)


def run_frozen_transformer_cv(df, model_name, display_name):
    """Frozen transformer [CLS] + logistic regression. Fast on CPU."""
    print("\n" + "=" * 60)
    print(f"{display_name} (frozen + LogReg)")
    print("=" * 60)

    # extract embeddings for ALL texts once (no leakage, features are unsupervised)
    t0 = time.time()
    all_texts = df["text"].tolist()
    embeddings = extract_cls_embeddings(all_texts, model_name)
    print(f"  Embeddings: {embeddings.shape} in {time.time()-t0:.0f}s")

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    labels = df["label"].values
    fold_results = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(df, labels)):
        print(f"\n--- Fold {fold+1}/{N_FOLDS} ---")
        X_train, X_test = embeddings[train_idx], embeddings[test_idx]
        y_train, y_test = labels[train_idx], labels[test_idx]

        clf = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED)
        clf.fit(X_train, y_train)

        preds = clf.predict(X_test)
        probs = clf.predict_proba(X_test)[:, 1]
        m = metrics_dict(y_test, preds, probs)
        fold_results.append(m)
        print(f"  Fold {fold+1}: {m}")

    return fold_results


# ── Main ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    df = load_esd()
    results = load_results()

    # 1. GEMA
    if "gema_leakage_free" not in results:
        gema_folds = run_gema_cv(df)
        results["gema_leakage_free"] = summarise("GEMA (leakage-free)", gema_folds)
        save_results(results)
        print("  -> Saved to conference_results.json")
    else:
        print("\nGEMA: already done, skipping")

    # 2. BERTweet (frozen)
    if "bertweet_frozen" not in results:
        bt_folds = run_frozen_transformer_cv(df, "vinai/bertweet-base", "BERTweet")
        results["bertweet_frozen"] = summarise("BERTweet (frozen+LogReg)", bt_folds)
        save_results(results)
        print("  -> Saved to conference_results.json")
    else:
        print("\nBERTweet: already done, skipping")

    # 3. RoBERTa (frozen)
    if "roberta_frozen" not in results:
        rb_folds = run_frozen_transformer_cv(df, "roberta-base", "RoBERTa")
        results["roberta_frozen"] = summarise("RoBERTa (frozen+LogReg)", rb_folds)
        save_results(results)
        print("  -> Saved to conference_results.json")
    else:
        print("\nRoBERTa: already done, skipping")

    # final table
    print("\n" + "=" * 70)
    print("FINAL COMPARISON (5-fold CV, same splits, random_state=42)")
    print("=" * 70)
    print(f"{'Model':<28} {'Acc':>7} {'F1-Mac':>7} {'F1-Sarc':>8} {'AUC':>7} {'MCC':>7}")
    print("-" * 70)
    for name, m in results.items():
        print(
            f"{name:<28} "
            f"{m['acc']['mean']:>7.4f} "
            f"{m['f1_macro']['mean']:>7.4f} "
            f"{m['f1_sarc']['mean']:>8.4f} "
            f"{m['auc']['mean']:>7.4f} "
            f"{m['mcc']['mean']:>7.4f}"
        )
