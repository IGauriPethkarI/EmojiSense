"""
dataset_to_pipeline.py
======================
Bridges the `dataset/` folder to the `emoji_sarcasm` pipeline.

Two modes
---------
train  -- fine-tunes the UnifiedGEMAModel on a labelled CSV
          (e.g. dataset/sarcasm_dataset_1.csv which has text + label columns)

infer  -- runs batch inference on one or more CSVs that only have a `text`
          column (e.g. the 10 general_bsky_posts_part*.csv files) and writes
          predictions to a results CSV.

Usage examples
--------------
# Training on the labelled sarcasm dataset
python dataset_to_pipeline.py train \
    --data  dataset/sarcasm_dataset_1.csv \
    --epochs 5 --batch_size 16 --limit 500 \
    --save_model best_model.pt

# Training on ALL labelled CSVs in a folder (glob-style)
python dataset_to_pipeline.py train \
    --data  "dataset/sarcasm_dataset_*.csv" \
    --epochs 5

# Batch inference on all unlabelled bsky posts
python dataset_to_pipeline.py infer \
    --data  "dataset/general_bsky_posts_part*.csv" \
    --model best_model.pt \
    --output predictions.csv

# Inference without a trained model (random weights – architecture check)
python dataset_to_pipeline.py infer \
    --data  dataset/general_bsky_posts_part1.csv
"""

import argparse
import glob
import os
import sys

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score, roc_auc_score, accuracy_score

# ── make sure the repo root is on sys.path so emoji_sarcasm is importable ──
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from emoji_sarcasm.features import UnifiedFeatureExtractor
from emoji_sarcasm.model import UnifiedGEMAModel
from emoji_sarcasm.data_loader import (
    build_vocab,
    get_dataloader,
    load_flexible_data,
)
from emoji_sarcasm.train import MultiTaskFocalLoss, train_epoch, evaluate

def _read_csv_robust(path: str) -> pd.DataFrame | None:
    """Try several encodings; return a DataFrame or None."""
    for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            continue
    return None


def load_unlabelled(path: str) -> pd.DataFrame:
    """
    Reads a CSV that only has a `text` column (no labels).
    Assigns a dummy label=0 so it can be passed through the same Dataset class
    (the label is ignored during inference).
    """
    df = _read_csv_robust(path)
    if df is None:
        raise ValueError(f"Could not read {path}")

    # Detect the text column flexibly (same logic as data_loader.load_flexible_data)
    t_col = next(
        (c for c in ["text", "Comments", "tweet", "sentence"] if c in df.columns),
        df.columns[0],
    )
    df = df.rename(columns={t_col: "text"})
    df = df.dropna(subset=["text"])
    df["label"] = 0  # dummy – ignored during inference
    return df[["text", "label"]].reset_index(drop=True)


def expand_globs(patterns: list[str]) -> list[str]:
    """Expand any glob patterns in the list; return sorted unique file paths."""
    paths = []
    for p in patterns:
        expanded = sorted(glob.glob(p))
        if not expanded:
            # Maybe it is a literal path
            if os.path.exists(p):
                expanded = [p]
            else:
                print(f"  Warning: no files matched '{p}'")
        paths.extend(expanded)
    return list(dict.fromkeys(paths))  # deduplicate while preserving order

def run_train(args):
    device = torch.device("cpu" if args.force_cpu or not torch.cuda.is_available() else "cuda")
    print(f"Device: {device}")

    # ── Load & merge all labelled CSVs ──
    paths = expand_globs(args.data)
    if not paths:
        sys.exit("No input files found. Check --data pattern.")

    frames = []
    for p in paths:
        print(f"  Loading labelled data from {p} …")
        df = load_flexible_data(p)
        if df is None:
            print(f"  Skipping {p} – could not detect text/label columns.")
            continue
        frames.append(df)

    if not frames:
        sys.exit("No valid labelled data loaded.")

    df = pd.concat(frames, ignore_index=True)
    print(f"Total samples: {len(df)}  |  Label distribution:\n{df['label'].value_counts().to_string()}")

    if args.limit:
        df = df.sample(min(args.limit, len(df)), random_state=42)
        print(f"Limiting to {len(df)} samples.")

    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["label"]
    )

    fe = UnifiedFeatureExtractor()
    vocab = build_vocab(train_df)

    train_loader = get_dataloader(
        train_df, fe, vocab, batch_size=args.batch_size, device=device
    )
    test_loader = get_dataloader(
        test_df, fe, vocab, batch_size=args.batch_size, device=device,
        weight_imbalance=False,
    )

    model = UnifiedGEMAModel(vocab_size=len(vocab)).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sarc_criterion = MultiTaskFocalLoss(alpha=0.4)
    sent_criterion = nn.CrossEntropyLoss()

    best_f1 = 0.0
    for epoch in range(args.epochs):
        loss = train_epoch(
            model, train_loader, optimizer, sarc_criterion, sent_criterion, device
        )
        metrics, _ = evaluate(model, test_loader, device)
        print(
            f"Epoch {epoch+1}/{args.epochs} | Loss: {loss:.4f} | "
            f"F1: {metrics['f1_macro']:.4f} | AUC: {metrics['auc']:.4f}"
        )
        if metrics["f1_macro"] > best_f1:
            best_f1 = metrics["f1_macro"]
            if args.save_model:
                torch.save(model.state_dict(), args.save_model)
                print(f"  ✓ Saved best model → {args.save_model}")

    print("\nFinal evaluation on test set:")
    _, report = evaluate(model, test_loader, device)
    print(report)

def run_infer(args):
    import re
    import torch.nn.functional as F

    device = torch.device("cpu" if args.force_cpu or not torch.cuda.is_available() else "cuda")
    print(f"Device: {device}")

    fe = UnifiedFeatureExtractor()
    model = UnifiedGEMAModel(vocab_size=10000).to(device)

    if args.model and os.path.exists(args.model):
        print(f"Loading weights from {args.model} …")
        model.load_state_dict(torch.load(args.model, map_location=device))
    else:
        print("Warning: no model weights loaded – using random initialisation.")

    model.eval()

    paths = expand_globs(args.data)
    if not paths:
        sys.exit("No input files found. Check --data pattern.")

    frames = []
    for p in paths:
        print(f"  Reading {p} …")
        try:
            # Try as labelled first (sarcasm_dataset_1 etc.), fall back to unlabelled
            df = load_flexible_data(p)
            if df is None:
                df = load_unlabelled(p)
        except Exception as e:
            print(f"  Skipping {p}: {e}")
            continue
        df["_source"] = os.path.basename(p)
        frames.append(df)

    if not frames:
        sys.exit("No valid data loaded.")

    all_df = pd.concat(frames, ignore_index=True)
    print(f"\nRunning inference on {len(all_df)} texts …\n")

    results = []
    dummy_vocab = {"<PAD>": 0, "<UNK>": 1}

    for i, row in all_df.iterrows():
        text = str(row["text"])
        clean, emoji_f, struct_f = fe.extract_features(text)

        tokens = re.findall(r"\w+", clean.lower())
        word_ids = torch.tensor(
            [[dummy_vocab.get(t, 1) for t in tokens][:50] + [0] * (50 - len(tokens[:50]))]
        ).to(device)

        bert_vec = fe.get_bert_embeddings(text, device=device)
        emoji_tensor = torch.tensor([emoji_f], dtype=torch.float32).to(device)
        struct_tensor = torch.tensor([struct_f], dtype=torch.float32).to(device)

        with torch.no_grad():
            sarc_logits, sent_logits = model(word_ids, bert_vec, emoji_tensor, struct_tensor)
            sarc_probs = torch.softmax(sarc_logits, dim=1)
            sent_probs = torch.softmax(sent_logits, dim=1)

            is_sarcastic = torch.argmax(sarc_probs, dim=1).item()
            sarc_prob = sarc_probs[0][1].item()
            sentiment_idx = torch.argmax(sent_probs, dim=1).item()

        sent_map = {0: "Negative", 1: "Neutral", 2: "Positive"}
        results.append({
            "text": text,
            "sarcasm_prob": round(sarc_prob, 4),
            "predicted_label": int(is_sarcastic),
            "predicted_sentiment": sent_map[sentiment_idx],
            "source_file": row.get("_source", ""),
        })

        if (i + 1) % 50 == 0 or (i + 1) == len(all_df):
            print(f"  Processed {i+1}/{len(all_df)} …")

    results_df = pd.DataFrame(results)

    if args.output:
        results_df.to_csv(args.output, index=False)
        print(f"\n✓ Predictions saved to {args.output}")
    else:
        print("\n--- Sample predictions (first 10) ---")
        print(results_df.head(10).to_string(index=False))

    return results_df

def parse_args():
    parser = argparse.ArgumentParser(
        description="Bridge dataset/ CSVs to the emoji_sarcasm pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="mode", required=True)

    tp = sub.add_parser("train", help="Fine-tune the model on labelled CSVs")
    tp.add_argument(
        "--data", nargs="+", required=True,
        help="Labelled CSV file(s) or glob pattern(s). Must have text + label columns.",
    )
    tp.add_argument("--epochs", type=int, default=5)
    tp.add_argument("--batch_size", type=int, default=16)
    tp.add_argument("--lr", type=float, default=1e-3)
    tp.add_argument("--limit", type=int, default=None,
                    help="Cap number of samples (useful for quick tests)")
    tp.add_argument("--save_model", type=str, default="best_model.pt",
                    help="Path to save the best model weights")
    tp.add_argument("--force_cpu", action="store_true")

    ip = sub.add_parser("infer", help="Batch-predict sarcasm on unlabelled CSVs")
    ip.add_argument(
        "--data", nargs="+", required=True,
        help="CSV file(s) or glob pattern(s). text column required; label column optional.",
    )
    ip.add_argument("--model", type=str, default=None,
                    help="Path to trained model weights (.pt file)")
    ip.add_argument("--output", type=str, default=None,
                    help="Path to save CSV with predictions (prints to stdout if omitted)")
    ip.add_argument("--force_cpu", action="store_true")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "train":
        run_train(args)
    elif args.mode == "infer":
        run_infer(args)
