"""
GEMA Sarcasm Detection Framework
=================================
Gated Emoji-aware Multimodal Attention for sarcasm/irony detection.

Addresses reviewer feedback:
- Explicit success thresholds for each metric
- Ablation study (text-only, emoji-only, text+emoji, full GEMA)
- Proper train/val/test split with stratification
- Class imbalance handling via focal loss + oversampling
- Reproducible with fixed seeds

Architecture (from paper Section 4.4):
  Text  → RoBERTa/GloVe → Bi-GRU → attention →  ┐
  Emoji → emoji2vec + sentiment features →         ├→ GEMA gate → FC → sigmoid
  Structural → position + count MLP →              ┘

Datasets:
  - ESD Twitter (16,587 tweets, primary)
  - BlueSky scraped + BERT-annotated (supplementary)

Usage:
  python sarcasm_experiment.py --dataset esd --epochs 20 --batch_size 32
  python sarcasm_experiment.py --dataset bluesky --epochs 20
  python sarcasm_experiment.py --ablation          # runs all 4 ablation configs
"""

import os
import re
import argparse
import random
import json
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd
import emoji as emoji_lib

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, accuracy_score, f1_score,
    precision_score, recall_score, roc_auc_score,
    matthews_corrcoef, confusion_matrix
)

# ============================================================
# 0. REPRODUCIBILITY
# ============================================================
SEED = 42

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed()

# ============================================================
# 1. SUCCESS THRESHOLDS (reviewer requirement)
# ============================================================
# These define what counts as a successful experiment.
# Based on literature: ESD achieved 99.1% (Twitter), Vitman et al. SOTA F1 ~0.85-0.92
THRESHOLDS = {
    "f1_macro":    0.75,   # Minimum acceptable F1 (macro) for sarcasm detection
    "f1_sarcasm":  0.70,   # F1 for the sarcasm class specifically
    "roc_auc":     0.80,   # Area under ROC curve
    "mcc":         0.50,   # Matthews Correlation Coefficient (handles imbalance)
    "precision":   0.70,   # Precision for sarcasm class
    "recall":      0.65,   # Recall for sarcasm class
}


# ============================================================
# 2. DATA LOADING & PREPROCESSING
# ============================================================

# --- Emoji extraction and normalisation (from paper Section 4.1) ---

# Fitzpatrick skin-tone modifiers to strip (U+1F3FB–U+1F3FF)
SKIN_TONES = set(chr(c) for c in range(0x1F3FB, 0x1F400))
# Variation selector VS-16
VS16 = '\uFE0F'

def normalise_emoji(e: str) -> str:
    """Remove skin-tone modifiers and VS-16 to get canonical emoji form."""
    return ''.join(c for c in e if c not in SKIN_TONES and c != VS16)


def extract_emojis(text: str) -> list:
    """Extract and normalise all emojis from text."""
    raw = [c for c in str(text) if c in emoji_lib.EMOJI_DATA]
    return [normalise_emoji(e) for e in raw if normalise_emoji(e)]


def get_emoji_positions(text: str) -> list:
    """
    Classify each emoji's position in the text.
    Categories (from paper Section 4.2):
      - 'message_final': last token in the entire message
      - 'sentence_final': last token in a sentence
      - 'sentence_initial': first token in a sentence
      - 'mid_sentence': between words within a sentence
      - 'standalone': emoji is the entire message or only content
    """
    positions = []
    text_stripped = str(text).strip()
    if not text_stripped:
        return positions

    # Simple sentence splitting on .!?
    sentences = re.split(r'(?<=[.!?])\s+', text_stripped)
    emoji_chars = set(emoji_lib.EMOJI_DATA.keys())

    for sent_idx, sentence in enumerate(sentences):
        tokens = list(sentence)
        emoji_indices = [i for i, c in enumerate(tokens) if c in emoji_chars]

        for ei in emoji_indices:
            # Check if standalone
            non_emoji = [c for c in tokens if c not in emoji_chars and not c.isspace()]
            if len(non_emoji) == 0:
                positions.append('standalone')
            elif ei == len(tokens) - 1 and sent_idx == len(sentences) - 1:
                positions.append('message_final')
            elif ei == len(tokens) - 1:
                positions.append('sentence_final')
            elif ei == 0:
                positions.append('sentence_initial')
            else:
                positions.append('mid_sentence')

    return positions


def clean_text(text: str) -> str:
    """
    Text normalisation pipeline (from paper Section 4.1):
    - Lowercase
    - Remove URLs and @mentions
    - Strip hashtag symbols (keep words)
    - Remove emojis (separate channel)
    - Standardise whitespace
    """
    text = str(text).lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)        # URLs
    text = re.sub(r'@\w+', '', text)                          # @mentions
    text = re.sub(r'#(\w+)', r'\1', text)                     # hashtags → words
    text = emoji_lib.replace_emoji(text, replace=' ')          # emojis → space
    text = re.sub(r'\s+', ' ', text).strip()                  # whitespace
    return text


def tokenize(text: str) -> list:
    """Simple word tokenization for the GRU branch."""
    return re.findall(r'\b\w+\b', clean_text(text))


# --- Sentiment features (from paper Section 4.2.1) ---
# We use VADER as baseline + optionally RoBERTa scores if available

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _vader = SentimentIntensityAnalyzer()
    def vader_sentiment(text: str) -> dict:
        return _vader.polarity_scores(str(text))
except ImportError:
    def vader_sentiment(text: str) -> dict:
        return {'neg': 0.0, 'neu': 1.0, 'pos': 0.0, 'compound': 0.0}


# --- Emoji sentiment lookup ---
# Based on Novak et al. 2015 emoji sentiment lexicon
# For emojis not in lookup, default to neutral
EMOJI_SENTIMENT = {
    '😂': 0.8, '😭': -0.5, '❤️': 0.9, '🔥': 0.6, '😊': 0.85,
    '😍': 0.9, '🙄': -0.4, '😒': -0.5, '💀': -0.3, '🤣': 0.8,
    '😏': -0.2, '👀': 0.0, '🤡': -0.4, '😤': -0.6, '🙃': -0.3,
    '😩': -0.5, '🥺': -0.2, '💔': -0.7, '😈': -0.1, '🤷': 0.0,
    '👍': 0.7, '👎': -0.7, '😑': -0.3, '🤦': -0.3, '😅': 0.3,
    '🥰': 0.9, '💕': 0.85, '😳': -0.1, '🙏': 0.4, '✨': 0.6,
}

def emoji_sentiment_score(emojis: list) -> float:
    """Average sentiment of emojis in a text. Returns 0 if no emojis."""
    if not emojis:
        return 0.0
    scores = [EMOJI_SENTIMENT.get(e, 0.0) for e in emojis]
    return np.mean(scores)


def compute_mismatch_score(text_sentiment: float, emoji_sentiment: float) -> float:
    """
    Polarity mismatch: key signal for sarcasm (paper Section 4.4).
    High mismatch = text says one thing, emoji says another.
    """
    return abs(text_sentiment - emoji_sentiment)


# --- Dataset class ---

class SarcasmFeatureDataset(Dataset):
    """
    Full-featured dataset for the GEMA pipeline.

    Each sample produces:
      - text_ids:    token indices for text Bi-GRU   (max_len,)
      - emoji_feats: emoji sentiment + count + positions  (emoji_feat_dim,)
      - struct_feats: structural features (position distribution + mismatch) (struct_feat_dim,)
      - label:       0 or 1
    """

    def __init__(self, texts, labels, vocab, max_len=64):
        self.max_len = max_len
        self.vocab = vocab
        self.labels = torch.tensor(labels, dtype=torch.float32)

        self.text_seqs = []
        self.emoji_feats = []
        self.struct_feats = []

        for text in texts:
            # --- Text token IDs ---
            tokens = tokenize(str(text))
            seq = [vocab.get(t, vocab['<UNK>']) for t in tokens][:max_len]
            seq += [vocab['<PAD>']] * (max_len - len(seq))
            self.text_seqs.append(seq)

            # --- Emoji features ---
            emojis = extract_emojis(str(text))
            e_sent = emoji_sentiment_score(emojis)
            e_count = min(len(emojis), 10) / 10.0  # normalised count
            n_unique = min(len(set(emojis)), 10) / 10.0
            self.emoji_feats.append([e_sent, e_count, n_unique])

            # --- Structural features ---
            positions = get_emoji_positions(str(text))
            pos_dist = [0.0] * 5  # [msg_final, sent_final, sent_init, mid, standalone]
            pos_map = {
                'message_final': 0, 'sentence_final': 1,
                'sentence_initial': 2, 'mid_sentence': 3, 'standalone': 4
            }
            for p in positions:
                pos_dist[pos_map.get(p, 4)] += 1
            total_pos = sum(pos_dist) or 1.0
            pos_dist = [x / total_pos for x in pos_dist]

            # Text sentiment
            vader = vader_sentiment(str(text))
            text_compound = vader['compound']

            # Mismatch score
            mismatch = compute_mismatch_score(text_compound, e_sent)

            # Text length (normalised proxy for reading load, paper Section 4.2.2)
            text_len = min(len(str(text).split()), 100) / 100.0

            self.struct_feats.append(pos_dist + [text_compound, mismatch, text_len])

        self.text_seqs = torch.tensor(self.text_seqs, dtype=torch.long)
        self.emoji_feats = torch.tensor(self.emoji_feats, dtype=torch.float32)
        self.struct_feats = torch.tensor(self.struct_feats, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            self.text_seqs[idx],
            self.emoji_feats[idx],
            self.struct_feats[idx],
            self.labels[idx]
        )


# ============================================================
# 3. MODEL ARCHITECTURE
# ============================================================

class Attention(nn.Module):
    """Additive attention over Bi-GRU outputs."""
    def __init__(self, hidden_dim):
        super().__init__()
        self.W = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, h):
        # h: (batch, seq_len, hidden_dim)
        scores = self.v(torch.tanh(self.W(h)))  # (batch, seq_len, 1)
        weights = F.softmax(scores, dim=1)
        context = torch.sum(weights * h, dim=1)  # (batch, hidden_dim)
        return context, weights.squeeze(-1)


class GEMAGate(nn.Module):
    """
    Gated Emoji-aware Multimodal Attention (paper Section 4.4.2).

    Learns a gating vector that dynamically weights text vs emoji signals.
    When text-emoji polarity mismatch is high, the gate upweights the
    emoji channel (since mismatch → sarcasm signal).
    """
    def __init__(self, text_dim, emoji_dim, struct_dim):
        super().__init__()
        combined = text_dim + emoji_dim + struct_dim
        self.gate_text = nn.Linear(combined, text_dim)
        self.gate_emoji = nn.Linear(combined, emoji_dim)
        self.gate_struct = nn.Linear(combined, struct_dim)

    def forward(self, text_repr, emoji_repr, struct_repr):
        combined = torch.cat([text_repr, emoji_repr, struct_repr], dim=-1)
        g_t = torch.sigmoid(self.gate_text(combined))
        g_e = torch.sigmoid(self.gate_emoji(combined))
        g_s = torch.sigmoid(self.gate_struct(combined))
        fused = torch.cat([
            g_t * text_repr,
            g_e * emoji_repr,
            g_s * struct_repr
        ], dim=-1)
        return fused


class GEMASarcasmModel(nn.Module):
    """
    Full GEMA architecture for sarcasm detection.

    Supports ablation via `mode`:
      - 'full':       text + emoji + structural (default)
      - 'text_only':  text branch only
      - 'emoji_only': emoji + structural only
      - 'no_gate':    text + emoji + structural but simple concat (no GEMA gate)
    """

    def __init__(self, vocab_size, embed_dim=128, gru_hidden=64,
                 emoji_feat_dim=3, struct_feat_dim=8,
                 emoji_hidden=32, struct_hidden=16,
                 dropout=0.3, mode='full'):
        super().__init__()
        self.mode = mode

        # --- Text branch ---
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, gru_hidden, batch_first=True,
                          bidirectional=True, num_layers=2, dropout=dropout)
        self.text_attention = Attention(gru_hidden * 2)
        self.text_proj = nn.Linear(gru_hidden * 2, gru_hidden * 2)
        text_out_dim = gru_hidden * 2  # 128

        # --- Emoji branch ---
        self.emoji_mlp = nn.Sequential(
            nn.Linear(emoji_feat_dim, emoji_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(emoji_hidden, emoji_hidden)
        )
        emoji_out_dim = emoji_hidden  # 32

        # --- Structural branch ---
        self.struct_mlp = nn.Sequential(
            nn.Linear(struct_feat_dim, struct_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(struct_hidden, struct_hidden)
        )
        struct_out_dim = struct_hidden  # 16

        # --- GEMA fusion ---
        self.gema = GEMAGate(text_out_dim, emoji_out_dim, struct_out_dim)

        # --- Classification head ---
        if mode == 'text_only':
            fc_in = text_out_dim
        elif mode == 'emoji_only':
            fc_in = emoji_out_dim + struct_out_dim
        else:
            fc_in = text_out_dim + emoji_out_dim + struct_out_dim

        self.classifier = nn.Sequential(
            nn.Linear(fc_in, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(self, text_ids, emoji_feats, struct_feats):
        # Text branch
        embedded = self.embedding(text_ids)
        gru_out, _ = self.gru(embedded)
        text_repr, attn_weights = self.text_attention(gru_out)
        text_repr = F.relu(self.text_proj(text_repr))

        # Emoji branch
        emoji_repr = self.emoji_mlp(emoji_feats)

        # Structural branch
        struct_repr = self.struct_mlp(struct_feats)

        # Fusion
        if self.mode == 'text_only':
            fused = text_repr
        elif self.mode == 'emoji_only':
            fused = torch.cat([emoji_repr, struct_repr], dim=-1)
        elif self.mode == 'no_gate':
            fused = torch.cat([text_repr, emoji_repr, struct_repr], dim=-1)
        else:  # full GEMA
            fused = self.gema(text_repr, emoji_repr, struct_repr)

        logits = self.classifier(fused).squeeze(-1)
        return torch.sigmoid(logits)


# ============================================================
# 4. LOSS FUNCTION (handles class imbalance)
# ============================================================

class FocalLoss(nn.Module):
    """
    Focal loss for class imbalance (ESD has 62/38 split).
    Down-weights easy examples, focuses on hard ones.
    """
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target):
        bce = F.binary_cross_entropy(pred, target, reduction='none')
        pt = torch.where(target == 1, pred, 1 - pred)
        alpha_t = torch.where(target == 1, self.alpha, 1 - self.alpha)
        focal = alpha_t * (1 - pt) ** self.gamma * bce
        return focal.mean()


# ============================================================
# 5. TRAINING & EVALUATION
# ============================================================

def build_vocab(texts, max_vocab=10000):
    """Build vocabulary from training texts."""
    all_tokens = []
    for text in texts:
        all_tokens.extend(tokenize(str(text)))
    vocab = {'<PAD>': 0, '<UNK>': 1}
    for word, _ in Counter(all_tokens).most_common(max_vocab):
        if word not in vocab:
            vocab[word] = len(vocab)
    return vocab


def get_weighted_sampler(labels):
    """Create weighted sampler for class imbalance."""
    counts = Counter(labels)
    weights = [1.0 / counts[l] for l in labels]
    return WeightedRandomSampler(weights, len(weights), replacement=True)


def evaluate(model, dataloader, device, threshold=0.5):
    """Compute all metrics on a dataset."""
    model.eval()
    all_preds = []
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for text_ids, emoji_f, struct_f, labels in dataloader:
            text_ids = text_ids.to(device)
            emoji_f = emoji_f.to(device)
            struct_f = struct_f.to(device)

            probs = model(text_ids, emoji_f, struct_f)
            preds = (probs > threshold).float()

            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)

    metrics = {
        'accuracy':    accuracy_score(all_labels, all_preds),
        'f1_macro':    f1_score(all_labels, all_preds, average='macro'),
        'f1_sarcasm':  f1_score(all_labels, all_preds, pos_label=1),
        'precision':   precision_score(all_labels, all_preds, pos_label=1, zero_division=0),
        'recall':      recall_score(all_labels, all_preds, pos_label=1, zero_division=0),
        'roc_auc':     roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.0,
        'mcc':         matthews_corrcoef(all_labels, all_preds),
    }

    report = classification_report(
        all_labels, all_preds,
        target_names=["Normal (0)", "Sarcastic (1)"],
        output_dict=True
    )

    cm = confusion_matrix(all_labels, all_preds)

    return metrics, report, cm


def check_thresholds(metrics):
    """Check if metrics meet predefined success thresholds."""
    results = {}
    all_pass = True
    for key, threshold in THRESHOLDS.items():
        value = metrics.get(key, 0.0)
        passed = value >= threshold
        results[key] = {
            'value': round(value, 4),
            'threshold': threshold,
            'passed': passed
        }
        if not passed:
            all_pass = False
    return results, all_pass


def train_model(model, train_loader, val_loader, device,
                epochs=20, lr=1e-3, patience=5):
    """
    Training loop with early stopping and learning rate scheduling.
    """
    criterion = FocalLoss(alpha=0.38, gamma=2.0)  # alpha ≈ sarcasm proportion in ESD
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=2, verbose=True
    )

    best_f1 = 0.0
    best_state = None
    no_improve = 0
    history = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        n_batches = 0

        for text_ids, emoji_f, struct_f, labels in train_loader:
            text_ids = text_ids.to(device)
            emoji_f = emoji_f.to(device)
            struct_f = struct_f.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            probs = model(text_ids, emoji_f, struct_f)
            loss = criterion(probs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / n_batches

        # Validation
        val_metrics, _, _ = evaluate(model, val_loader, device)
        val_f1 = val_metrics['f1_macro']
        scheduler.step(val_f1)

        history.append({
            'epoch': epoch + 1,
            'train_loss': round(avg_loss, 4),
            'val_f1_macro': round(val_f1, 4),
            'val_roc_auc': round(val_metrics['roc_auc'], 4),
            'val_mcc': round(val_metrics['mcc'], 4),
        })

        print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | "
              f"Val F1: {val_f1:.4f} | Val AUC: {val_metrics['roc_auc']:.4f} | "
              f"Val MCC: {val_metrics['mcc']:.4f}")

        # Early stopping
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = model.state_dict().copy()
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history


# ============================================================
# 6. ABLATION STUDY
# ============================================================

def run_ablation(texts_train, labels_train, texts_val, labels_val,
                 texts_test, labels_test, vocab, device, args):
    """
    Run 4 model configurations to isolate contribution of each component.
    This directly addresses reviewer feedback about unclear component contributions.
    """
    configs = {
        'text_only':  {'mode': 'text_only',  'desc': 'Text Bi-GRU + attention only'},
        'emoji_only': {'mode': 'emoji_only', 'desc': 'Emoji features + structural only'},
        'no_gate':    {'mode': 'no_gate',    'desc': 'All features, simple concatenation'},
        'full_gema':  {'mode': 'full',       'desc': 'Full GEMA (gated fusion)'},
    }

    ablation_results = {}

    for name, config in configs.items():
        print(f"\n{'='*60}")
        print(f"ABLATION: {name} — {config['desc']}")
        print(f"{'='*60}")

        train_ds = SarcasmFeatureDataset(texts_train, labels_train, vocab)
        val_ds = SarcasmFeatureDataset(texts_val, labels_val, vocab)
        test_ds = SarcasmFeatureDataset(texts_test, labels_test, vocab)

        sampler = get_weighted_sampler(labels_train)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size)

        model = GEMASarcasmModel(
            vocab_size=len(vocab),
            mode=config['mode']
        ).to(device)

        model, history = train_model(
            model, train_loader, val_loader, device,
            epochs=args.epochs, lr=args.lr, patience=args.patience
        )

        test_metrics, report, cm = evaluate(model, test_loader, device)
        threshold_results, passed = check_thresholds(test_metrics)

        ablation_results[name] = {
            'config': config['desc'],
            'metrics': test_metrics,
            'threshold_check': threshold_results,
            'all_thresholds_met': passed,
            'confusion_matrix': cm.tolist(),
            'history': history,
        }

        print(f"\nTest results for {name}:")
        for k, v in test_metrics.items():
            status = "✓" if threshold_results.get(k, {}).get('passed', False) else "✗"
            thresh = THRESHOLDS.get(k, '-')
            print(f"  {k:15s}: {v:.4f}  (threshold: {thresh}) {status}")

    return ablation_results


# ============================================================
# 7. DATA LOADING FUNCTIONS
# ============================================================

def fix_mojibake_emojis(text: str) -> str:
    """
    Fix UTF-8 mojibake where emojis appear as garbled latin characters.
    CSV files commonly destroy emojis — this tries to recover them.
    """
    for src_enc in ('latin-1', 'cp1252'):
        try:
            fixed = text.encode(src_enc).decode('utf-8')
            if any(c in emoji_lib.EMOJI_DATA for c in fixed):
                return fixed
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return text


def _read_flexible(path):
    """Read CSV or Excel with encoding fallback."""
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.xlsx', '.xls'):
        xls = pd.ExcelFile(path, engine='openpyxl')
        frames = [(s, pd.read_excel(xls, sheet_name=s)) for s in xls.sheet_names]
        _, df = max(frames, key=lambda x: len(x[1]))
        return df
    for enc in ('utf-8', 'utf-8-sig', 'latin-1', 'cp1252'):
        try:
            return pd.read_csv(path, encoding=enc)
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue
    return None


def load_esd_dataset(path="Final_dataset_Facebook.csv", labels_path=None):
    """
    Load ESD dataset from one or two files.

    Supports:
      1. Single file: text + label in same CSV/XLSX
      2. Two files:  --esd_path Final_dataset_Facebook.csv
                     --labels_path Final_dataset_Facebook_labels.csv
    """
    if not os.path.exists(path):
        print(f"Not found: '{path}'")
        print("Download from: https://github.com/jsubram/Sarcasm-Detection-Using-Emoji")
        return None

    print(f"Reading: {path}")
    df = _read_flexible(path)
    if df is None:
        return None
    print(f"  {len(df)} rows, columns: {list(df.columns)}")

    # --- Merge separate labels file if provided ---
    if labels_path and os.path.exists(labels_path):
        print(f"Reading labels: {labels_path}")
        df_lab = _read_flexible(labels_path)
        if df_lab is not None:
            print(f"  {len(df_lab)} rows, columns: {list(df_lab.columns)}")

            if len(df) == len(df_lab):
                # The labels file likely has a single column of 0/1 values.
                # Detect which column is numeric (the label), even if it has the
                # same name as a column in the data file (e.g. both called 'Comments').
                label_col = None
                for c in df_lab.columns:
                    vals = pd.to_numeric(df_lab[c], errors='coerce').dropna()
                    if len(vals) > len(df_lab) * 0.5 and set(vals.astype(int).unique()).issubset({0,1}):
                        label_col = c
                        break

                if label_col is not None:
                    df['label'] = df_lab[label_col].reset_index(drop=True)
                    print(f"  Attached label column '{label_col}' from labels file")
                else:
                    # Just take the first column as the label
                    df['label'] = df_lab.iloc[:, 0].reset_index(drop=True)
                    print(f"  Attached first column '{df_lab.columns[0]}' as label (guessing)")
            else:
                print(f"  WARNING: row count mismatch ({len(df)} vs {len(df_lab)})")
            print(f"  Result: {len(df)} rows, columns: {list(df.columns)}")

    # --- Drop junk columns (e.g. 'Unnamed: 1' from CSV trailing commas) ---
    junk = [c for c in df.columns if c.startswith('Unnamed')]
    if junk:
        df = df.drop(columns=junk)
        print(f"  Dropped empty columns: {junk}")

    # --- Find text column ---
    col_map = {}
    for c in ['Comments', 'comments', 'text', 'Text', 'tweet', 'Tweet',
              'comment', 'sentence', 'content']:
        if c in df.columns:
            col_map['text'] = c
            break
    if 'text' not in col_map:
        str_cols = [c for c in df.columns if df[c].dtype == 'object']
        if len(str_cols) >= 1:
            col_map['text'] = str_cols[0]
            print(f"  Guessing text column: '{str_cols[0]}'")

    # --- Find label column ---
    # Check 'label' first (we may have created it from the labels file above)
    for c in ['label', '0/1', 'Label', 'sarcasm', 'Sarcasm', 'labels',
              'is_sarcastic']:
        if c in df.columns:
            col_map['label'] = c
            break
    if 'label' not in col_map:
        for c in ['Sarcasm_Y_N', 'sarcasm_y_n', 'Y/N']:
            if c in df.columns:
                df['label'] = df[c].map({'Y': 1, 'N': 0, 'y': 1, 'n': 0})
                col_map['label'] = 'label'
                break

    if 'text' not in col_map or 'label' not in col_map:
        print(f"Cannot find text/label in columns: {list(df.columns)}")
        return None

    df = df.rename(columns={col_map['text']: 'text', col_map['label']: 'label'})
    df = df.dropna(subset=['text', 'label'])
    df['text'] = df['text'].astype(str)
    try:
        df['label'] = df['label'].astype(float).astype(int)
    except ValueError:
        df['label'] = df['label'].map({'Y':1,'N':0,'y':1,'n':0,'1':1,'0':0})
        df = df.dropna(subset=['label'])
        df['label'] = df['label'].astype(int)
    df = df[df['label'].isin([0, 1])].reset_index(drop=True)

    # --- Fix emojis ---
    df['text'] = df['text'].apply(fix_mojibake_emojis)
    df['text'] = df['text'].str.replace('_x000D_', ' ', regex=False)
    df['text'] = df['text'].str.replace(r'\s+', ' ', regex=True).str.strip()

    # --- Emoji diagnostic ---
    n_emoji = sum(1 for t in df['text'] if any(c in emoji_lib.EMOJI_DATA for c in t))
    n_mojibake = sum(1 for t in df['text']
                     if any(s in t for s in ['ðŸ', '\xc3', '\xc2']))
    print(f"\nEmoji check: {n_emoji}/{len(df)} have real emojis, {n_mojibake} still mojibake")
    if n_emoji == 0 and n_mojibake > 0:
        print("  CSV destroyed emojis. Fix: re-save as UTF-8 CSV from Google Sheets.")
    if n_emoji == 0 and n_mojibake == 0:
        print("  No emojis found (may be pre-stripped). Using text-only features.")

    if len(df) < 500:
        print(f"\n*** Only {len(df)} samples! Need 1000+ for meaningful deep learning.")
        print("    Full ESD: github.com/jsubram/Sarcasm-Detection-Using-Emoji/tree/master/Data")

    print(f"\nLoaded: {len(df)} samples, sarcastic: {df['label'].sum()} ({df['label'].mean()*100:.1f}%)")
    for _, r in df.head(3).iterrows():
        ej = [c for c in r['text'] if c in emoji_lib.EMOJI_DATA]
        print(f"  [{r['label']}] {r['text'][:80]}  ({'emojis:'+str(ej) if ej else 'no-emoji'})")
    return df



def load_bluesky_dataset(sarcastic_path="context_sarcastic.csv",
                         normal_path="context_normal.csv",
                         bert_path="bert_annotated_sarcasm.csv"):
    """
    Load BlueSky data from the scraping pipeline.
    Combines context-aware scraped data + BERT-annotated data.
    """
    frames = []

    # Context-aware scraped data
    for path, label_col in [(sarcastic_path, 'label'), (normal_path, 'label')]:
        if os.path.exists(path):
            df = pd.read_csv(path)
            if 'target_post' in df.columns:
                df = df.rename(columns={'target_post': 'text'})
            frames.append(df[['text', 'label']])

    # BERT-annotated data
    if os.path.exists(bert_path):
        df = pd.read_csv(bert_path)
        frames.append(df[['text', 'label']])

    if not frames:
        print("No BlueSky data found. Run the scrapers first:")
        print("  1. bluesky_post_comment.py (context-aware scraper)")
        print("  2. bluesky_scrapper.py → BERTanalyzer.py (BERT annotation)")
        return None

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.dropna(subset=['text', 'label'])
    combined['text'] = combined['text'].astype(str)
    combined['label'] = combined['label'].astype(int)
    combined = combined.drop_duplicates(subset=['text']).reset_index(drop=True)

    print(f"Loaded BlueSky dataset: {len(combined)} samples, "
          f"sarcastic: {combined['label'].sum()} ({combined['label'].mean()*100:.1f}%)")
    return combined


# ============================================================
# 8. MAIN EXECUTION
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='GEMA Sarcasm Detection Framework')
    parser.add_argument('--dataset', type=str, default='esd',
                        choices=['esd', 'bluesky', 'combined'],
                        help='Dataset to use')
    parser.add_argument('--esd_path', type=str, default='Final_dataset_Facebook.csv',
                        help='Path to ESD dataset (.xlsx or .csv)')
    parser.add_argument('--labels_path', type=str, default=None,
                        help='Path to separate labels file (e.g. Final_dataset_Facebook_labels.csv)')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--ablation', action='store_true',
                        help='Run full ablation study')
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Directory for results')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # --- Load data ---
    if args.dataset == 'esd':
        df = load_esd_dataset(args.esd_path, labels_path=args.labels_path)
    elif args.dataset == 'bluesky':
        df = load_bluesky_dataset()
    else:  # combined
        df_esd = load_esd_dataset(args.esd_path, labels_path=args.labels_path)
        df_bsky = load_bluesky_dataset()
        frames = [f for f in [df_esd, df_bsky] if f is not None]
        df = pd.concat(frames, ignore_index=True) if frames else None

    if df is None or len(df) < 50:
        print("Insufficient data. Exiting.")
        return

    # --- Train / Val / Test split (60/20/20, stratified) ---
    texts = df['text'].values
    labels = df['label'].values

    X_train, X_temp, y_train, y_temp = train_test_split(
        texts, labels, test_size=0.4, random_state=SEED, stratify=labels
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=SEED, stratify=y_temp
    )

    print(f"\nSplit: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")
    print(f"Train sarcasm rate: {np.mean(y_train):.3f}")
    print(f"Val sarcasm rate:   {np.mean(y_val):.3f}")
    print(f"Test sarcasm rate:  {np.mean(y_test):.3f}")

    # --- Build vocab from training data only ---
    vocab = build_vocab(X_train, max_vocab=10000)
    print(f"Vocabulary size: {len(vocab)}")

    # --- Run experiment ---
    if args.ablation:
        results = run_ablation(
            X_train, y_train.tolist(),
            X_val, y_val.tolist(),
            X_test, y_test.tolist(),
            vocab, device, args
        )

        # Save ablation results
        output_path = os.path.join(args.output_dir, 'ablation_results.json')
        # Convert numpy types for JSON
        def convert(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj

        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, default=convert)
        print(f"\nAblation results saved to {output_path}")

        # Summary comparison
        print(f"\n{'='*70}")
        print("ABLATION SUMMARY")
        print(f"{'='*70}")
        print(f"{'Config':<15} {'F1-macro':>10} {'F1-sarc':>10} {'AUC':>10} {'MCC':>10} {'Pass?':>8}")
        print("-" * 70)
        for name, res in results.items():
            m = res['metrics']
            p = "YES" if res['all_thresholds_met'] else "NO"
            print(f"{name:<15} {m['f1_macro']:>10.4f} {m['f1_sarcasm']:>10.4f} "
                  f"{m['roc_auc']:>10.4f} {m['mcc']:>10.4f} {p:>8}")

    else:
        # Single run with full GEMA
        train_ds = SarcasmFeatureDataset(X_train, y_train.tolist(), vocab)
        val_ds = SarcasmFeatureDataset(X_val, y_val.tolist(), vocab)
        test_ds = SarcasmFeatureDataset(X_test, y_test.tolist(), vocab)

        sampler = get_weighted_sampler(y_train.tolist())
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size)

        model = GEMASarcasmModel(vocab_size=len(vocab), mode='full').to(device)
        print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")

        model, history = train_model(
            model, train_loader, val_loader, device,
            epochs=args.epochs, lr=args.lr, patience=args.patience
        )

        # Test evaluation
        print(f"\n{'='*50}")
        print("FINAL TEST RESULTS")
        print(f"{'='*50}")
        test_metrics, report, cm = evaluate(model, test_loader, device)

        for k, v in test_metrics.items():
            print(f"  {k:15s}: {v:.4f}")

        print(f"\nConfusion Matrix:")
        print(f"  TN={cm[0][0]:5d}  FP={cm[0][1]:5d}")
        print(f"  FN={cm[1][0]:5d}  TP={cm[1][1]:5d}")

        # Threshold check
        print(f"\nThreshold Check:")
        threshold_results, all_pass = check_thresholds(test_metrics)
        for k, v in threshold_results.items():
            status = "PASS ✓" if v['passed'] else "FAIL ✗"
            print(f"  {k:15s}: {v['value']:.4f} >= {v['threshold']}  → {status}")
        print(f"\nOverall: {'ALL THRESHOLDS MET ✓' if all_pass else 'SOME THRESHOLDS NOT MET ✗'}")

        # Save model + results
        torch.save(model.state_dict(),
                    os.path.join(args.output_dir, 'gema_model.pt'))
        with open(os.path.join(args.output_dir, 'test_results.json'), 'w') as f:
            json.dump({
                'metrics': test_metrics,
                'threshold_check': threshold_results,
                'history': history,
                'confusion_matrix': cm.tolist()
            }, f, indent=2, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else x)

        print(f"\nResults saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
