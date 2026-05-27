import os
import sys
import random
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import argparse
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import classification_report, f1_score, roc_auc_score, accuracy_score, matthews_corrcoef
from statsmodels.stats.contingency_tables import mcnemar
from emoji_sarcasm.model import UnifiedGEMAModel
from emoji_sarcasm.data_loader import get_dataloader, build_vocab, load_flexible_data
from emoji_sarcasm.features import UnifiedFeatureExtractor, compute_fold_centroids, set_centroid_distances


SEED = 42


def set_global_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class MultiTaskFocalLoss(nn.Module):
    def __init__(self, alpha=0.4, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target):
        # pred: (B, 2), target: (B)
        probs = torch.softmax(pred, dim=1)
        # Get probs of the true class
        pt = probs.gather(1, target.unsqueeze(1)).squeeze(1)
        loss = -self.alpha * (1 - pt)**self.gamma * torch.log(pt + 1e-8)
        return loss.mean()

def train_epoch(model, loader, optimizer, sarc_criterion, sent_criterion, device, alpha=0.7):
    model.train()
    total_loss = 0
    for batch in loader:
        words, bert, emoji, struct, sarc_targets, sent_targets = [b.to(device) if torch.is_tensor(b) else b for b in batch]
        # bert vector in dataset was (B, 768), but loader might add dim if not careful.
        # Ensure bert is (B, 768)
        
        optimizer.zero_grad()
        sarc_out, sent_out = model(words, bert, emoji, struct)
        
        loss_sarc = sarc_criterion(sarc_out, sarc_targets)
        loss_sent = sent_criterion(sent_out, sent_targets)
        
        # Combined loss with weighting
        loss = alpha * loss_sarc + (1 - alpha) * loss_sent
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def evaluate(model, loader, device):
    model.eval()
    all_sarc_preds = []
    all_sarc_probs = []
    all_sarc_targets = []
    
    with torch.no_grad():
        for batch in loader:
            words, bert, emoji, struct, sarc_targets, sent_targets = [b.to(device) if torch.is_tensor(b) else b for b in batch]
            sarc_out, _ = model(words, bert, emoji, struct)
            
            probs = torch.softmax(sarc_out, dim=1)[:, 1]
            preds = torch.argmax(sarc_out, dim=1)
            
            all_sarc_preds.extend(preds.cpu().numpy())
            all_sarc_probs.extend(probs.cpu().numpy())
            all_sarc_targets.extend(sarc_targets.cpu().numpy())
            
    metrics = {
        'acc': accuracy_score(all_sarc_targets, all_sarc_preds),
        'f1_macro': f1_score(all_sarc_targets, all_sarc_preds, average='macro'),
        'f1_sarcasm': f1_score(all_sarc_targets, all_sarc_preds, average='binary', pos_label=1),
        'auc': roc_auc_score(all_sarc_targets, all_sarc_probs) if len(set(all_sarc_targets)) > 1 else 0.0,
        'mcc': matthews_corrcoef(all_sarc_targets, all_sarc_preds),
        '_probs': np.array(all_sarc_probs),
        '_targets': np.array(all_sarc_targets),
    }
    return metrics, classification_report(all_sarc_targets, all_sarc_preds)

def run_cv(df, fe, n_folds=5, epochs=5, batch_size=16, lr=1e-3, device='cpu'):
    """5-fold stratified CV. Returns per-fold metrics + McNemar full_gema vs text_only."""
    set_global_seeds(SEED)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    labels = df['label'].values
    fold_metrics = []
    all_preds_full = np.zeros(len(df), dtype=int)
    all_preds_text = np.zeros(len(df), dtype=int)
    all_targets = np.zeros(len(df), dtype=int)

    for fold, (train_idx, test_idx) in enumerate(skf.split(df, labels)):
        set_global_seeds(SEED + fold)
        print(f'\n--- Fold {fold+1}/{n_folds} ---')
        train_df = df.iloc[train_idx].reset_index(drop=True)
        test_df = df.iloc[test_idx].reset_index(drop=True)
        vocab = build_vocab(train_df)

        # fold-aware centroid distances (no leakage)
        print(f'  Computing fold centroids from train split only...')
        fold_centroids = compute_fold_centroids(train_df, fe)
        set_centroid_distances(fold_centroids)
        print(f'  {len(fold_centroids)} emojis with fold centroids')

        train_loader = get_dataloader(train_df, fe, vocab, batch_size,
                                      device=device, weight_imbalance=True)
        test_loader = get_dataloader(test_df, fe, vocab, batch_size,
                                     shuffle=False, device=device,
                                     weight_imbalance=False)

        # full GEMA
        model = UnifiedGEMAModel(vocab_size=len(vocab)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sarc_crit = MultiTaskFocalLoss(alpha=0.4)
        sent_crit = nn.CrossEntropyLoss()
        for ep in range(epochs):
            train_epoch(model, train_loader, optimizer, sarc_crit, sent_crit, device)
        metrics, _ = evaluate(model, test_loader, device)
        fold_metrics.append(metrics)

        # collect predictions for McNemar
        model.eval()
        offset = 0
        for batch in test_loader:
            words, bert, emoji_f, struct_f, sarc_t, _ = [b.to(device) if torch.is_tensor(b) else b for b in batch]
            with torch.no_grad():
                sarc_out, _ = model(words, bert, emoji_f, struct_f)
            preds = torch.argmax(sarc_out, dim=1).cpu().numpy()
            n = len(preds)
            all_preds_full[test_idx[offset:offset+n]] = preds
            all_targets[test_idx[offset:offset+n]] = sarc_t.cpu().numpy() if torch.is_tensor(sarc_t) else sarc_t
            offset += n

        # text-only baseline (zero out emoji + struct features)
        model_text = UnifiedGEMAModel(vocab_size=len(vocab)).to(device)
        opt_text = torch.optim.AdamW(model_text.parameters(), lr=lr, weight_decay=1e-4)
        for ep in range(epochs):
            train_epoch(model_text, train_loader, opt_text, sarc_crit, sent_crit, device)
        model_text.eval()
        offset = 0
        for batch in test_loader:
            words, bert, emoji_f, struct_f, sarc_t, _ = [b.to(device) if torch.is_tensor(b) else b for b in batch]
            with torch.no_grad():
                sarc_out, _ = model_text(words, bert,
                                         torch.zeros_like(emoji_f),
                                         torch.zeros_like(struct_f))
            preds = torch.argmax(sarc_out, dim=1).cpu().numpy()
            n = len(preds)
            all_preds_text[test_idx[offset:offset+n]] = preds
            offset += n

    # aggregate
    print('\n=== 5-Fold CV Results (full_gema) ===')
    for k in fold_metrics[0].keys():
        if k.startswith('_'):
            continue
        vals = [float(m[k]) for m in fold_metrics if k in m]
        print(f'  {k}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}')

    # McNemar's test
    correct_full = (all_preds_full == all_targets)
    correct_text = (all_preds_text == all_targets)
    b = int(((correct_full) & (~correct_text)).sum())  # full correct, text wrong
    c = int(((~correct_full) & (correct_text)).sum())  # full wrong, text correct
    table = np.array([[0, b], [c, 0]])
    try:
        mc = mcnemar(table, exact=True)
        print(f'\n=== McNemar: full_gema vs text_only ===')
        print(f'  b={b} (full correct, text wrong), c={c} (full wrong, text correct)')
        print(f'  statistic={mc.statistic:.4f}, p={mc.pvalue:.4e}')
    except Exception as e:
        print(f'  McNemar failed: {e}')

    return fold_metrics


def main(args):
    set_global_seeds(SEED)
    if args.force_cpu:
        device = torch.device('cpu')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Portable paths – resolved relative to the repo root
    _HERE = os.path.dirname(os.path.abspath(__file__))
    REPO_ROOT = os.path.dirname(_HERE)
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)

    DATASET_DIR = os.path.join(REPO_ROOT, "dataset")
    ESD_PATH    = os.path.join(REPO_ROOT, "emoji_semantics", "esd_text_preprocessed.csv")
    FB_DATA     = os.path.join(REPO_ROOT, "sarcasm_latest_experiment", "Final_Dataset_Facebook.csv")
    FB_LABELS   = os.path.join(REPO_ROOT, "sarcasm_latest_experiment", "Final_Dataset_Facebook_Labels.csv")
    # Built-in dataset folder option
    BSKY_SARC   = os.path.join(DATASET_DIR, "sarcasm_dataset_1.csv")

    # 1. Load Data
    print("Loading datasets...")
    if args.dataset == 'esd':
        df = load_flexible_data(ESD_PATH)
    elif args.dataset == 'facebook':
        df = load_flexible_data(FB_DATA, FB_LABELS)
    elif args.dataset == 'bsky':
        df = load_flexible_data(BSKY_SARC)
    else: # all
        frames = []
        for p, lp in [(ESD_PATH, None), (FB_DATA, FB_LABELS), (BSKY_SARC, None)]:
            if os.path.exists(p):
                d = load_flexible_data(p, lp)
                if d is not None:
                    frames.append(d)
        df = pd.concat(frames, ignore_index=True) if frames else None
    
    if args.limit:
        df = df.sample(min(args.limit, len(df)), random_state=SEED)
    
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df['label'])
    
    # 2. Setup
    fe = UnifiedFeatureExtractor()
    vocab = build_vocab(train_df)
    
    train_loader = get_dataloader(train_df, fe, vocab, batch_size=args.batch_size, device=device)
    test_loader = get_dataloader(test_df, fe, vocab, batch_size=args.batch_size, device=device, weight_imbalance=False)
    
    model = UnifiedGEMAModel(vocab_size=len(vocab)).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sarc_criterion = MultiTaskFocalLoss(alpha=0.4)
    sent_criterion = nn.CrossEntropyLoss()
    
    # 3. Train
    print("Starting training...")
    best_f1 = 0
    for epoch in range(args.epochs):
        loss = train_epoch(model, train_loader, optimizer, sarc_criterion, sent_criterion, device)
        metrics, report = evaluate(model, test_loader, device)
        
        print(f"Epoch {epoch+1}/{args.epochs} | Loss: {loss:.4f} | F1: {metrics['f1_macro']:.4f} | AUC: {metrics['auc']:.4f}")
        
        if metrics['f1_macro'] > best_f1:
            best_f1 = metrics['f1_macro']
            # torch.save(model.state_dict(), "best_model.pt")
            
    print("\nFinal Evaluation on Test Set:")
    _, report = evaluate(model, test_loader, device)
    print(report)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="bsky", choices=["esd", "facebook", "bsky", "all"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--limit", type=int, default=500, help="Limit samples for quick test")
    parser.add_argument("--force_cpu", action="store_true", help="Force CPU usage")
    args = parser.parse_args()
    main(args)
