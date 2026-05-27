import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from emoji_sarcasm.features import UnifiedFeatureExtractor
from collections import Counter
import os
import re

class UnifiedSarcasmDataset(Dataset):
    """
    Dataset that provides:
    - word_ids
    - bert_vector
    - emoji_feats
    - struct_feats
    - sarcasm_label
    - sentiment_label
    """
    def __init__(self, df, feature_extractor, vocab, max_len=50, device='cpu'):
        self.df = df
        self.fe = feature_extractor
        self.vocab = vocab
        self.max_len = max_len
        self.device = device
        
        print(f"Preprocessing {len(df)} samples (BERT pre-computed once)...")
        self.processed_data = []
        for idx, row in df.iterrows():
            text = str(row['text'])
            clean_text, emoji_feats, struct_feats = self.fe.extract_features(text)

            # Word IDs for GRU
            tokens = re.findall(r'\w+', clean_text.lower())
            word_ids = [vocab.get(t, vocab["<UNK>"]) for t in tokens][:max_len]
            word_ids += [vocab["<PAD>"]] * (max_len - len(word_ids))

            # Pre-compute BERT [CLS] once — NOT per epoch (10x speedup)
            bert_vec = self.fe.get_bert_embeddings(text, device=device).squeeze(0).cpu()

            # Sentiment Label (VADER based)
            v_comp = struct_feats[0]
            if v_comp > 0.05: sent_label = 2
            elif v_comp < -0.05: sent_label = 0
            else: sent_label = 1

            self.processed_data.append({
                'word_ids': torch.tensor(word_ids, dtype=torch.long),
                'bert_vec': bert_vec,
                'emoji_feats': torch.tensor(emoji_feats, dtype=torch.float32),
                'struct_feats': torch.tensor(struct_feats, dtype=torch.float32),
                'sarc_label': int(row['label']),
                'sent_label': sent_label
            })

    def __len__(self):
        return len(self.processed_data)

    def __getitem__(self, idx):
        item = self.processed_data[idx]
        return (item['word_ids'], item['bert_vec'], item['emoji_feats'],
                item['struct_feats'], item['sarc_label'], item['sent_label'])

def build_vocab(df, min_freq=2, max_size=10000):
    all_text = " ".join(df['text'].astype(str).tolist())
    words = re.findall(r'\w+', all_text.lower())
    counts = Counter(words)
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, count in counts.most_common(max_size):
        if count >= min_freq:
            vocab[word] = len(vocab)
    return vocab

def load_flexible_data(path, labels_path=None):
    """Reuse the robust data reading logic."""
    import os
    def _read_flexible(p):
        ext = os.path.splitext(p)[1].lower()
        if ext in ('.xlsx', '.xls'): return pd.read_excel(p)
        for enc in ('utf-8', 'utf-8-sig', 'latin-1', 'cp1252'):
            try: return pd.read_csv(p, encoding=enc)
            except: continue
        return None

    df = _read_flexible(path)
    if df is None: return None
    
    if labels_path and os.path.exists(labels_path):
        df_lab = _read_flexible(labels_path)
        if df_lab is not None and len(df) == len(df_lab):
            df['label'] = df_lab.iloc[:, 0].values # Guess first column
            
    # Detect columns
    t_col = next((c for c in ['text', 'Comments', 'tweet', 'sentence'] if c in df.columns), df.columns[0])
    l_col = next((c for c in ['label', 'sentiment_label', 'sarcasm', 'Label', 'is_sarcastic'] if c in df.columns), None)
    
    if not l_col: return None # Essential
    
    df = df.rename(columns={t_col: 'text', l_col: 'label'})
    df = df.dropna(subset=['text', 'label'])
    df['label'] = pd.to_numeric(df['label'], errors='coerce').fillna(0).astype(int)
    return df[['text', 'label']]

def get_dataloader(df, fe, vocab, batch_size=32, shuffle=True, device='cpu', weight_imbalance=True):
    dataset = UnifiedSarcasmDataset(df, fe, vocab, device=device)
    
    sampler = None
    if weight_imbalance:
        labels = df['label'].values
        counts = Counter(labels)
        weights = [1.0/counts[l] for l in labels]
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
        shuffle = False # Sampler handles shuffle
        
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, sampler=sampler)

if __name__ == "__main__":
    fe = UnifiedFeatureExtractor()
    df = pd.DataFrame({'text': ["hi", "there"], 'label': [0, 1]})
    vocab = build_vocab(df)
    dl = get_dataloader(df, fe, vocab, batch_size=1, shuffle=False)
    for batch in dl:
        print("Batch loaded.")
        break
