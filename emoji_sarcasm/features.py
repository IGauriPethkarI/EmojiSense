import torch
import emoji as emoji_lib
import re
import numpy as np
import pandas as pd
from pathlib import Path
from functools import lru_cache
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from transformers import BertTokenizer, BertModel
from emosent import get_emoji_sentiment_rank


@lru_cache(maxsize=1024)
def _emoji_sentiment(char):
    """Cached Novak sentiment lookup via emosent-py."""
    try:
        r = get_emoji_sentiment_rank(char)
        return r.get("sentiment_score", 0.0) if r else 0.0
    except Exception:
        return 0.0


_CENTROID_CACHE = {}


def _load_centroid_distances():
    """Return current centroid cache (may be empty if not set)."""
    return _CENTROID_CACHE


def set_centroid_distances(centroid_map):
    """Set fold-aware centroid distances. Call per fold to avoid leakage."""
    global _CENTROID_CACHE
    _CENTROID_CACHE = dict(centroid_map) if centroid_map else {}


def compute_fold_centroids(df, fe_instance, min_samples=10):
    """Sarc vs non-sarc embedding centroid distance per emoji, computed
    on a training fold only (no test data) to prevent label leakage.

    df: DataFrame with 'text' and 'label' columns.
    Returns: dict {emoji_char: cosine_distance}.
    """
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_distances

    # extract primary emoji + clean text per row
    rows = []
    for _, r in df.iterrows():
        emojis = fe_instance.extract_emojis(str(r["text"]))
        if emojis:
            rows.append({
                "emoji": emojis[0],
                "label": int(r["label"]),
                "clean": fe_instance.clean_text(str(r["text"])),
            })
    if not rows:
        return {}

    sbert = SentenceTransformer("all-MiniLM-L6-v2")
    tmp = pd.DataFrame(rows)
    result = {}
    for emoji_char, grp in tmp.groupby("emoji"):
        sarc = grp[grp["label"] == 1]
        nonsc = grp[grp["label"] == 0]
        if len(sarc) < min_samples or len(nonsc) < min_samples:
            continue
        emb_s = sbert.encode(sarc["clean"].tolist(), show_progress_bar=False)
        emb_n = sbert.encode(nonsc["clean"].tolist(), show_progress_bar=False)
        c_s = emb_s.mean(axis=0, keepdims=True)
        c_n = emb_n.mean(axis=0, keepdims=True)
        result[emoji_char] = float(cosine_distances(c_s, c_n)[0, 0])
    return result

SKIN_TONES = set(chr(c) for c in range(0x1F3FB, 0x1F400))
VS16 = '\uFE0F'

class UnifiedFeatureExtractor:
    """Combines BERT embeddings, emoji analysis, and structural cues."""
    
    def __init__(self, bert_model_name='bert-base-uncased'):
        print(f"Initializing Unified Feature Extractor with {bert_model_name}...")
        self.tokenizer = BertTokenizer.from_pretrained(bert_model_name)
        self.bert_model = BertModel.from_pretrained(bert_model_name)
        self.vader = SentimentIntensityAnalyzer()
        
    def normalise_emoji(self, e: str) -> str:
        """Remove skin-tone modifiers and VS-16."""
        return ''.join(c for c in e if c not in SKIN_TONES and c != VS16)

    def extract_emojis(self, text: str) -> list:
        """Extract and normalise all emojis from text."""
        raw = [c for c in str(text) if c in emoji_lib.EMOJI_DATA]
        return [self.normalise_emoji(e) for e in raw if self.normalise_emoji(e)]

    def clean_text(self, text: str) -> str:
        """Standard text cleaning for GRU branch."""
        text = str(text).lower()
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        text = re.sub(r'@\w+', '', text)
        text = re.sub(r'#(\w+)', r'\1', text)
        text = emoji_lib.replace_emoji(text, replace=' ')
        return re.sub(r'\s+', ' ', text).strip()

    def get_bert_embeddings(self, text: str, device='cpu'):
        """Generates [CLS] token representation."""
        inputs = self.tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=128).to(device)
        self.bert_model.to(device)
        with torch.no_grad():
            outputs = self.bert_model(**inputs)
        return outputs.last_hidden_state[:, 0, :]

    def get_emoji_positions(self, text: str) -> list:
        """Classifies emoji positions into 5 categories."""
        text_stripped = str(text).strip()
        if not text_stripped:
            return [0.0] * 5

        sentences = re.split(r'(?<=[.!?])\s+', text_stripped)
        emoji_chars = set(emoji_lib.EMOJI_DATA.keys())
        pos_dist = [0.0] * 5 # [msg_final, sent_final, sent_init, mid, standalone]
        
        for sent_idx, sentence in enumerate(sentences):
            tokens = list(sentence)
            emoji_indices = [i for i, c in enumerate(tokens) if c in emoji_chars]
            for ei in emoji_indices:
                non_emoji = [c for c in tokens if c not in emoji_chars and not c.isspace()]
                if len(non_emoji) == 0: pos_dist[4] += 1
                elif ei == len(tokens) - 1 and sent_idx == len(sentences) - 1: pos_dist[0] += 1
                elif ei == len(tokens) - 1: pos_dist[1] += 1
                elif ei == 0: pos_dist[2] += 1
                else: pos_dist[3] += 1
        
        total = sum(pos_dist) or 1.0
        return [x / total for x in pos_dist]

    def extract_features(self, text: str):
        """Extract emoji + structural features and clean text for the GRU branch."""
        text_str = str(text)
        clean = self.clean_text(text_str)

        # emoji features
        emojis = self.extract_emojis(text_str)
        e_sentiment = (sum(_emoji_sentiment(e) for e in emojis) / len(emojis)) if emojis else 0.0
        e_count = min(len(emojis), 10) / 10.0
        e_unique = min(len(set(emojis)), 10) / 10.0
        emoji_feats = [e_sentiment, e_count, e_unique]

        # structural features (VADER on emoji-free clean text to avoid leakage)
        v_compound = self.vader.polarity_scores(clean)["compound"]
        mismatch = abs(v_compound - e_sentiment)

        length = len(text_str) or 1
        caps = sum(1 for c in text_str if c.isupper()) / length
        punct = (text_str.count("!") + text_str.count("?")) / length

        struct_feats = (
            [v_compound, mismatch, caps, punct, min(length / 280.0, 1.0)]
            + self.get_emoji_positions(text_str)
        )

        # centroid distance feature (sarc vs non-sarc embedding distance for this emoji)
        c_dist = max((_CENTROID_CACHE.get(e, 0.0) for e in emojis), default=0.0)
        struct_feats.append(c_dist)

        return clean, emoji_feats, struct_feats

if __name__ == "__main__":
    extractor = UnifiedFeatureExtractor()
    sample = "I LOVE working on weekends... 🙄"
    clean, e_f, s_f = extractor.extract_features(sample)
    print(f"Original: {sample}")
    print(f"Clean: {clean}")
    print(f"Emoji Feats: {e_f}")
    print(f"Struct Feats: {s_f}")
