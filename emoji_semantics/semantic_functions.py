"""
Importable Stream 2 functions extracted from embeddings.ipynb and normalization.ipynb.
Used by affect_pipeline.ipynb and available to other streams.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import emoji as emoji_lib
from sklearn.metrics.pairwise import cosine_similarity, cosine_distances
from sklearn.mixture import GaussianMixture

SKIN_TONES = {chr(c) for c in range(0x1F3FB, 0x1F400)}
MIN_SAMPLES = 15
MODEL_NAME = "all-MiniLM-L6-v2"


def normalise_emoji(e: str) -> str:
    e = "".join(c for c in e if c not in SKIN_TONES)
    return e.replace("\ufe0f", "")


def extract_emojis(text: str) -> list:
    return [normalise_emoji(e["emoji"]) for e in emoji_lib.emoji_list(str(text))]


def load_preprocessed_esd(csv_path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)
    tqdm.pandas()
    df["extracted_emojis"] = df["text"].progress_apply(extract_emojis)
    df["emoji_count"] = df["extracted_emojis"].apply(len)
    df["primary_emoji"] = df["extracted_emojis"].apply(
        lambda lst: lst[0] if lst else None
    )
    df = df[df["primary_emoji"].notna()].reset_index(drop=True)
    emoji_counts = df["primary_emoji"].value_counts()
    valid = emoji_counts[emoji_counts >= MIN_SAMPLES].index
    df = df[df["primary_emoji"].isin(valid)].reset_index(drop=True)
    return df


def compute_embeddings(df, text_col="clean_text", batch_size=256, save_path=None):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME)
    texts = df[text_col].fillna("").tolist()
    embeddings = model.encode(
        texts, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True
    )
    if save_path:
        np.save(save_path, embeddings)
    return embeddings


def compute_stability(df, embeddings, min_samples=MIN_SAMPLES,
                      sample_per_class=100, n_between=500, random_state=42):
    rng = np.random.default_rng(random_state)
    valid = df["primary_emoji"].value_counts()
    valid = valid[valid >= min_samples].index
    results = []
    for emoji_char in tqdm(valid, desc="Stability"):
        idxs = df[df["primary_emoji"] == emoji_char].index.tolist()
        if len(idxs) < 2:
            continue
        sampled = (
            idxs
            if len(idxs) <= sample_per_class
            else rng.choice(idxs, sample_per_class, replace=False).tolist()
        )
        embs = embeddings[sampled]
        sim = cosine_similarity(embs)
        upper = np.triu_indices(len(sampled), k=1)
        within_mean = sim[upper].mean()

        other = df[df["primary_emoji"] != emoji_char].index.tolist()
        other_sample = rng.choice(other, min(n_between, len(other)), replace=False)
        between_sims = cosine_similarity(embs, embeddings[other_sample]).flatten()
        between_mean = between_sims.mean()

        results.append({
            "emoji": emoji_char,
            "n_samples": len(idxs),
            "within_mean": round(float(within_mean), 4),
            "between_mean": round(float(between_mean), 4),
            "delta": round(float(within_mean - between_mean), 4),
        })
    return pd.DataFrame(results).sort_values("delta", ascending=False)


def compute_sarcasm_rates(df, embeddings, label_col="sentiment_label",
                          min_samples=MIN_SAMPLES):
    valid = df["primary_emoji"].value_counts()
    valid = valid[valid >= min_samples].index
    rows = []
    for emoji_char in valid:
        subset = df[df["primary_emoji"] == emoji_char]
        total = len(subset)
        sarc = (subset[label_col] == 1).sum()
        sarc_rate = sarc / total

        sarc_idxs = subset[subset[label_col] == 1].index.tolist()
        nonsc_idxs = subset[subset[label_col] == 0].index.tolist()
        centroid_sim = None
        if len(sarc_idxs) >= 2 and len(nonsc_idxs) >= 2:
            c_s = embeddings[sarc_idxs].mean(axis=0)
            c_n = embeddings[nonsc_idxs].mean(axis=0)
            centroid_sim = float(
                cosine_similarity(c_s.reshape(1, -1), c_n.reshape(1, -1))[0][0]
            )
        rows.append({
            "emoji": emoji_char,
            "n_total": total,
            "sarcasm_rate": round(sarc_rate, 3),
            "dominant_label": "sarcastic" if sarc_rate >= 0.5 else "non-sarcastic",
            "centroid_sim": round(centroid_sim, 4) if centroid_sim else None,
        })
    return pd.DataFrame(rows).sort_values("sarcasm_rate", ascending=False)


def compute_gmm_clusters(df, embeddings, min_samples=MIN_SAMPLES,
                         max_k=5, save_path=None):
    """Fit GMM k=1..max_k per emoji, select by BIC."""
    df = df.head(len(embeddings)).reset_index(drop=True)
    valid = df["primary_emoji"].value_counts()
    valid = valid[valid >= min_samples].index
    rows = []
    for emoji_char in tqdm(valid, desc="GMM"):
        idxs = df[df["primary_emoji"] == emoji_char].index.tolist()
        embs = embeddings[idxs]
        if len(idxs) < max_k + 1:
            rows.append({"emoji": emoji_char, "n_samples": len(idxs),
                         "optimal_k": 1, "bic_1": None, "best_bic": None})
            continue
        bics = {}
        for k in range(1, max_k + 1):
            gmm = GaussianMixture(n_components=k, random_state=42,
                                  covariance_type="diag", max_iter=100)
            gmm.fit(embs)
            bics[k] = gmm.bic(embs)
        best_k = min(bics, key=bics.get)
        rows.append({"emoji": emoji_char, "n_samples": len(idxs),
                     "optimal_k": best_k, "bic_1": round(bics[1], 1),
                     "best_bic": round(bics[best_k], 1)})
    result = pd.DataFrame(rows)
    if save_path:
        result.to_csv(save_path, index=False)
    return result


def export_centroid_distances(df, embeddings, label_col="sentiment_label",
                              min_samples=MIN_SAMPLES, save_path=None):
    """Cosine distance between sarcastic and non-sarcastic centroids per emoji."""
    df = df.head(len(embeddings)).reset_index(drop=True)
    valid = df["primary_emoji"].value_counts()
    valid = valid[valid >= min_samples].index
    rows = []
    for emoji_char in valid:
        subset = df[df["primary_emoji"] == emoji_char]
        sarc_idxs = subset[subset[label_col] == 1].index.tolist()
        nonsc_idxs = subset[subset[label_col] == 0].index.tolist()
        if len(sarc_idxs) < 2 or len(nonsc_idxs) < 2:
            rows.append({"emoji": emoji_char, "n_sarc": len(sarc_idxs),
                         "n_nonsc": len(nonsc_idxs), "centroid_cosine_dist": None})
            continue
        c_s = embeddings[sarc_idxs].mean(axis=0, keepdims=True)
        c_n = embeddings[nonsc_idxs].mean(axis=0, keepdims=True)
        dist = float(cosine_distances(c_s, c_n)[0][0])
        rows.append({"emoji": emoji_char, "n_sarc": len(sarc_idxs),
                     "n_nonsc": len(nonsc_idxs),
                     "centroid_cosine_dist": round(dist, 6)})
    result = pd.DataFrame(rows).sort_values("centroid_cosine_dist", ascending=False)
    if save_path:
        result.to_csv(save_path, index=False)
    return result


def load_precomputed(parquet_path, embeddings_path, stability_path):
    df = pd.read_parquet(parquet_path)
    embeddings = np.load(embeddings_path)
    stability = pd.read_csv(stability_path)
    return {"df": df, "embeddings": embeddings, "stability": stability}
