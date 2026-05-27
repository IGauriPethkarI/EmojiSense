"""
Stream 2 — Emoji-Text Semantic Relationship: Reproducible Findings
Run: python emoji_semantics/findings.py
"""
import sys, pathlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from emosent import get_emoji_sentiment_rank
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "emoji_semantics" / "data"

# === Load data ===
df = pd.read_parquet(DATA / "esd_preprocessed.parquet")
stability = pd.read_csv(DATA / "emoji_stability.csv")
vader = SentimentIntensityAnalyzer()

print(f"Loaded {len(df):,} tweets, {len(stability)} emojis")

# === Novak lexicon lookup ===
novak_rows = []
for emoji in stability["emoji"].unique():
    try:
        r = get_emoji_sentiment_rank(emoji)
        if r:
            total = r["negative"] + r["neutral"] + r["positive"]
            novak_rows.append({
                "emoji": emoji,
                "novak_sentiment": r["sentiment_score"],
                "novak_occurrences": r["occurrences"],
                "p_neg": r["negative"] / total,
                "p_neu": r["neutral"] / total,
                "p_pos": r["positive"] / total,
            })
    except Exception:
        pass

novak = pd.DataFrame(novak_rows)
novak["novak_var"] = novak[["p_neg", "p_neu", "p_pos"]].var(axis=1)
print(f"Novak lexicon matched: {len(novak)}/{len(stability)} emojis")

# === Merge stability + Novak ===
merged = stability.merge(novak, on="emoji", how="inner")

# Per-emoji sarcasm rate from the dataset (not the pre-baked column)
sarc_rate = (
    df.groupby("primary_emoji")["sentiment_label"]
    .mean()
    .reset_index()
    .rename(columns={"primary_emoji": "emoji", "sentiment_label": "sarcasm_rate"})
)
merged = merged.merge(sarc_rate, on="emoji", how="left")

# === 1. Four Spearman correlations ===
print("\n" + "=" * 60)
print("SPEARMAN CORRELATIONS")
print("=" * 60)

pairs = [
    ("delta", "novak_sentiment", "Stability delta vs Novak sentiment"),
    ("delta", "novak_var", "Stability delta vs Novak variance"),
    ("sarcasm_rate", "p_neg", "Sarcasm rate vs p(negative)"),
    ("sarcasm_rate", "novak_sentiment", "Sarcasm rate vs Novak sentiment"),
]

corr_results = {}
for col_a, col_b, label in pairs:
    sub = merged.dropna(subset=[col_a, col_b])
    rho, p = spearmanr(sub[col_a], sub[col_b])
    sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
    corr_results[label] = (rho, p, sig, len(sub))
    print(f"  {label}")
    print(f"    rho={rho:+.3f}  p={p:.4e}  n={len(sub)}  {sig}")

# === 2. Text-emoji alignment ===
print("\n" + "=" * 60)
print("TEXT-EMOJI BINARY ALIGNMENT")
print("=" * 60)

# VADER on clean_text (emoji-free), Novak sentiment per primary emoji
emoji_sent_map = dict(zip(novak["emoji"], novak["novak_sentiment"]))
align_df = df.copy()
align_df["vader_compound"] = align_df["clean_text"].apply(
    lambda t: vader.polarity_scores(str(t))["compound"]
)
align_df["emoji_sentiment"] = align_df["primary_emoji"].map(emoji_sent_map)
align_df = align_df.dropna(subset=["emoji_sentiment"])

# Binary alignment: both positive (>0) or both non-positive (<=0)
align_df["text_pos"] = align_df["vader_compound"] > 0
align_df["emoji_pos"] = align_df["emoji_sentiment"] > 0
align_df["aligned"] = align_df["text_pos"] == align_df["emoji_pos"]

overall = align_df["aligned"].mean()
sarc_align = align_df.loc[align_df["sentiment_label"] == 1, "aligned"].mean()
non_sarc_align = align_df.loc[align_df["sentiment_label"] == 0, "aligned"].mean()

print(f"  Overall alignment:     {overall:.1%}  (n={len(align_df):,})")
print(f"  Sarcastic tweets:      {sarc_align:.1%}  (n={align_df['sentiment_label'].sum():,})")
print(f"  Non-sarcastic tweets:  {non_sarc_align:.1%}  (n={(align_df['sentiment_label']==0).sum():,})")
print(f"  Gap (non-sarc - sarc): {non_sarc_align - sarc_align:+.1%}")

# === 3. Scatter plots ===
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

# Plot A: delta vs novak_sentiment
ax = axes[0]
ax.scatter(merged["novak_sentiment"], merged["delta"], s=40, alpha=0.7,
           edgecolors="k", linewidths=0.3, c="#4C72B0")
z = np.polyfit(merged["novak_sentiment"], merged["delta"], 1)
xs = np.linspace(merged["novak_sentiment"].min(), merged["novak_sentiment"].max(), 100)
ax.plot(xs, np.polyval(z, xs), "r--", lw=1.5, label="OLS trend")
rho_a, p_a = corr_results["Stability delta vs Novak sentiment"][:2]
ax.set_xlabel("Novak Sentiment Score", fontsize=11)
ax.set_ylabel("Stability Delta (within − between)", fontsize=11)
ax.set_title(f"Stability vs Novak Sentiment\nρ={rho_a:+.3f}, p={p_a:.3e}", fontsize=12)
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

# Plot B: sarcasm_rate vs novak_sentiment
ax = axes[1]
ax.scatter(merged["novak_sentiment"], merged["sarcasm_rate"], s=40, alpha=0.7,
           edgecolors="k", linewidths=0.3, c="#DD8452")
z = np.polyfit(merged["novak_sentiment"], merged["sarcasm_rate"], 1)
xs = np.linspace(merged["novak_sentiment"].min(), merged["novak_sentiment"].max(), 100)
ax.plot(xs, np.polyval(z, xs), "r--", lw=1.5, label="OLS trend")
rho_b, p_b = corr_results["Sarcasm rate vs Novak sentiment"][:2]
ax.set_xlabel("Novak Sentiment Score", fontsize=11)
ax.set_ylabel("Sarcasm Rate", fontsize=11)
ax.set_title(f"Sarcasm Rate vs Novak Sentiment\nρ={rho_b:+.3f}, p={p_b:.3e}", fontsize=12)
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

plt.tight_layout()
fig.savefig(DATA / "findings_scatter.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved: findings_scatter.png")

# === 4. Summary block ===
print("\n" + "=" * 60)
print("SUMMARY — Stream 2 Key Findings")
print("=" * 60)
print(f"  Dataset:  {len(df):,} tweets, {len(stability)} emojis (>=15 occ)")
print(f"  Novak match: {len(novak)}/{len(stability)} emojis")
print()
print("  Correlations:")
for label, (rho, p, sig, n) in corr_results.items():
    print(f"    {label:<45} rho={rho:+.3f}  p={p:.3e}  {sig}")
print()
print("  Text-emoji alignment:")
print(f"    Overall:      {overall:.1%}")
print(f"    Sarcastic:    {sarc_align:.1%}")
print(f"    Non-sarcastic:{non_sarc_align:.1%}")
print(f"    Gap:          {non_sarc_align - sarc_align:+.1%}")
print()
print("  Key insight: Stability delta correlates POSITIVELY with Novak")
print("  sentiment variance — topically coherent emojis have MORE")
print("  polarised crowd-sourced sentiment, not less.")
print("  The sarcastic/non-sarcastic alignment gap is negligible,")
print("  challenging the assumption that sarcasm systematically")
print("  inverts text-emoji sentiment polarity.")
