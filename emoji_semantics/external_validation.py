"""
External validation of stability delta against three independent emoji resources:

  1. Emoji-Dis (Ferre et al. 2025, Nature Sci Data)
     - 112 emojis rated across 13 discrete emotions
     - Compute emotion entropy per emoji from mean ratings
     - Hypothesis: stable emojis have HIGHER emotion entropy
       (DIRECTLY confirms semantic stability != affective consistency)

  2. EmojiNet (Wijeratne et al. 2017, Kaggle)
     - 2,389 emojis with WordNet/BabelNet sense inventories
     - Compute number of distinct senses per emoji
     - Hypothesis: stable emojis have FEWER senses (sanity check on the metric)

  3. Context-Free Ambiguity (Czestochowska et al. 2022, EPFL)
     - 1,289 emojis x 30 annotators each, one-word descriptions
     - Compute description entropy per emoji (Shannon over word distribution)
     - Hypothesis: stable emojis have LOWER description entropy
       (independent ambiguity benchmark)

Run: python emoji_semantics/external_validation.py
"""
import gzip
import json
import pathlib
import numpy as np
import pandas as pd
from collections import Counter
from scipy.stats import mannwhitneyu, spearmanr, kendalltau

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "emoji_semantics" / "data"
SRC = ROOT / "sources"
OUT = DATA / "external_validation_results.json"

EMOJI_DIS = SRC / "emojis_discrete_emotions_database.xlsx"
EMOJI_NET = SRC / "archive" / "emojis.json"
CTX_AMBIG = SRC / "emoji_annotations.csv.gz"
STAB_PATH = DATA / "emoji_stability.csv"

EMOTIONS = [
    "awe", "happiness", "relief", "anxiety", "disgust", "amusement",
    "excitement", "anger", "fear", "pleasure", "contentment",
    "serenity", "sadness",
]
STRONG_EMOTION_RAW_THRESHOLDS = [2.0, 2.5, 3.0, 3.5]


def shannon(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    p = p / p.sum() if p.sum() > 0 else p
    return float(-(p * np.log2(p)).sum()) if len(p) > 0 else 0.0


def report(label, x, y, hypothesis, n_label="emojis"):
    rho, p = spearmanr(x, y)
    tau, tau_p = kendalltau(x, y)
    print(f"\n--- {label} ---")
    print(f"  n = {len(x)} {n_label}")
    print(f"  Hypothesis: {hypothesis}")
    print(f"  Spearman rho = {rho:+.4f}  (p = {p:.4e})")
    print(f"  Kendall  tau = {tau:+.4f}  (p = {tau_p:.4e})")
    return {
        "n": int(len(x)),
        "spearman_rho": round(float(rho), 4),
        "spearman_p": round(float(p), 6),
        "kendall_tau": round(float(tau), 4),
        "kendall_p": round(float(tau_p), 6),
        "hypothesis": hypothesis,
    }


# === Build per-emoji external scores ===

def emoji_dis_emotion_entropy():
    """Emotion entropy per emoji from mean ratings across 13 emotions."""
    df = pd.read_excel(EMOJI_DIS)
    out = {}
    for _, r in df.iterrows():
        raw_ratings = np.array([r[e] for e in EMOTIONS], dtype=float)
        # ratings are 1-5 Likert means; subtract baseline 1 so they
        # represent additive emotion mass before normalisation
        ratings = np.maximum(raw_ratings - 1, 0)
        if ratings.sum() <= 0:
            continue
        emoji = r["emoji"]
        row = {
            "emotion_entropy": shannon(ratings),
            "n_strong_emotions": int((raw_ratings >= 2.5).sum()),
        }
        for threshold in STRONG_EMOTION_RAW_THRESHOLDS:
            key = f"n_strong_likert_ge_{str(threshold).replace('.', '_')}"
            row[key] = int((raw_ratings >= threshold).sum())
        out[emoji] = row
    return out


def emojinet_sense_count():
    """Distinct senses per emoji from EmojiNet inventory."""
    with open(EMOJI_NET, encoding="utf-8") as f:
        data = json.load(f)
    out = {}
    for entry in data:
        unicode_field = entry.get("unicode", "")
        # convert "U+1F602" -> emoji char
        try:
            cps = unicode_field.replace("U+", "").split()
            emoji = "".join(chr(int(cp, 16)) for cp in cps if cp)
        except (ValueError, TypeError):
            continue
        senses = entry.get("senses", {})
        sense_ids = set()
        if isinstance(senses, dict):
            for sense_list in senses.values():
                if not isinstance(sense_list, list):
                    continue
                for item in sense_list:
                    if isinstance(item, dict):
                        sense_ids.update(str(k) for k in item.keys())
                    elif item:
                        sense_ids.add(str(item))
        out[emoji] = {
            "n_senses": len(sense_ids),
            "n_keywords": len(set(entry.get("keywords", []))),
        }
    return out


def emoji_dis_sensitivity(matched):
    results = {}
    for threshold in STRONG_EMOTION_RAW_THRESHOLDS:
        col = f"n_strong_likert_ge_{str(threshold).replace('.', '_')}"
        results[f"likert_ge_{threshold:.1f}"] = report(
            f"delta vs n_strong_emotions (Likert >= {threshold:.1f})",
            matched["delta"], matched[col],
            "Stable emojis evoke MORE strong emotions (rho > 0)",
        )
    return results


def emoji_dis_match_bias(stab, matched):
    matched_emojis = set(matched["emoji"])
    matched_rows = stab[stab["emoji"].isin(matched_emojis)]
    unmatched_rows = stab[~stab["emoji"].isin(matched_emojis)]
    result = {
        "n_matched": int(len(matched_rows)),
        "n_unmatched": int(len(unmatched_rows)),
        "delta_mean_matched": round(float(matched_rows["delta"].mean()), 4),
        "delta_mean_unmatched": round(float(unmatched_rows["delta"].mean()), 4),
        "n_samples_median_matched": round(float(matched_rows["n_samples"].median()), 2),
        "n_samples_median_unmatched": round(float(unmatched_rows["n_samples"].median()), 2),
    }
    if len(matched_rows) > 0 and len(unmatched_rows) > 0:
        result["delta_mannwhitney_p"] = round(float(mannwhitneyu(
            matched_rows["delta"], unmatched_rows["delta"], alternative="two-sided"
        ).pvalue), 6)
        result["n_samples_mannwhitney_p"] = round(float(mannwhitneyu(
            matched_rows["n_samples"], unmatched_rows["n_samples"], alternative="two-sided"
        ).pvalue), 6)
    return result


def context_free_entropy():
    """Description entropy per emoji from crowdsourced one-word labels."""
    with gzip.open(CTX_AMBIG, "rt", encoding="utf-8") as f:
        df = pd.read_csv(f)
    out = {}
    for emoji, grp in df.groupby("emoji"):
        words = grp["word"].dropna().str.lower().str.strip().tolist()
        if not words:
            continue
        counts = Counter(words)
        probs = np.array(list(counts.values()), dtype=float)
        out[emoji] = {
            "desc_entropy": shannon(probs),
            "n_unique_words": len(counts),
            "n_annotators": len(words),
        }
    return out


# === Run validation ===

def main():
    stab = pd.read_csv(STAB_PATH)
    print(f"Loaded stability table: {len(stab)} emojis")

    results = {"datasets": {}}

    # --- 1. Emoji-Dis ---
    print("\n" + "=" * 70)
    print("Dataset 1: Emoji-Dis (13 emotions, 112 emojis, Ferre et al. 2025)")
    print("=" * 70)
    emo_dis = emoji_dis_emotion_entropy()
    print(f"  Built emotion entropy for {len(emo_dis)} emojis")
    rows = []
    for _, r in stab.iterrows():
        if r["emoji"] in emo_dis:
            d = emo_dis[r["emoji"]]
            rows.append({
                "emoji": r["emoji"],
                "delta": r["delta"],
                "n_samples": r["n_samples"],
                "emotion_entropy": d["emotion_entropy"],
                "n_strong_emotions": d["n_strong_emotions"],
                **{
                    f"n_strong_likert_ge_{str(t).replace('.', '_')}":
                    d[f"n_strong_likert_ge_{str(t).replace('.', '_')}"]
                    for t in STRONG_EMOTION_RAW_THRESHOLDS
                },
            })
    matched = pd.DataFrame(rows)
    print(f"  Matched with our 62-emoji set: {len(matched)} emojis")
    if len(matched) >= 5:
        results["datasets"]["emoji_dis"] = {
            "n_matched": len(matched),
            "tests": {
                "delta_vs_emotion_entropy": report(
                    "delta vs emotion entropy",
                    matched["delta"], matched["emotion_entropy"],
                    "Stable emojis spread across MORE emotions (rho > 0)",
                ),
                "delta_vs_n_strong_emotions": report(
                    "delta vs n_strong_emotions",
                    matched["delta"], matched["n_strong_emotions"],
                    "Stable emojis evoke MORE strong emotions (rho > 0)",
                ),
                "threshold_sensitivity": emoji_dis_sensitivity(matched),
            },
            "match_bias": emoji_dis_match_bias(stab, matched),
        }
        matched.to_csv(DATA / "external_emoji_dis_matched.csv", index=False)
        print(f"  Saved: external_emoji_dis_matched.csv")

    # --- 2. EmojiNet ---
    print("\n" + "=" * 70)
    print("Dataset 2: EmojiNet (sense counts, Wijeratne et al. 2017)")
    print("=" * 70)
    en = emojinet_sense_count()
    print(f"  Built sense counts for {len(en)} emojis")
    rows = []
    for _, r in stab.iterrows():
        if r["emoji"] in en:
            d = en[r["emoji"]]
            rows.append({
                "emoji": r["emoji"],
                "delta": r["delta"],
                "n_senses": d["n_senses"],
                "n_keywords": d["n_keywords"],
            })
    matched = pd.DataFrame(rows)
    print(f"  Matched: {len(matched)} emojis")
    if len(matched) >= 5:
        results["datasets"]["emojinet"] = {
            "n_matched": len(matched),
            "tests": {
                "delta_vs_n_senses": report(
                    "delta vs n_senses",
                    matched["delta"], matched["n_senses"],
                    "Stable emojis have FEWER senses (rho < 0) [sanity check]",
                ),
                "delta_vs_n_keywords": report(
                    "delta vs n_keywords",
                    matched["delta"], matched["n_keywords"],
                    "Stable emojis have FEWER keywords (rho < 0) [sanity check]",
                ),
            },
        }
        matched.to_csv(DATA / "external_emojinet_matched.csv", index=False)
        print(f"  Saved: external_emojinet_matched.csv")

    # --- 3. Context-Free Ambiguity ---
    print("\n" + "=" * 70)
    print("Dataset 3: Context-Free Ambiguity (Czestochowska et al. 2022)")
    print("=" * 70)
    cf = context_free_entropy()
    print(f"  Built description entropy for {len(cf)} emojis")
    rows = []
    for _, r in stab.iterrows():
        if r["emoji"] in cf:
            d = cf[r["emoji"]]
            rows.append({
                "emoji": r["emoji"],
                "delta": r["delta"],
                "desc_entropy": d["desc_entropy"],
                "n_unique_words": d["n_unique_words"],
                "n_annotators": d["n_annotators"],
            })
    matched = pd.DataFrame(rows)
    print(f"  Matched: {len(matched)} emojis")
    if len(matched) >= 5:
        results["datasets"]["context_free_ambiguity"] = {
            "n_matched": len(matched),
            "tests": {
                "delta_vs_desc_entropy": report(
                    "delta vs description entropy",
                    matched["delta"], matched["desc_entropy"],
                    "Stable emojis have LOWER description entropy (rho < 0) [semantic sanity]",
                ),
                "delta_vs_n_unique_words": report(
                    "delta vs n_unique_words",
                    matched["delta"], matched["n_unique_words"],
                    "Stable emojis have FEWER unique descriptions (rho < 0)",
                ),
            },
        }
        matched.to_csv(DATA / "external_context_free_matched.csv", index=False)
        print(f"  Saved: external_context_free_matched.csv")

    # --- Summary ---
    print("\n" + "=" * 70)
    print("EXTERNAL VALIDATION SUMMARY")
    print("=" * 70)
    print("\nThe central claim is:")
    print("  Semantic stability != affective consistency")
    print("\nKey predictions:")
    print("  Emoji-Dis:    delta vs emotion entropy should be POSITIVE (confirms claim)")
    print("  EmojiNet:     delta vs sense count should be NEGATIVE (semantic sanity)")
    print("  Context-Free: delta vs desc entropy should be NEGATIVE (semantic sanity)")
    print()
    for ds_name, ds in results["datasets"].items():
        print(f"\n{ds_name} (n={ds['n_matched']}):")
        for test_key, t in ds["tests"].items():
            if "spearman_p" not in t:
                continue
            sig = "***" if t["spearman_p"] < 0.001 else "**" if t["spearman_p"] < 0.01 else "*" if t["spearman_p"] < 0.05 else "ns"
            print(f"  {test_key}: rho={t['spearman_rho']:+.3f}  p={t['spearman_p']:.3e}  [{sig}]")
        if "threshold_sensitivity" in ds["tests"]:
            print("  threshold_sensitivity:")
            for test_key, t in ds["tests"]["threshold_sensitivity"].items():
                sig = "***" if t["spearman_p"] < 0.001 else "**" if t["spearman_p"] < 0.01 else "*" if t["spearman_p"] < 0.05 else "ns"
                print(f"    {test_key}: rho={t['spearman_rho']:+.3f}  p={t['spearman_p']:.3e}  [{sig}]")

    with open(OUT, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
