"""
Master script: produces every number, table, and figure the conference paper
will cite. Run this once and all paper assets land in emoji_semantics/data/.

Outputs:
  - paper_results.json (every number the paper references)
  - paper_results.md   (human-readable summary)
  - findings_scatter.png        (Novak correlations)
  - validation_jackknife.png    (LOO robustness)
  - paper_summary_table.csv     (main results table)

Run: python emoji_semantics/paper_results.py
"""
import gzip
import json
import pathlib
from collections import Counter

import numpy as np
import pandas as pd
from emosent import get_emoji_sentiment_rank
from scipy.stats import kendalltau, mannwhitneyu, norm, spearmanr
from statsmodels.stats.multitest import multipletests
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "emoji_semantics" / "data"
SRC = ROOT / "sources"

PARQUET = DATA / "esd_preprocessed.parquet"
STAB_PATH = DATA / "emoji_stability.csv"
EMOJI_DIS = SRC / "emojis_discrete_emotions_database.xlsx"
EMOJI_NET = SRC / "archive" / "emojis.json"
CTX_AMBIG = SRC / "emoji_annotations.csv.gz"

OUT_JSON = DATA / "paper_results.json"
OUT_MD = DATA / "paper_results.md"
OUT_TABLE = DATA / "paper_summary_table.csv"
SCATTER_PNG = DATA / "findings_scatter.png"
JACKKNIFE_PNG = DATA / "validation_jackknife.png"

EMOTIONS = [
    "awe", "happiness", "relief", "anxiety", "disgust", "amusement",
    "excitement", "anger", "fear", "pleasure", "contentment",
    "serenity", "sadness",
]
N_BOOT, N_PERM = 10_000, 10_000
RNG = np.random.default_rng(42)
STRONG_EMOTION_RAW_THRESHOLDS = [2.0, 2.5, 3.0, 3.5]


# === Statistical helpers ===

def shannon(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    if p.sum() <= 0:
        return 0.0
    p = p / p.sum()
    return float(-(p * np.log2(p)).sum())


def bootstrap_ci(x, y, n_boot=N_BOOT):
    n = len(x)
    rhos = np.empty(n_boot)
    for i in range(n_boot):
        idx = RNG.integers(0, n, size=n)
        rhos[i] = spearmanr(x[idx], y[idx])[0]
    return float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5))


def bca_bootstrap_ci(x, y, n_boot=N_BOOT, alpha=0.05, seed=42):
    """BCa interval for Spearman rho. Falls back to percentile if BCa degenerates."""
    x, y = np.asarray(x), np.asarray(y)
    n = len(x)
    rng = np.random.default_rng(seed)
    obs = spearmanr(x, y)[0]
    boot = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot[i] = spearmanr(x[idx], y[idx])[0]
    boot = boot[np.isfinite(boot)]
    if len(boot) == 0:
        return float("nan"), float("nan")

    # bias correction z0 from proportion of bootstrap < observed
    prop_less = np.clip((boot < obs).mean(), 1 / (2 * len(boot)), 1 - 1 / (2 * len(boot)))
    z0 = norm.ppf(prop_less)

    # acceleration via jackknife skewness
    jk = jackknife(x, y)
    diffs = jk.mean() - jk
    accel_denom = 6 * (np.sum(diffs ** 2) ** 1.5)
    accel = np.sum(diffs ** 3) / accel_denom if accel_denom > 0 else 0.0

    adjusted = []
    for pct in (alpha / 2, 1 - alpha / 2):
        z = norm.ppf(pct)
        d = 1 - accel * (z0 + z)
        if d == 0:
            return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
        adjusted.append(norm.cdf(z0 + (z0 + z) / d))
    adjusted = np.clip(adjusted, 0, 1)
    return float(np.quantile(boot, adjusted[0])), float(np.quantile(boot, adjusted[1]))


def permutation_test(x, y, n_perm=N_PERM):
    obs = spearmanr(x, y)[0]
    y_arr = np.asarray(y)
    null = np.empty(n_perm)
    for i in range(n_perm):
        null[i] = spearmanr(x, RNG.permutation(y_arr))[0]
    return float(obs), float((np.abs(null) >= np.abs(obs)).mean())


def jackknife(x, y):
    rhos = np.empty(len(x))
    idx = np.arange(len(x))
    for i in idx:
        keep = np.delete(idx, i)
        rhos[i] = spearmanr(x[keep], y[keep])[0]
    return rhos


def partial_spearman(x, y, z):
    """Spearman of x,y with rank-residuals on z."""
    from scipy.stats import rankdata
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    design = np.vstack([np.ones_like(rz), rz]).T
    bx, _, _, _ = np.linalg.lstsq(design, rx, rcond=None)
    by, _, _, _ = np.linalg.lstsq(design, ry, rcond=None)
    rho, p = spearmanr(rx - design @ bx, ry - design @ by)
    return float(rho), float(p)


# === Per-emoji external tables ===

def build_novak_table(stability):
    rows = []
    for emoji in stability["emoji"].unique():
        try:
            r = get_emoji_sentiment_rank(emoji)
        except Exception:
            r = None
        if not r:
            continue
        total = r["negative"] + r["neutral"] + r["positive"]
        rows.append({
            "emoji": emoji,
            "novak_sentiment": r["sentiment_score"],
            "novak_occurrences": r["occurrences"],
            "p_neg": r["negative"] / total,
            "p_neu": r["neutral"] / total,
            "p_pos": r["positive"] / total,
        })
    novak = pd.DataFrame(rows)
    novak["novak_var"] = novak[["p_neg", "p_neu", "p_pos"]].var(axis=1)
    return novak


def build_emoji_dis_table():
    df = pd.read_excel(EMOJI_DIS)
    rows = []
    for _, r in df.iterrows():
        raw = np.array([r[e] for e in EMOTIONS], dtype=float)
        baseline_subtracted = np.maximum(raw - 1, 0)
        if baseline_subtracted.sum() <= 0:
            continue
        row = {
            "emoji": r["emoji"],
            "emotion_entropy": shannon(baseline_subtracted),
            "n_strong_emotions": int((raw >= 2.5).sum()),
        }
        for t in STRONG_EMOTION_RAW_THRESHOLDS:
            row[f"n_strong_likert_ge_{str(t).replace('.', '_')}"] = int((raw >= t).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def build_emojinet_table():
    with open(EMOJI_NET, encoding="utf-8") as f:
        data = json.load(f)
    rows = []
    for entry in data:
        # decode "U+1F602 U+FE0F" -> emoji char(s)
        try:
            cps = entry.get("unicode", "").replace("U+", "").split()
            emoji = "".join(chr(int(cp, 16)) for cp in cps if cp)
        except (ValueError, TypeError):
            continue
        sense_ids = set()
        senses = entry.get("senses", {})
        if isinstance(senses, dict):
            for sense_list in senses.values():
                if not isinstance(sense_list, list):
                    continue
                for item in sense_list:
                    if isinstance(item, dict):
                        sense_ids.update(str(k) for k in item.keys())
                    elif item:
                        sense_ids.add(str(item))
        rows.append({
            "emoji": emoji,
            "n_senses": len(sense_ids),
            "n_keywords": len(set(entry.get("keywords", []))),
        })
    return pd.DataFrame(rows)


def build_context_free_table():
    with gzip.open(CTX_AMBIG, "rt", encoding="utf-8") as f:
        df = pd.read_csv(f)
    rows = []
    for emoji, grp in df.groupby("emoji"):
        words = grp["word"].dropna().str.lower().str.strip().tolist()
        if not words:
            continue
        counts = Counter(words)
        rows.append({
            "emoji": emoji,
            "desc_entropy": shannon(np.array(list(counts.values()))),
            "n_unique_words": len(counts),
            "n_annotators": len(words),
        })
    return pd.DataFrame(rows)


# === Statistical battery for one (x, y) pair ===

def full_test(label, x, y, freq=None):
    x, y = np.asarray(x), np.asarray(y)
    rho, p_asym = spearmanr(x, y)
    tau, tau_p = kendalltau(x, y)
    ci_lo, ci_hi = bootstrap_ci(x, y)
    bca_lo, bca_hi = bca_bootstrap_ci(x, y)
    _, p_perm = permutation_test(x, y)
    jk = jackknife(x, y)

    record = {
        "label": label,
        "n": int(len(x)),
        "spearman_rho": round(float(rho), 4),
        "spearman_p": round(float(p_asym), 6),
        "permutation_p": round(p_perm, 6),
        "ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
        "bca_ci_95": [round(bca_lo, 4), round(bca_hi, 4)],
        "kendall_tau": round(float(tau), 4),
        "kendall_p": round(float(tau_p), 6),
        "jackknife_range": [round(float(jk.min()), 4), round(float(jk.max()), 4)],
    }
    if freq is not None:
        prho, pp = partial_spearman(x, y, np.asarray(freq))
        record["partial_rho_freq"] = round(prho, 4)
        record["partial_p_freq"] = round(pp, 6)
    return record


def emoji_dis_sensitivity(stab, ext):
    merged = stab.merge(ext, on="emoji")
    rows = []
    for t in STRONG_EMOTION_RAW_THRESHOLDS:
        col = f"n_strong_likert_ge_{str(t).replace('.', '_')}"
        rho, p = spearmanr(merged["delta"], merged[col])
        rows.append({
            "raw_likert_threshold": t,
            "baseline_subtracted_threshold": round(t - 1.0, 1),
            "spearman_rho": round(float(rho), 4),
            "spearman_p": round(float(p), 6),
            "n": int(len(merged)),
        })
    return rows


def emoji_dis_match_bias(stab, ext):
    matched_emojis = set(ext["emoji"])
    matched = stab[stab["emoji"].isin(matched_emojis)]
    unmatched = stab[~stab["emoji"].isin(matched_emojis)]
    out = {
        "n_matched": int(len(matched)),
        "n_unmatched": int(len(unmatched)),
        "delta_mean_matched": round(float(matched["delta"].mean()), 4),
        "delta_mean_unmatched": round(float(unmatched["delta"].mean()), 4),
        "n_samples_median_matched": round(float(matched["n_samples"].median()), 2),
        "n_samples_median_unmatched": round(float(unmatched["n_samples"].median()), 2),
    }
    if len(matched) and len(unmatched):
        out["delta_mannwhitney_p"] = round(float(mannwhitneyu(
            matched["delta"], unmatched["delta"], alternative="two-sided"
        ).pvalue), 6)
        out["n_samples_mannwhitney_p"] = round(float(mannwhitneyu(
            matched["n_samples"], unmatched["n_samples"], alternative="two-sided"
        ).pvalue), 6)
    return out


def savefig_robust(fig, path, **kwargs):
    """Save to path; if locked, try a fallback name. Never crash the run."""
    try:
        fig.savefig(path, **kwargs)
        return str(path)
    except OSError as exc:
        fallback = path.with_name(f"{path.stem}.generated{path.suffix}")
        try:
            fig.savefig(fallback, **kwargs)
            print(f"  WARNING: {path.name} not writable ({exc}); saved {fallback.name} instead")
            return str(fallback)
        except OSError as fallback_exc:
            print(f"  WARNING: plot not saved ({path.name}: {exc}; fallback: {fallback_exc})")
            return None


# === Polarity alignment ===

def alignment_block(df, novak):
    vader = SentimentIntensityAnalyzer()
    sent_map = dict(zip(novak["emoji"], novak["novak_sentiment"]))
    a = df.copy()
    a["vader_compound"] = a["clean_text"].apply(
        lambda t: vader.polarity_scores(str(t))["compound"]
    )
    a["emoji_sent"] = a["primary_emoji"].map(sent_map)
    a = a.dropna(subset=["emoji_sent"])
    a["aligned"] = (a["vader_compound"] > 0) == (a["emoji_sent"] > 0)
    return {
        "n": int(len(a)),
        "overall": round(float(a["aligned"].mean()), 4),
        "sarcastic": round(float(a.loc[a["sentiment_label"] == 1, "aligned"].mean()), 4),
        "non_sarcastic": round(float(a.loc[a["sentiment_label"] == 0, "aligned"].mean()), 4),
        "n_sarcastic": int((a["sentiment_label"] == 1).sum()),
        "n_non_sarcastic": int((a["sentiment_label"] == 0).sum()),
    }


# === Plots ===

def make_plots(merged, primary_test):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, ycol, label in zip(
        axes,
        ["novak_sentiment", "novak_var"],
        ["Novak sentiment score", "Novak sentiment variance"],
    ):
        x, y = merged["delta"], merged[ycol]
        ax.scatter(x, y, s=40, alpha=0.7, edgecolors="k", linewidths=0.3, c="#4C72B0")
        coef = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 100)
        ax.plot(xs, np.polyval(coef, xs), "r--", lw=1.5)
        rho, p = spearmanr(x, y)
        ax.set_xlabel("Stability delta")
        ax.set_ylabel(label)
        ax.set_title(f"rho = {rho:+.3f}, p = {p:.3e}")
        ax.grid(alpha=0.3)
    plt.tight_layout()
    savefig_robust(fig, SCATTER_PNG, dpi=140, bbox_inches="tight")
    plt.close(fig)

    sub = merged.dropna(subset=["delta", "novak_var"]).reset_index(drop=True)
    x = sub["delta"].to_numpy()
    y = sub["novak_var"].to_numpy()
    jk = jackknife(x, y)
    order = np.argsort(jk)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(range(len(jk)), jk[order], color="#4C72B0", edgecolor="k", linewidth=0.3)
    ax.axhline(
        primary_test["spearman_rho"], color="red", linestyle="--", linewidth=1,
        label=f"Full-sample rho = {primary_test['spearman_rho']:+.3f}",
    )
    ax.set_xticks(range(len(jk)))
    ax.set_xticklabels(sub["emoji"].iloc[order].tolist(), rotation=90, fontsize=7)
    ax.set_ylabel("Spearman rho with one emoji removed")
    ax.set_title("Leave-one-emoji-out jackknife: stability delta vs Novak variance")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    savefig_robust(fig, JACKKNIFE_PNG, dpi=140, bbox_inches="tight")
    plt.close(fig)


# === Markdown summary ===

def _sig(p, holm=False):
    """Star-rating for a p-value."""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def render_markdown(R):
    out = []
    out.append("# Paper Results - Auto-generated\n")
    out.append(f"Dataset: {R['dataset']['n_tweets']:,} tweets, "
               f"{R['dataset']['n_emojis']} emojis (>=15 occ)\n")
    out.append(f"Sarcasm rate: {R['dataset']['sarcasm_rate']:.1%}\n\n")

    out.append("## Stability Delta (62 emojis)\n")
    out.append(f"- Mean: {R['stability']['mean']:.4f}\n")
    out.append(f"- All positive: {R['stability']['all_positive']}\n")
    out.append(f"- Most stable: {R['stability']['top']}\n")
    out.append(f"- Most ambiguous: {R['stability']['bottom']}\n\n")

    out.append("## Novak (2015) Validation - n=59 matched\n")
    out.append("| Test | rho | Percentile CI | BCa CI | Perm p | Kendall tau | Partial rho (freq) | Holm p | Sig |\n")
    out.append("|---|---|---|---|---|---|---|---|---|\n")
    for t in R["novak_tests"]:
        out.append(
            f"| {t['label']} "
            f"| {t['spearman_rho']:+.3f} "
            f"| [{t['ci_95'][0]:+.3f}, {t['ci_95'][1]:+.3f}] "
            f"| [{t['bca_ci_95'][0]:+.3f}, {t['bca_ci_95'][1]:+.3f}] "
            f"| {t['permutation_p']:.3e} "
            f"| {t['kendall_tau']:+.3f} "
            f"| {t['partial_rho_freq']:+.3f} "
            f"| {t['p_holm']:.3e} "
            f"| {_sig(t['p_holm'])} |\n"
        )
    out.append("\n")

    out.append("## External Validation\n\n")
    for ds_name, ds in R["external"].items():
        out.append(f"### {ds_name} (n={ds['n_matched']})\n")
        for t in ds["tests"]:
            out.append(
                f"- {t['label']}: rho={t['spearman_rho']:+.3f}, "
                f"p={t['spearman_p']:.3e} [{_sig(t['spearman_p'])}]\n"
            )
        out.append("\n")

    if "emoji_dis_sensitivity" in R:
        out.append("## Emoji-Dis Threshold Sensitivity\n\n")
        out.append("| Raw Likert >= | Baseline-subtracted >= | rho | p | n |\n")
        out.append("|---|---|---|---|---|\n")
        for t in R["emoji_dis_sensitivity"]:
            out.append(
                f"| {t['raw_likert_threshold']:.1f} "
                f"| {t['baseline_subtracted_threshold']:.1f} "
                f"| {t['spearman_rho']:+.3f} "
                f"| {t['spearman_p']:.3e} "
                f"| {t['n']} |\n"
            )
        out.append("\n")

    if "emoji_dis_match_bias" in R:
        b = R["emoji_dis_match_bias"]
        out.append("## Emoji-Dis Match Bias Check\n")
        out.append(f"- Matched / unmatched: {b['n_matched']} / {b['n_unmatched']} emojis\n")
        out.append(
            f"- Mean delta: matched {b['delta_mean_matched']:+.4f}, "
            f"unmatched {b['delta_mean_unmatched']:+.4f}, "
            f"Mann-Whitney p={b.get('delta_mannwhitney_p', float('nan')):.3e}\n"
        )
        out.append(
            f"- Median n_samples: matched {b['n_samples_median_matched']:.1f}, "
            f"unmatched {b['n_samples_median_unmatched']:.1f}, "
            f"Mann-Whitney p={b.get('n_samples_mannwhitney_p', float('nan')):.3e}\n\n"
        )

    out.append("## Polarity Alignment\n")
    a = R["alignment"]
    out.append(f"- Overall: {a['overall']:.1%} (n={a['n']:,})\n")
    out.append(f"- Sarcastic: {a['sarcastic']:.1%} (n={a['n_sarcastic']:,})\n")
    out.append(f"- Non-sarcastic: {a['non_sarcastic']:.1%} (n={a['n_non_sarcastic']:,})\n")
    out.append(f"- Gap: {(a['non_sarcastic'] - a['sarcastic']) * 100:+.1f} pp\n")
    return "".join(out)


# === Main ===

def main():
    df = pd.read_parquet(PARQUET)
    stab = pd.read_csv(STAB_PATH)
    print(f"Loaded {len(df):,} tweets, {len(stab)} emojis")

    R = {
        "dataset": {
            "n_tweets": int(len(df)),
            "n_emojis": int(len(stab)),
            "sarcasm_rate": round(float(df["sentiment_label"].mean()), 4),
        },
        "stability": {
            "mean": round(float(stab["delta"].mean()), 4),
            "median": round(float(stab["delta"].median()), 4),
            "all_positive": bool((stab["delta"] >= 0).all()),
            "n_positive": int((stab["delta"] > 0).sum()),
            "top": stab.head(3)[["emoji", "delta"]].to_dict("records"),
            "bottom": stab.tail(3)[["emoji", "delta"]].to_dict("records"),
        },
    }

    # Step 1: Novak validation
    print("\n[1/4] Novak validation with full robustness battery...")
    novak = build_novak_table(stab)
    sarc_rate = (
        df.groupby("primary_emoji")["sentiment_label"].mean()
        .reset_index()
        .rename(columns={"primary_emoji": "emoji", "sentiment_label": "sarcasm_rate"})
    )
    merged = stab.merge(novak, on="emoji").merge(sarc_rate, on="emoji", how="left")

    pairs = [
        ("delta vs Novak sentiment", "delta", "novak_sentiment"),
        ("delta vs Novak variance (PRIMARY)", "delta", "novak_var"),
        ("sarcasm rate vs p(neg)", "sarcasm_rate", "p_neg"),
        ("sarcasm rate vs Novak sentiment", "sarcasm_rate", "novak_sentiment"),
    ]
    novak_tests = []
    for label, ca, cb in pairs:
        sub = merged.dropna(subset=[ca, cb])
        novak_tests.append(full_test(
            label,
            sub[ca].to_numpy(), sub[cb].to_numpy(),
            freq=sub["n_samples"].to_numpy(),
        ))

    _, p_holm, _, _ = multipletests(
        [t["spearman_p"] for t in novak_tests], alpha=0.05, method="holm",
    )
    for t, ph in zip(novak_tests, p_holm):
        t["p_holm"] = round(float(ph), 6)
        t["holm_significant"] = bool(ph < 0.05)
    R["novak_tests"] = novak_tests
    R["novak_n_matched"] = int(len(novak))

    # Step 2: external validation
    print("[2/4] External datasets (Emoji-Dis / EmojiNet / Context-Free)...")
    R["external"] = {}
    for name, builder, candidates in [
        ("emoji_dis", build_emoji_dis_table, [
            ("delta vs n_strong_emotions", "n_strong_emotions"),
            ("delta vs emotion_entropy", "emotion_entropy"),
        ]),
        ("emojinet", build_emojinet_table, [
            ("delta vs n_senses", "n_senses"),
            ("delta vs n_keywords", "n_keywords"),
        ]),
        ("context_free_ambiguity", build_context_free_table, [
            ("delta vs description_entropy", "desc_entropy"),
            ("delta vs n_unique_words", "n_unique_words"),
        ]),
    ]:
        ext = builder()
        m = stab.merge(ext, on="emoji")
        if len(m) < 5:
            continue
        tests = []
        for label, col in candidates:
            rho, p = spearmanr(m["delta"], m[col])
            tau, tau_p = kendalltau(m["delta"], m[col])
            tests.append({
                "label": label,
                "spearman_rho": round(float(rho), 4),
                "spearman_p": round(float(p), 6),
                "kendall_tau": round(float(tau), 4),
                "kendall_p": round(float(tau_p), 6),
            })
        R["external"][name] = {"n_matched": int(len(m)), "tests": tests}
        if name == "emoji_dis":
            R["emoji_dis_sensitivity"] = emoji_dis_sensitivity(stab, ext)
            R["emoji_dis_match_bias"] = emoji_dis_match_bias(stab, ext)

    # Step 3: polarity alignment
    print("[3/4] Polarity alignment...")
    R["alignment"] = alignment_block(df, novak)

    # Step 4: plots
    print("[4/4] Generating plots...")
    primary = next(t for t in novak_tests if "PRIMARY" in t["label"])
    make_plots(merged, primary)

    R["summary_table"] = {
        "primary_correlation": primary["spearman_rho"],
        "primary_p_holm": primary["p_holm"],
        "external_strongest": max(
            (t["spearman_rho"], t["label"], ds_name)
            for ds_name, ds in R["external"].items()
            for t in ds["tests"]
        ),
        "alignment_gap_pp": round(
            (R["alignment"]["non_sarcastic"] - R["alignment"]["sarcastic"]) * 100, 2
        ),
    }

    with open(OUT_JSON, "w") as f:
        json.dump(R, f, indent=2)
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write(render_markdown(R))

    summary_rows = [{
        "Source": "Novak 2015",
        "Test": "delta vs sentiment variance",
        "n": primary["n"],
        "rho": primary["spearman_rho"],
        "p": primary["p_holm"],
        "CI_low": primary["ci_95"][0],
        "CI_high": primary["ci_95"][1],
        "BCa_CI_low": primary["bca_ci_95"][0],
        "BCa_CI_high": primary["bca_ci_95"][1],
    }]
    for ds_name, ds in R["external"].items():
        for t in ds["tests"]:
            summary_rows.append({
                "Source": ds_name.replace("_", " ").title(),
                "Test": t["label"],
                "n": ds["n_matched"],
                "rho": t["spearman_rho"],
                "p": t["spearman_p"],
                "CI_low": "",
                "CI_high": "",
                "BCa_CI_low": "",
                "BCa_CI_high": "",
            })
    pd.DataFrame(summary_rows).to_csv(OUT_TABLE, index=False)

    print("\n" + "=" * 70)
    print("HEADLINE RESULTS")
    print("=" * 70)
    print(f"\nPrimary (Novak): rho = {primary['spearman_rho']:+.3f}, "
          f"Holm p = {primary['p_holm']:.4e}, "
          f"CI = [{primary['ci_95'][0]:+.3f}, {primary['ci_95'][1]:+.3f}]")
    print(f"\nStrongest external: {R['summary_table']['external_strongest']}")
    print(f"\nAlignment gap (non-sarc - sarc): "
          f"{R['summary_table']['alignment_gap_pp']:+.1f} pp\n")
    print("Saved:")
    for path in (OUT_JSON, OUT_MD, OUT_TABLE, SCATTER_PNG, JACKKNIFE_PNG):
        print(f"  - {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
