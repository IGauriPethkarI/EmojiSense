"""
Conference-grade statistical validation of Stream 2 findings.

Reports:
  - Spearman + bootstrap 95% CI (n_boot=10,000)
  - Permutation test (n_perm=10,000) for the primary correlation
  - Kendall tau-b as sensitivity check
  - Leave-one-emoji-out jackknife (robustness to outliers)
  - Partial correlation controlling for emoji frequency
  - Holm correction across the family of 4 correlations

Run: python emoji_semantics/findings_validation.py
Outputs validation_results.json + validation_jackknife.png
"""
import json
import pathlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests
from emosent import get_emoji_sentiment_rank

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "emoji_semantics" / "data"
OUT = DATA / "validation_results.json"
PLOT = DATA / "validation_jackknife.png"

N_BOOT = 10_000
N_PERM = 10_000
RNG = np.random.default_rng(42)


# === Data loading (mirror findings.py) ===

def build_merged_table():
    df = pd.read_parquet(DATA / "esd_preprocessed.parquet")
    stability = pd.read_csv(DATA / "emoji_stability.csv")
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
    merged = stability.merge(novak, on="emoji", how="inner")
    sarc_rate = (
        df.groupby("primary_emoji")["sentiment_label"].mean()
        .reset_index().rename(columns={
            "primary_emoji": "emoji", "sentiment_label": "sarcasm_rate",
        })
    )
    merged = merged.merge(sarc_rate, on="emoji", how="left")
    return merged


# === Statistical tools ===

def bootstrap_ci(x, y, n_boot=N_BOOT, alpha=0.05):
    """Percentile bootstrap CI for Spearman rho."""
    n = len(x)
    rhos = np.empty(n_boot)
    for i in range(n_boot):
        idx = RNG.integers(0, n, size=n)
        rhos[i] = spearmanr(x[idx], y[idx])[0]
    lo, hi = np.percentile(rhos, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def bca_bootstrap_ci(x, y, n_boot=N_BOOT, alpha=0.05, seed=42):
    """BCa bootstrap CI for Spearman rho."""
    x, y = np.asarray(x), np.asarray(y)
    n = len(x)
    rng = np.random.default_rng(seed)
    obs = spearmanr(x, y)[0]
    rhos = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        rhos[i] = spearmanr(x[idx], y[idx])[0]
    rhos = rhos[np.isfinite(rhos)]
    if len(rhos) == 0:
        return float("nan"), float("nan")

    # bias correction z0 from proportion of bootstrap < observed
    prop_less = np.clip((rhos < obs).mean(), 1 / (2 * len(rhos)), 1 - 1 / (2 * len(rhos)))
    z0 = norm.ppf(prop_less)

    # acceleration via jackknife skewness
    jk = jackknife(x, y)
    diffs = jk.mean() - jk
    accel_denom = 6 * (np.sum(diffs ** 2) ** 1.5)
    accel = np.sum(diffs ** 3) / accel_denom if accel_denom > 0 else 0.0

    qs = []
    for pct in (alpha / 2, 1 - alpha / 2):
        z = norm.ppf(pct)
        d = 1 - accel * (z0 + z)
        if d == 0:
            return float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5))
        qs.append(norm.cdf(z0 + (z0 + z) / d))
    qs = np.clip(qs, 0, 1)
    return float(np.quantile(rhos, qs[0])), float(np.quantile(rhos, qs[1]))


def permutation_test(x, y, n_perm=N_PERM):
    """Two-sided permutation test for Spearman rho."""
    obs = spearmanr(x, y)[0]
    null = np.empty(n_perm)
    y_arr = np.asarray(y)
    for i in range(n_perm):
        null[i] = spearmanr(x, RNG.permutation(y_arr))[0]
    p = float((np.abs(null) >= np.abs(obs)).mean())
    return float(obs), p


def jackknife(x, y):
    """Leave-one-out: returns array of rhos (one per excluded sample)."""
    rhos = np.empty(len(x))
    idx_full = np.arange(len(x))
    for i in idx_full:
        keep = np.delete(idx_full, i)
        rhos[i] = spearmanr(x[keep], y[keep])[0]
    return rhos


def partial_spearman(x, y, z):
    """Partial Spearman correlation between x and y controlling for z.
    Uses rank residuals after linear regression on ranks of z."""
    from scipy.stats import rankdata
    rx = rankdata(x)
    ry = rankdata(y)
    rz = rankdata(z)
    # residualize ranks of x and y on rank of z
    rz_design = np.vstack([np.ones_like(rz), rz]).T
    bx, _, _, _ = np.linalg.lstsq(rz_design, rx, rcond=None)
    by, _, _, _ = np.linalg.lstsq(rz_design, ry, rcond=None)
    res_x = rx - rz_design @ bx
    res_y = ry - rz_design @ by
    rho, p = spearmanr(res_x, res_y)
    return float(rho), float(p)


def savefig_robust(fig, path, **kwargs):
    try:
        fig.savefig(path, **kwargs)
    except OSError as exc:
        fallback = path.with_name(f"{path.stem}.generated{path.suffix}")
        try:
            fig.savefig(fallback, **kwargs)
            print(f"Saved fallback because {path.name} was not writable: {fallback.relative_to(ROOT)}")
        except OSError as fallback_exc:
            print(f"Plot not saved ({path.name}: {exc}; fallback: {fallback_exc})")


# === Run ===

def main():
    merged = build_merged_table()
    print(f"\nValidation on n = {len(merged)} emojis\n")

    pairs = [
        ("delta_vs_novak_sent", "delta", "novak_sentiment",
         "Stability delta vs Novak sentiment"),
        ("delta_vs_novak_var", "delta", "novak_var",
         "Stability delta vs Novak variance (PRIMARY)"),
        ("sarc_vs_p_neg", "sarcasm_rate", "p_neg",
         "Sarcasm rate vs Novak p(negative)"),
        ("sarc_vs_novak_sent", "sarcasm_rate", "novak_sentiment",
         "Sarcasm rate vs Novak sentiment"),
    ]

    results = {"n_emojis": len(merged), "tests": {}}
    raw_pvalues = []

    for key, col_a, col_b, label in pairs:
        sub = merged.dropna(subset=[col_a, col_b])
        x = sub[col_a].to_numpy()
        y = sub[col_b].to_numpy()

        rho, p_asym = spearmanr(x, y)
        tau, tau_p = kendalltau(x, y)
        ci_lo, ci_hi = bootstrap_ci(x, y)
        bca_lo, bca_hi = bca_bootstrap_ci(x, y)
        rho_perm, p_perm = permutation_test(x, y)

        # partial controlling for emoji frequency (n_samples)
        partial_rho, partial_p = partial_spearman(
            x, y, sub["n_samples"].to_numpy(),
        )

        # jackknife
        jk = jackknife(x, y)
        jk_min, jk_max = float(jk.min()), float(jk.max())
        jk_mean = float(jk.mean())

        results["tests"][key] = {
            "label": label,
            "n": int(len(sub)),
            "spearman_rho": round(float(rho), 4),
            "spearman_p_asym": round(float(p_asym), 6),
            "permutation_p": round(p_perm, 6),
            "ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
            "bca_ci_95": [round(bca_lo, 4), round(bca_hi, 4)],
            "kendall_tau": round(float(tau), 4),
            "kendall_p": round(float(tau_p), 6),
            "jackknife_range": [round(jk_min, 4), round(jk_max, 4)],
            "jackknife_mean": round(jk_mean, 4),
            "partial_rho_freq_controlled": round(partial_rho, 4),
            "partial_p_freq_controlled": round(partial_p, 6),
        }
        raw_pvalues.append(p_asym)

        print(f"--- {label} ---")
        print(f"  n = {len(sub)}")
        print(f"  Spearman rho = {rho:+.4f}  (asym p = {p_asym:.4e})")
        print(f"  Permutation  p = {p_perm:.4e}  ({N_PERM} permutations)")
        print(f"  95% bootstrap CI = [{ci_lo:+.4f}, {ci_hi:+.4f}]")
        print(f"  95% BCa bootstrap CI = [{bca_lo:+.4f}, {bca_hi:+.4f}]")
        print(f"  Kendall tau-b = {tau:+.4f}  (p = {tau_p:.4e})")
        print(f"  LOO jackknife range: [{jk_min:+.4f}, {jk_max:+.4f}]  mean = {jk_mean:+.4f}")
        print(f"  Partial rho (control freq) = {partial_rho:+.4f}  (p = {partial_p:.4e})")
        print()

    # Holm-Bonferroni correction across the family
    rej, p_holm, _, _ = multipletests(raw_pvalues, alpha=0.05, method="holm")
    print("=== Holm-Bonferroni correction ===")
    for (key, _, _, label), p_raw, p_h, r in zip(pairs, raw_pvalues, p_holm, rej):
        results["tests"][key]["p_holm"] = round(float(p_h), 6)
        results["tests"][key]["holm_significant"] = bool(r)
        marker = "***" if r else "ns"
        print(f"  {label}")
        print(f"    raw p = {p_raw:.4e}  ->  Holm p = {p_h:.4e}  [{marker}]")

    # save
    with open(OUT, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {OUT.relative_to(ROOT)}")

    # jackknife visualisation for the primary test
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        primary = results["tests"]["delta_vs_novak_var"]
        sub = merged.dropna(subset=["delta", "novak_var"]).reset_index(drop=True)
        x = sub["delta"].to_numpy()
        y = sub["novak_var"].to_numpy()
        jk = jackknife(x, y)
        order = np.argsort(jk)
        labels = sub["emoji"].iloc[order].tolist()
        fig, ax = plt.subplots(figsize=(11, 4.5))
        ax.bar(range(len(jk)), jk[order], color="#4C72B0", edgecolor="k", linewidth=0.3)
        ax.axhline(primary["spearman_rho"], color="red", linestyle="--",
                   linewidth=1, label=f"Full-sample rho = {primary['spearman_rho']:+.3f}")
        ax.set_xticks(range(len(jk)))
        ax.set_xticklabels(labels, rotation=90, fontsize=7)
        ax.set_ylabel("Spearman rho with one emoji removed")
        ax.set_title(
            "Leave-one-emoji-out jackknife: stability delta vs Novak variance"
        )
        ax.legend()
        ax.grid(alpha=0.3, axis="y")
        plt.tight_layout()
        savefig_robust(fig, PLOT, dpi=140, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {PLOT.relative_to(ROOT)}")
    except Exception as e:
        print(f"Plot failed: {e}")


if __name__ == "__main__":
    main()
