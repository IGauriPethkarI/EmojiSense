# Affect — Project Handoff Document

> Multi-module emoji text analytics framework  
> Course: Text Analytics, Trinity College Dublin  
> Primary Corpus: ESD (Emoji Sarcasm Dataset) — 16,587 English tweets  
> Date: March 2026

---

## 1. What This Project Is

This project studies how emojis function in social media text across four dimensions: where they appear (placement), what they mean in context (semantics), whether they help detect sarcasm (classification), and whether their meaning changes over time (temporal drift). The work is split into four modules that feed into each other through a consolidated pipeline.

The central finding is that topical coherence and sentiment consistency are independent properties of emoji usage. Emojis that consistently appear in similar textual contexts (high stability delta) actually exhibit more sentiment variation in an external crowd-sourced lexicon, not less. This contradicts the implicit assumption in prior work (particularly Novak et al. 2015) that contextually focused emojis carry stable emotional signals.

---

## 2. Dataset

The ESD (Emoji Sarcasm Dataset) from Subramanian et al. 2019 is the primary corpus.

| Metric | Value |
|--------|-------|
| Raw tweets | 16,859 |
| After English filter (>=85% ASCII) | 16,587 |
| After emoji filter (>=1 emoji) | 16,575 |
| Modeled subset (>=15 per emoji) | 15,569 |
| Sarcasm rate | 38.1% sarcastic / 61.9% non-sarcastic |
| Unique emojis | 641 total, 62 with >=15 samples |
| Top emoji | Face with tears of joy at 29.4% |

Supplementary data: ~3,200 Bluesky posts (1,901 sarcastic via #sarcasm query, 1,295 non-sarcastic via "today" query), auto-labelled with RoBERTa-irony at >80% confidence.

---

## 3. Repository Structure

```
Text-Analytics/
├── affect_pipeline.ipynb              # Consolidated pipeline — runs all 4 modules
├── emoji_semantics/                   # MODULE 2 — Emoji-Text Semantics
│   ├── preprocess.ipynb               # Text cleaning, English filtering
│   ├── normalization.ipynb            # Emoji extraction, skin tone stripping
│   ├── embeddings.ipynb               # MiniLM embeddings, stability delta
│   ├── sentiment.ipynb                # Novak validation, VADER alignment
│   ├── visualization.ipynb            # UMAP, t-SNE, scatter plots
│   ├── findings.py                    # AUTHORITATIVE: reproduces all Stream 2 results
│   ├── semantic_functions.py          # Shared functions for all notebooks
│   └── data/
│       ├── embeddings.npy             # 15,569 x 384 float32
│       ├── esd_preprocessed.parquet   # 16,575 rows, full dataset
│       ├── emoji_stability.csv        # 62 emojis with delta/within/between
│       ├── gmm_results.csv            # GMM optimal k per emoji
│       ├── emoji_centroid_distances.csv # Sarc vs non-sarc centroids
│       └── findings_scatter.png       # Publication-ready scatter plots
├── emoji_placement/                   # MODULE 1 — Emoji Placement
│   ├── src/main.py                    # Entry point
│   ├── src/positional_and_proxy_analyser.py  # Core analysis + stat tests
│   └── src/helpers/                   # Preprocessing, normalisation, downloads
├── emoji_sarcasm/                     # MODULE 3 — GEMA Sarcasm Detection
│   ├── features.py                    # UnifiedFeatureExtractor (Novak via emosent-py)
│   ├── model.py                       # UnifiedGEMAModel architecture
│   ├── train.py                       # Training loop, MultiTaskFocalLoss
│   ├── data_loader.py                 # Vocab builder, weighted DataLoader
│   └── cross_validate.py             # 5-fold stratified CV
├── emoji_temporal/                    # MODULE 4 — Temporal Analysis
│   ├── temporal_analysis.py           # LDA, drift computation
│   └── results/                       # Precomputed drift CSVs and JSONs
├── best_model.pt                      # Trained GEMA weights
├── context_sarcastic.csv              # Bluesky sarcastic posts
├── context_normal.csv                 # Bluesky non-sarcastic posts
└── requirements.txt                   # All dependencies
```

---

## 4. Module 1 — Emoji Placement Analysis (RQ1–RQ3)

### What it does
Classifies each emoji's position within a tweet as start (0–0.20), middle (0.20–0.80), or end (0.80–1.0). Computes POS tag context, substitutive vs additive classification, VADER/TextBlob sentiment per tweet, and reading load proxies (words/chars before first emoji, complex punctuation count).

### How it works
1. Loads the parquet, renames columns to match the analyser's expected schema
2. `EmojiPositionalAndProxyAnalyser.analyse()` runs all feature extraction
3. Chi-square tests: position × sarcasm label, position × VADER sentiment label
4. Mann-Kendall trend test: directional sentiment trend across position categories

### Output columns added (13)
`emoji_position_detail`, `primary_emoji_position`, `pre_emoji_pos_tag`, `pos_tags`, `is_substitutive`, `vader_neg/neu/pos/compound`, `vader_label`, `tb_polarity`, `tb_subjectivity`, `sentence_sentiments`, `chars_before_emoji`, `words_before_emoji`, `complex_punct_count`, `has_complex_punct`

### Key files
- `emoji_placement/src/positional_and_proxy_analyser.py` — all logic lives here
- `emoji_placement/constants/constants.py` — skin tone modifiers, VS-16, punctuation sets

---

## 5. Module 2 — Emoji-Text Semantic Relationship (RQ4)

This is the core analytical module and contains the paper's novel contribution.

### Pipeline (in execution order)

**Step 1: Preprocessing** (`preprocess.ipynb`)
- Lowercase, remove URLs/@mentions/hashtag symbols, strip emojis from text
- English filter: >=85% ASCII alphabetic characters
- Output: `esd_text_preprocessed.csv` (16,587 rows)

**Step 2: Normalisation** (`normalization.ipynb`)
- Extract emojis from raw text (separate from clean text)
- Strip Fitzpatrick skin tone modifiers (U+1F3FB–U+1F3FF) and VS-16 (U+FE0F)
- Filter to emojis with >=15 occurrences → 62 emojis across 15,569 tweets
- Output: `esd_preprocessed.parquet` (16,575 rows × 14 columns)

**Step 3: Embeddings & Stability** (`embeddings.ipynb`)
- Encode emoji-free text using `all-MiniLM-L6-v2` (384-dim, L2-normalised)
- Critical: embeddings are on clean_text (no emojis) to avoid inflating similarity
- For each of 62 emoji classes: compute within-class pairwise cosine similarity and between-class similarity (against random samples from other classes)
- Stability delta = within_mean − between_mean
- Also compute sarcasm rate per emoji and cosine distance between sarcastic/non-sarcastic centroids
- Output: `embeddings.npy`, `emoji_stability.csv`

**Step 4: Visualisation** (`visualization.ipynb`)
- t-SNE (perplexity 15/30/50) and UMAP (n_neighbors=15, min_dist=0.1, cosine) on top 15 emojis
- Full 62-emoji UMAP with centroids coloured by stability delta
- Sarcasm overlay showing left–right separation
- Per-emoji close-up panels for top 8
- Stability delta vs UMAP spatial spread: r = −0.476
- Output: 6 PNG files

**Step 5: Novak Validation & Alignment** (`sentiment.ipynb` → consolidated in `findings.py`)
- VADER sentiment on all 15,569 tweets (clean_text only)
- Novak et al. 2015 lexicon loaded via `emosent-py`, matched 59/62 emojis
- Compute probability distributions (p_neg, p_neu, p_pos) and sentiment variance per emoji
- Four Spearman correlations (see findings below)
- Text-emoji polarity alignment analysis
- Output: `findings_scatter.png`, printed summary

**Step 6: GMM Clustering** (in `semantic_functions.py`, called from pipeline)
- Fit GaussianMixture with k=1..5 per emoji on 384-dim embeddings
- Select optimal k by BIC
- Output: `gmm_results.csv`

**Step 7: Centroid Export** (in `semantic_functions.py`, called from pipeline)
- Per emoji: mean embedding of sarcastic tweets, mean embedding of non-sarcastic tweets
- Cosine distance between the two centroids
- Output: `emoji_centroid_distances.csv`

### Key findings

```
============================================================
SPEARMAN CORRELATIONS
============================================================
  Stability delta vs Novak sentiment    rho=+0.408  p=1.354e-03  **
  Stability delta vs Novak variance     rho=+0.361  p=4.966e-03  **
  Sarcasm rate vs p(negative)           rho=-0.286  p=2.805e-02  *
  Sarcasm rate vs Novak sentiment       rho=+0.291  p=2.554e-02  *
============================================================
TEXT-EMOJI BINARY ALIGNMENT
============================================================
  Overall alignment:      58.9%  (n=15,398)
  Sarcastic tweets:       55.3%  (n=5,267)
  Non-sarcastic tweets:   60.8%  (n=10,131)
  Gap (non-sarc - sarc):  +5.5%
```

### The novel contribution

**Hypothesis:** Emojis with high topical coherence (stability delta) should have low sentiment variance in the Novak lexicon — consistent context should imply consistent emotion.

**Result:** The opposite. Stability delta correlates positively with Novak sentiment variance (ρ=0.361, p=0.005). Topically focused emojis have MORE sentiment variation, not less. An emoji can anchor a narrow topic while serving different emotional functions within that topic. Topical coherence and sentiment consistency are independent dimensions of emoji usage.

**Why it matters:** Prior work implicitly assumes that contextually stable emojis carry stable sentiment. Models that make this assumption will mishandle emojis like fire, peace sign, or explosion that are topically focused but emotionally variable.

### Authoritative script

`findings.py` reproduces all Stream 2 numbers in a single run:
```bash
python emoji_semantics/findings.py
```
Use these numbers in the paper, not the notebook numbers (slight differences due to bug fixes in VADER computation).

---

## 6. Module 3 — Sarcasm & Irony Detection (RQ5)

### Architecture: GEMA (Gated Emoji-aware Multimodal Attention)

```
Input tweet
  ├─ Text Branch: word_embed (128d) + BERT [CLS] (768d) → Bi-GRU (2-layer, 64h) → Attention → 128d
  ├─ Emoji Branch: [sentiment, count, unique] (3d) → MLP → 32d
  └─ Struct Branch: [VADER, mismatch, caps, punct, length, 5×position, centroid_dist] → MLP → 32d
        ↓
  GEMA Gate: learned sigmoid gates (g_t, g_e, g_s) → fused vector
        ↓
  Sarcasm head: → 64 → 2 (binary)
  Sentiment head: → 64 → 3 (neg/neu/pos)
```

### Key design choices
- Multi-task learning: sarcasm (primary, weight=0.7) + sentiment (auxiliary, weight=0.3)
- Focal loss (α=0.4, γ=2.0) for 62/38 class imbalance
- GEMA gate learns per-instance weighting of text/emoji/structural signals
- Novak lexicon expanded from 30 hardcoded emojis to 59 via emosent-py
- Centroid distances from Module 2 integrated as structural feature

### Ablation results (from single split — needs re-evaluation, see audit below)

| Config | F1-macro | F1-sarcasm | ROC-AUC | MCC |
|--------|----------|------------|---------|-----|
| text_only | 0.733 | 0.749 | 0.827 | 0.477 |
| emoji_only | 0.815 | 0.820 | 0.875 | 0.635 |
| no_gate | 0.738 | 0.687 | 0.876 | 0.523 |
| full_gema | 0.813 | 0.815 | 0.895 | 0.628 |

Key finding: emoji_only outperforms text_only. GEMA gating recovers recall that naive concatenation (no_gate) loses.

### Known issues (from audit)

1. **DATA LEAKAGE:** `emoji_centroid_distances.csv` was computed on the full dataset before the train/test split. This inflates F1 when centroid distances are used as features. Fix: compute centroids on training data only within each CV fold.
2. **VADER BUG (fixed):** Line 114 of features.py was running VADER on raw text with emojis instead of clean text. The emoji characters have entries in VADER's lexicon, which contaminated the compound score. Now fixed to run on emoji-stripped text.
3. **NO VALIDATION SET:** Early stopping was evaluated on train_loader, not a held-out validation set. Likely contributes to overfitting.
4. **Single split:** Results are from one 60/20/20 split. 5-fold stratified CV script exists at `cross_validate.py` but needs to be re-run with leakage fixed.

### Key files
- `emoji_sarcasm/features.py` — `UnifiedFeatureExtractor`: BERT embeddings, emoji features, VADER, positional features, mismatch signal
- `emoji_sarcasm/model.py` — `UnifiedGEMAModel`: architecture definition
- `emoji_sarcasm/train.py` — training loop, `MultiTaskFocalLoss`, evaluation
- `emoji_sarcasm/data_loader.py` — vocab building, weighted sampling
- `emoji_sarcasm/cross_validate.py` — 5-fold CV script

---

## 7. Module 4 — Temporal Analysis (RQ6)

### What it does
Compares emoji sentiment between two time periods: ESD Twitter data (historical, ~2018) and scraped Bluesky data (contemporary, 2026). Computes per-emoji sentiment drift, LDA topic modelling with emojis replaced by Unicode descriptions, and flags temporally unstable emojis.

### How it works
1. Defines two temporal partitions: Period 1 (ESD) and Period 2 (Bluesky)
2. Computes per-partition emoji sentiment scores
3. Drift magnitude = absolute difference between period sentiments
4. LDA topic modelling on emoji-replaced text
5. Cosine distance between partition embeddings

### Limitations
The two "periods" are from different platforms with different user bases, so observed drift may be platform effects rather than genuine temporal change. Sample sizes in Period 2 are much smaller. This module should be framed as preliminary/future work.

### Key files
- `emoji_temporal/temporal_analysis.py` — `TemporalEmojiAnalyser` class
- `emoji_temporal/results/` — precomputed drift CSV, summary JSON, LDA proportions

---

## 8. Consolidated Pipeline

`affect_pipeline.ipynb` runs all four modules end-to-end. It has two modes:

- `USE_PRECOMPUTED = True` — loads saved artifacts, runs in ~30s
- `USE_PRECOMPUTED = False` — recomputes everything from scratch

The pipeline includes a verification demo that runs 4 curated texts through all modules:
- "Oh great, another meeting that could have been an email" (eye-roll emoji) → SARCASTIC ✓
- "I love spending time with my family" (heart emoji) → NOT SARCASTIC ✓
- "What a beautiful day to be stuck in traffic" (heart-eyes emoji) → NOT SARCASTIC ✗ (false negative)
- "This made my day, thank you so much" (smiling emoji) → NOT SARCASTIC ✓

Result: 3/4 correct.

---

## 9. Codebase Audit Results

| Item | Status | Detail |
|------|--------|--------|
| GEMA F1 ~0.99 | LEAKAGE | Centroid distances computed on full dataset before split |
| VADER in features.py | BUG (fixed) | Was running on raw text with emojis, now on clean text |
| Model selection | NO VAL SET | Early stopping on train_loader, not held-out validation |
| Stability delta | Clean | Embeddings use clean_text (emoji-free) as claimed |
| Novak merge | Clean | Inner join, no duplication, 59/62 matched |
| Train/test split | Clean | Stratified, random_state=42, vocab train-only |

**Impact on findings:** The leakage and VADER bug do NOT affect Stream 2 results. The findings.py script uses its own VADER computation on clean_text and does not depend on the GEMA model. The Stream 2 numbers are clean.

---

## 10. Research Questions — Status

| RQ | Status | Finding |
|----|--------|---------|
| RQ1 (Placement patterns) | Implemented | Positional classifier + chi-square + Mann-Kendall tests complete |
| RQ2 (Decorative vs paralinguistic) | Answered | All 62 emojis show positive stability delta — emojis carry semantic signal |
| RQ3 (Classification improvement) | Answered | emoji_only F1=0.815 outperforms text_only F1=0.733 |
| RQ4 (Sentiment clustering) | Answered | UMAP shows sarcasm separation; stability-spread r=−0.476 |
| RQ5 (Sarcasm mismatch) | Answered | 90.3% of emojis above sarcasm baseline; GEMA ROC=0.895 |
| RQ6 (Temporal drift) | Preliminary | Results exist but limited by cross-platform comparison |

---

## 11. Paper Framing

The paper should build toward the Stream 2 finding as the central empirical result, with placement and sarcasm detection as supporting analysis and temporal drift as future work.

**Narrative arc:**

1. We built a multi-module framework to study emoji behaviour across four dimensions
2. Stream 1 establishes structural context — where emojis appear and how position relates to sentiment
3. Stream 2 provides the core analysis — stability delta shows emojis carry topical signal, but the Novak validation reveals that topical coherence does not imply sentiment consistency (the novel finding)
4. Stream 3 shows that emoji features improve sarcasm classification, with the GEMA architecture learning when to trust emoji vs text signals
5. Stream 4 provides preliminary temporal evidence but needs further work

**The contribution statement:** We demonstrate empirically that topical coherence and sentiment consistency are independent dimensions of emoji usage (ρ=0.361, p=0.005), contradicting the implicit assumption in Novak et al. 2015 and subsequent work that contextually focused emojis carry stable emotional signals.

---

## 12. How to Reproduce

### Stream 2 findings (authoritative)
```bash
python emoji_semantics/findings.py
```
Requires: `esd_preprocessed.parquet`, `emoji_stability.csv` in `emoji_semantics/data/`, and `emosent-py` installed.

### Full pipeline
```bash
jupyter notebook affect_pipeline.ipynb
# Set USE_PRECOMPUTED = True for demo mode
# Set USE_PRECOMPUTED = False for full recomputation
```

### GEMA training
```bash
# From repo root
python -m emoji_sarcasm.train
```

### Cross-validation
```bash
python emoji_sarcasm/cross_validate.py
```

---

## 13. Dependencies

Core: `torch>=2.4.0`, `transformers`, `sentence-transformers`, `pandas`, `numpy`, `scikit-learn`, `scipy`, `umap-learn`, `vaderSentiment`, `emosent-py`, `emoji`, `matplotlib`, `pymannkendall`

Full list in `requirements.txt`.

---

## 14. Outstanding Work

- [ ] Re-run GEMA ablation with centroid leakage fixed (compute centroids within each CV fold)
- [ ] Re-run 5-fold CV and report mean±std
- [ ] TM-Senti cross-dataset validation for stability rankings (not yet done)
- [ ] Temporal module needs honest limitations discussion in writeup
- [ ] Error analysis on GEMA false negatives (categorise failure modes)
