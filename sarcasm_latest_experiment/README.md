# GEMA Sarcasm Detection Framework

## Experiment Design Document

This framework implements the sarcasm and irony detection module described in
Sections 4.4 of the Affect paper, addressing all 16 peer review concerns.

---

### Architecture: Gated Emoji-aware Multimodal Attention (GEMA)

The pipeline has three parallel branches that fuse through a learned gate:

```
Input tweet (raw text with emojis)
       │
       ├──→ Text Branch
       │      └─ Clean text → tokenise → word embeddings → Bi-GRU (2-layer) → attention → text_repr (128d)
       │
       ├──→ Emoji Branch
       │      └─ Extract emojis → normalise → [sentiment_score, count, n_unique] → MLP → emoji_repr (32d)
       │
       └──→ Structural Branch
              └─ Position distribution [5d] + VADER compound + mismatch_score + text_length → MLP → struct_repr (16d)
                        │
                        ▼
              GEMA Gate: learns sigmoid gates g_t, g_e, g_s
              fused = [g_t ⊙ text_repr, g_e ⊙ emoji_repr, g_s ⊙ struct_repr]
                        │
                        ▼
              FC(176→64) → ReLU → Dropout → FC(64→1) → Sigmoid
                        │
                        ▼
              Binary prediction: 0 (normal) or 1 (sarcastic)
```

### Why This Architecture?

The GEMA gate is the key contribution. Unlike simple concatenation, the gate
dynamically learns WHEN to trust emoji signals vs text signals:

- When text sentiment and emoji sentiment conflict (high mismatch_score),
  the gate upweights the emoji channel — because mismatch is a primary
  sarcasm indicator (RQ5 from the paper).
- When emojis are absent or neutral, the gate learns to rely on text alone.
- The structural branch captures WHERE emojis appear, which the literature
  shows affects interpretation (Sampietro 2016, Robus et al. 2020).

### Addressing Reviewer Feedback

#### 1. Explicit Success Thresholds (critical reviewer concern)

Every experiment run checks metrics against predefined thresholds:

| Metric         | Threshold | Justification                                    |
|----------------|-----------|--------------------------------------------------|
| F1 (macro)     | ≥ 0.75    | Standard for imbalanced binary NLP tasks         |
| F1 (sarcasm)   | ≥ 0.70    | Must detect the minority class reliably          |
| ROC-AUC        | ≥ 0.80    | Model ranks sarcastic above non-sarcastic        |
| MCC            | ≥ 0.50    | Robust to class imbalance (paper Section 4.6)    |
| Precision      | ≥ 0.70    | Acceptable false positive rate                   |
| Recall         | ≥ 0.65    | Catches majority of sarcastic posts              |

These are printed after every run with PASS/FAIL indicators.

#### 2. Ablation Study (proves component value)

Run with `--ablation` to train and compare 4 configurations:

| Config      | Components Used                  | What It Tests                        |
|-------------|----------------------------------|--------------------------------------|
| text_only   | Text Bi-GRU + attention          | Baseline: can text alone detect it?  |
| emoji_only  | Emoji features + structural MLP  | Can emojis alone signal sarcasm?     |
| no_gate     | All three, simple concatenation  | Is the gate mechanism necessary?     |
| full_gema   | All three + GEMA gate            | Full model with dynamic fusion       |

Expected finding: `full_gema > no_gate > text_only > emoji_only`, confirming
that (a) emoji features help beyond text, and (b) the GEMA gate outperforms
naive concatenation.

#### 3. Class Imbalance Handling

The ESD dataset has 62/38 non-sarcastic/sarcastic split. We address this with:
- **Focal Loss** (α=0.38, γ=2.0): downweights easy negatives, focuses on hard examples
- **Weighted sampling**: oversamples the minority class during training
- **MCC metric**: unlike accuracy, MCC accounts for all four confusion matrix quadrants

#### 4. Proper Data Splits

60/20/20 train/val/test with stratification (preserves class ratio in all splits).
Vocabulary is built from training data only — no data leakage.

#### 5. Reproducibility

Fixed seed (42) for all random operations: Python, NumPy, PyTorch.
Deterministic cuDNN. All hyperparameters logged in results JSON.

### Feature Engineering Details

#### Text Features
- Lowercase, URL/mention removal, hashtag symbol stripping
- Emojis extracted separately (not in text tokens)
- Word-level tokenisation → learned embeddings (128d) → 2-layer Bi-GRU → additive attention

#### Emoji Features (3 dimensions)
1. **emoji_sentiment**: Mean sentiment score of all emojis (from Novak et al. 2015 lexicon)
2. **emoji_count**: Normalised count of emojis (0–1)
3. **n_unique_emojis**: Normalised count of unique emojis (0–1)

#### Structural Features (8 dimensions)
1–5. **Position distribution**: [message_final, sentence_final, sentence_initial, mid_sentence, standalone]
6. **text_compound**: VADER compound sentiment of the text
7. **mismatch_score**: |text_sentiment - emoji_sentiment| — the core sarcasm signal
8. **text_length**: Normalised word count (proxy for reading load, Section 4.2.2)

### Running Experiments

```bash
# Install dependencies
pip install -r requirements.txt

# Single run with ESD dataset
python sarcasm_experiment.py --dataset esd --epochs 20 --batch_size 32

# Full ablation study
python sarcasm_experiment.py --dataset esd --ablation --epochs 20

# With BlueSky data (run scrapers first)
python sarcasm_experiment.py --dataset bluesky --epochs 20

# Combined datasets
python sarcasm_experiment.py --dataset combined --ablation
```

### Output Files

Results are saved to `results/`:
- `test_results.json`: Full metrics, threshold checks, training history, confusion matrix
- `ablation_results.json`: Comparative results across all 4 configurations
- `gema_model.pt`: Saved PyTorch model weights

### Integration With Other Modules

The sarcasm module connects to the broader Affect pipeline:

- **From Module 1 (Placement)**: Emoji position distribution feeds into structural features
- **From Module 2 (Semantics)**: Per-emoji centroid distances (Section 4.3.4) can replace
  the static sentiment lookup with learned mismatch scores
- **To Module 4 (Temporal)**: Run the trained model on time-partitioned data to track
  whether sarcasm detection performance changes over time (temporal drift in emoji usage)

### Theoretical Grounding

The mismatch-as-sarcasm hypothesis draws on Grice's Cooperative Principle and
the Relevance Theory framework (Sperber & Wilson 1986). When a speaker uses a
positive emoji alongside negative text, they violate the maxim of quality
(sincerity). The listener must infer a secondary meaning — typically irony or
sarcasm. The GEMA gate operationalises this: high mismatch → upweight emoji
signal → classify as sarcastic.

This addresses the reviewer concern about lacking theoretical justification for
why polarity mismatch implies sarcasm rather than carelessness.
