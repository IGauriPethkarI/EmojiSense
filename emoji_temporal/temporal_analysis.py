import os
import re
import json
import random
import warnings
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import emoji as emoji_lib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from tqdm import tqdm
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

SEED = 42

SKIN_TONES = {chr(c) for c in range(0x1F3FB, 0x1F400)}

TEMPORAL_THRESHOLDS = {
    "min_drift_detectable":      0.05,
    "embedding_drift_threshold": 0.15,
    "mann_kendall_p_threshold":  0.05,
    "min_emoji_coverage":        0.50,
}

STOPWORDS = {
    'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
    'of', 'with', 'by', 'from', 'is', 'was', 'are', 'were', 'be', 'been',
    'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
    'could', 'should', 'may', 'might', 'shall', 'can', 'not', 'no',
    'this', 'that', 'these', 'those', 'it', 'its', 'i', 'me', 'my',
    'we', 'our', 'you', 'your', 'he', 'she', 'they', 'their', 'his', 'her',
    'what', 'which', 'who', 'when', 'where', 'how', 'all', 'each', 'both',
    'few', 'more', 'most', 'other', 'some', 'such', 'than', 'too', 'very',
    'just', 'about', 'above', 'after', 'before', 'between', 'into', 'through',
    'up', 'down', 'out', 'off', 'over', 'under', 'again', 'then', 'once',
    'rt', 'amp', 'http', 'https', 'co', 'via', 'like', 'lol', 'get',
    'got', 'one', 'new', 'know', 'time', 'day', 'people', 'good', 'see',
    'also', 'back', 'even', 'still', 'way', 'take', 'well', 'make', 'need',
    'want', 'think', 'feel', 'really', 'never', 'always', 'every', 'much',
    'many', 'let', 'now', 'here', 'there', 'first', 'last', 'next', 'come',
}

P1 = "period_1_historical"
P2 = "period_2_contemporary"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def normalise_emoji(e: str) -> str:
    e = ''.join(c for c in e if c not in SKIN_TONES)
    return e.replace('\ufe0f', '')


def extract_emojis(text: str) -> list:
    return [
        normalise_emoji(entry['emoji'])
        for entry in emoji_lib.emoji_list(str(text))
        if normalise_emoji(entry['emoji'])
    ]


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#(\w+)', r'\1', text)
    text = emoji_lib.replace_emoji(text, replace=' ')
    return re.sub(r'\s+', ' ', text).strip()


def _demojize_and_tokenise(text: str) -> list:
    text = str(text)
    text = re.sub(r'https?://\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    demojized = emoji_lib.demojize(text, delimiters=('', ''))
    tokens = re.findall(r'\b[a-z_]{3,}\b', demojized.lower())
    return [t for t in tokens if t not in STOPWORDS]


def _convert(obj):
    if isinstance(obj, np.integer):  return int(obj)
    if isinstance(obj, np.floating): return float(obj)
    if isinstance(obj, np.ndarray):  return obj.tolist()
    if isinstance(obj, (bool, np.bool_)): return bool(obj)
    return obj


class TemporalEmojiAnalyser:

    def __init__(self, min_emoji_freq: int = 15, n_lda_topics: int = 10, seed: int = SEED):
        self.min_emoji_freq = min_emoji_freq
        self.n_lda_topics   = n_lda_topics
        self.seed           = seed
        set_seed(seed)

        self.vader = SentimentIntensityAnalyzer()

        self.df: pd.DataFrame | None              = None
        self.stability_prior: pd.DataFrame | None = None

        self.partition_sentiments: dict | None     = None
        self.emoji_row_index: dict | None          = None
        self.drift_results: pd.DataFrame | None    = None
        self.lda_topics: dict | None               = None
        self.lda_period_proportions: dict | None   = None
        self.silhouette_score: float | None        = None
        self.embedding_sanity_check: dict | None   = None
        self.embedding_clipping_stats: dict | None = None

        self.coverage: float            = 0.0
        self.n_excluded_below_freq: int = 0
        self.n_emojis_analysed: int     = 0
        self.p1_exclusive_count: int    = 0
        self.p2_exclusive_count: int    = 0

    def load_data(
        self,
        esd_path: str,
        bluesky_paths: list | None = None,
        parquet_path: str | None = None,
        stability_path: str | None = None,
    ) -> None:
        print(f"\n{'='*60}")
        print("LOADING DATA")
        print(f"{'='*60}")

        frames = []

        print(f"Loading ESD dataset from: {esd_path}")
        esd_df = pd.read_csv(esd_path, low_memory=False)

        if 'sentiment_label' in esd_df.columns and 'label' not in esd_df.columns:
            esd_df = esd_df.rename(columns={'sentiment_label': 'label'})

        esd_df['_source']         = 'esd'
        esd_df['_source_row_idx'] = range(len(esd_df))
        esd_df['period']          = P1

        if 'clean_text' not in esd_df.columns:
            esd_df['clean_text'] = esd_df['text'].apply(clean_text)
        if 'text' not in esd_df.columns:
            raise ValueError("ESD CSV must have a 'text' column.")

        frames.append(esd_df[['text', 'clean_text', 'label', 'period', '_source', '_source_row_idx']])
        print(f"  → {len(esd_df):,} ESD rows loaded.")

        if parquet_path:
            print(f"Loading parquet with timestamps from: {parquet_path}")
            frames += self._load_parquet_scenario(parquet_path)
        elif bluesky_paths:
            bs_dfs = []
            for p in bluesky_paths:
                if not p:
                    continue
                print(f"Loading BlueSky data from: {p}")
                bdf = pd.read_csv(p, low_memory=False)
                if 'target_post' in bdf.columns:
                    bdf = bdf.rename(columns={'target_post': 'text'})
                elif 'text' not in bdf.columns:
                    raise ValueError(f"BlueSky CSV {p} must have 'target_post' or 'text' column.")
                bs_dfs.append(bdf)
                print(f"  → {len(bdf):,} rows loaded.")

            if bs_dfs:
                bluesky_combined = pd.concat(bs_dfs, ignore_index=True)
                bluesky_combined['_source']         = 'bluesky'
                bluesky_combined['_source_row_idx'] = range(len(bluesky_combined))
                bluesky_combined['clean_text']      = bluesky_combined['text'].apply(clean_text)
                bluesky_combined['period']          = P2
                if 'label' not in bluesky_combined.columns:
                    bluesky_combined['label'] = 0

                frames.append(
                    bluesky_combined[['text', 'clean_text', 'label', 'period', '_source', '_source_row_idx']]
                )
                print(f"  → {len(bluesky_combined):,} BlueSky rows combined.")

        self.df = pd.concat(frames, ignore_index=True)
        self.df['label'] = pd.to_numeric(self.df['label'], errors='coerce').fillna(0).astype(int)

        print("Pre-computing emoji lists...")
        self.df['emojis'] = self.df['text'].apply(extract_emojis)
        before = len(self.df)
        self.df = self.df[self.df['emojis'].apply(len) > 0].reset_index(drop=True)
        print(f"  Rows with emojis: {len(self.df):,} / {before:,}")

        n_periods = self.df['period'].nunique()
        if n_periods < 2:
            raise ValueError(
                f"Temporal analysis requires ≥ 2 periods, found {n_periods}: "
                f"{self.df['period'].unique().tolist()}. "
                f"Provide --bluesky_sarcastic/--bluesky_normal or --parquet_path with timestamps."
            )

        print("\nPeriod summary:")
        for period, grp in self.df.groupby('period'):
            sarcasm_pct = grp['label'].mean() * 100
            print(f"  {period:<30}  {len(grp):>6,} rows  |  {sarcasm_pct:.1f}% sarcastic")

        if stability_path and Path(stability_path).exists():
            print(f"Loading stability prior from: {stability_path}")
            self.stability_prior = pd.read_csv(stability_path)
            print(f"  → {len(self.stability_prior):,} rows.")

    def _load_parquet_scenario(self, parquet_path: str) -> list:
        df = pd.read_parquet(parquet_path)

        ts_candidates = [c for c in df.columns if 'time' in c.lower() or 'date' in c.lower() or 'ts' in c.lower()]
        if not ts_candidates:
            raise ValueError(f"No timestamp column found in parquet. Available: {df.columns.tolist()}")
        ts_col = ts_candidates[0]
        df[ts_col] = pd.to_datetime(df[ts_col], errors='coerce')
        df = df.dropna(subset=[ts_col])

        df['period'] = pd.qcut(df[ts_col].astype(np.int64), q=4,
                               labels=[f"period_{i+1}" for i in range(4)])
        df['_source']         = 'parquet'
        df['_source_row_idx'] = range(len(df))

        if 'text' not in df.columns:
            raise ValueError("Parquet must have a 'text' column.")
        if 'clean_text' not in df.columns:
            df['clean_text'] = df['text'].apply(clean_text)
        if 'label' not in df.columns:
            df['label'] = 0

        return [df[['text', 'clean_text', 'label', 'period', '_source', '_source_row_idx']]]

    def compute_partition_sentiments(self) -> None:
        print(f"\n{'='*60}")
        print("COMPUTING PARTITION SENTIMENTS")
        print(f"{'='*60}")

        self.emoji_row_index = defaultdict(lambda: defaultdict(list))
        for df_idx, row in tqdm(self.df.iterrows(), total=len(self.df), desc="Indexing"):
            for e in row['emojis']:
                self.emoji_row_index[e][row['period']].append(df_idx)

        self.partition_sentiments = {}
        for period in self.df['period'].unique():
            self.partition_sentiments[period] = {}

            for emoji, period_map in self.emoji_row_index.items():
                rows = period_map.get(period, [])
                if not rows:
                    continue
                texts = self.df.loc[rows, 'clean_text'].tolist()
                compounds = [
                    self.vader.polarity_scores(str(t))['compound']
                    for t in texts
                ]
                self.partition_sentiments[period][emoji] = {
                    'sentiment': float(np.mean(compounds)),
                    'count': len(rows),
                }

        for period, emoji_dict in self.partition_sentiments.items():
            sorted_emojis = sorted(emoji_dict.items(), key=lambda x: -x[1]['count'])[:5]
            print(f"\n  Top-5 emojis in {period}:")
            print(f"  {'Emoji':<8} {'Count':>6}  {'Sentiment':>10}")
            print(f"  {'-'*30}")
            for e, d in sorted_emojis:
                print(f"  {e:<8} {d['count']:>6}  {d['sentiment']:>10.4f}")

    def compute_sentiment_drift(self) -> pd.DataFrame:
        print(f"\n{'='*60}")
        print("COMPUTING SENTIMENT DRIFT")
        print(f"{'='*60}")

        ps = self.partition_sentiments

        periods = sorted(ps.keys())
        if P1 not in ps or P2 not in ps:
            p1, p2 = periods[0], periods[1]
        else:
            p1, p2 = P1, P2

        common_emojis = set(ps[p1]) & set(ps[p2])
        p1_exclusive  = set(ps[p1]) - set(ps[p2])
        p2_exclusive  = set(ps[p2]) - set(ps[p1])

        self.p1_exclusive_count = len(p1_exclusive)
        self.p2_exclusive_count = len(p2_exclusive)

        print(f"  Common emojis:      {len(common_emojis):,}")
        print(f"  P1-exclusive:       {len(p1_exclusive):,}")
        print(f"  P2-exclusive:       {len(p2_exclusive):,}")

        all_p1_qualifying = {
            e for e in (common_emojis | p1_exclusive)
            if ps[p1][e]['count'] >= self.min_emoji_freq
        }
        p1_qualifying_in_p2 = all_p1_qualifying & common_emojis
        self.coverage = (
            len(p1_qualifying_in_p2) / len(all_p1_qualifying)
            if all_p1_qualifying else 0.0
        )

        coverage_ok = self.coverage >= TEMPORAL_THRESHOLDS["min_emoji_coverage"]
        print(f"  Coverage fraction:  {self.coverage:.4f}  "
              f"(threshold {TEMPORAL_THRESHOLDS['min_emoji_coverage']})  "
              f"{'✓' if coverage_ok else '✗'}")

        rows = []
        n_excluded = 0

        for emoji in common_emojis:
            p1_count = ps[p1][emoji]['count']
            p2_count = ps[p2][emoji]['count']

            if p1_count < self.min_emoji_freq and p2_count < self.min_emoji_freq:
                n_excluded += 1
                continue

            if p1_count >= self.min_emoji_freq and p2_count >= self.min_emoji_freq:
                confidence = "both_sufficient"
            elif p1_count < self.min_emoji_freq:
                confidence = "period1_low"
            else:
                confidence = "period2_low"

            s1    = ps[p1][emoji]['sentiment']
            s2    = ps[p2][emoji]['sentiment']
            drift = abs(s2 - s1)

            idx_p1 = self.emoji_row_index[emoji][p1]
            idx_p2 = self.emoji_row_index[emoji][p2]

            rows.append({
                'emoji':                  emoji,
                'period1_sentiment':      s1,
                'period2_sentiment':      s2,
                'drift_magnitude':        drift,
                'confidence':             confidence,
                'is_temporally_unstable': drift >= TEMPORAL_THRESHOLDS["min_drift_detectable"],
                'period1_sarcasm_rate':   float(self.df.loc[idx_p1, 'label'].mean()),
                'period2_sarcasm_rate':   float(self.df.loc[idx_p2, 'label'].mean()),
                'embedding_cosine_distance': float('nan'),
                'embedding_coverage_p1':     float('nan'),
                'embedding_low_coverage':    float('nan'),
            })

        self.n_excluded_below_freq = n_excluded
        print(f"  Emojis excluded (below freq in both periods): {n_excluded}")

        for emoji in p1_exclusive:
            rows.append({
                'emoji':                  emoji,
                'period1_sentiment':      ps[p1][emoji]['sentiment'],
                'period2_sentiment':      float('nan'),
                'period1_sarcasm_rate':   float(self.df.loc[self.emoji_row_index[emoji][p1], 'label'].mean()),
                'period2_sarcasm_rate':   float('nan'),
                'drift_magnitude':        float('nan'),
                'is_temporally_unstable': float('nan'),
                'confidence':             'single_period_only',
                'embedding_cosine_distance': float('nan'),
                'embedding_coverage_p1':     float('nan'),
                'embedding_low_coverage':    float('nan'),
            })

        for emoji in p2_exclusive:
            rows.append({
                'emoji':                  emoji,
                'period1_sentiment':      float('nan'),
                'period2_sentiment':      ps[p2][emoji]['sentiment'],
                'period1_sarcasm_rate':   float('nan'),
                'period2_sarcasm_rate':   float(self.df.loc[self.emoji_row_index[emoji][p2], 'label'].mean()),
                'drift_magnitude':        float('nan'),
                'is_temporally_unstable': float('nan'),
                'confidence':             'single_period_only',
                'embedding_cosine_distance': float('nan'),
                'embedding_coverage_p1':     float('nan'),
                'embedding_low_coverage':    float('nan'),
            })

        self.drift_results = (
            pd.DataFrame(rows)
            .sort_values('drift_magnitude', ascending=False, na_position='last')
            .reset_index(drop=True)
        )

        self.n_emojis_analysed = int(
            (self.drift_results['confidence'] != 'single_period_only').sum()
        )

        top_drifted = self.drift_results[self.drift_results['drift_magnitude'].notna()].head(10)
        if not top_drifted.empty:
            print(f"\n  {'Emoji':<8} {'P1-Sentiment':>13} {'P2-Sentiment':>13} "
                  f"{'Drift':>8} {'Confidence':<18} {'Unstable?':>10}")
            print(f"  {'-'*70}")
            for _, r in top_drifted.iterrows():
                flag = '✓ YES' if r['is_temporally_unstable'] else '✗ NO '
                print(f"  {r['emoji']:<8} {r['period1_sentiment']:>13.4f} "
                      f"{r['period2_sentiment']:>13.4f} {r['drift_magnitude']:>8.4f} "
                      f"{r['confidence']:<18} {flag:>10}")
        print(f"\n  Emojis analysed (common + freq): {self.n_emojis_analysed}")

        return self.drift_results

    def run_lda_topic_modelling(self, n_topics: int | None = None) -> None:
        try:
            import gensim
            import gensim.corpora
            import gensim.models
        except ImportError:
            print("gensim not installed — skipping LDA. Install with: pip install gensim")
            self.lda_topics             = {}
            self.lda_period_proportions = {}
            return

        if n_topics is None:
            n_topics = self.n_lda_topics

        print(f"\n{'='*60}")
        print(f"LDA TOPIC MODELLING  (n_topics={n_topics})")
        print(f"{'='*60}")

        print("Tokenising corpus...")
        self.df['lda_tokens'] = self.df['text'].apply(_demojize_and_tokenise)

        print("Building vocabulary...")
        dictionary = gensim.corpora.Dictionary(self.df['lda_tokens'].tolist())
        dictionary.filter_extremes(no_below=5, no_above=0.5)
        corpus = [dictionary.doc2bow(tokens) for tokens in self.df['lda_tokens']]

        print(f"  Vocabulary size: {len(dictionary):,}  |  Documents: {len(corpus):,}")

        print("Training LDA model...")
        lda_model = gensim.models.LdaModel(
            corpus,
            num_topics=n_topics,
            id2word=dictionary,
            passes=10,
            random_state=self.seed,
            per_word_topics=False,
        )

        self.lda_topics = {
            str(tid): [word for word, _ in lda_model.show_topic(tid, topn=10)]
            for tid in range(n_topics)
        }

        print("Computing per-period topic proportions...")
        self.lda_period_proportions = {}

        for period, period_df in self.df.groupby('period'):
            period_corpus = [
                dictionary.doc2bow(tokens)
                for tokens in period_df['lda_tokens'].tolist()
            ]
            topic_vecs = [
                dict(lda_model.get_document_topics(doc, minimum_probability=0.0))
                for doc in period_corpus
            ]
            self.lda_period_proportions[period] = {
                str(tid): float(np.mean([v.get(tid, 0.0) for v in topic_vecs]))
                for tid in range(n_topics)
            }

        print("\n  Shared topic vocabulary (top 3):")
        for tid in range(min(3, n_topics)):
            words = ', '.join(self.lda_topics[str(tid)])
            print(f"  Topic {tid}: {words}")

        print("\n  Dominant topic per period:")
        for period, props in self.lda_period_proportions.items():
            dominant = max(props, key=lambda k: props[k])
            top_words = ', '.join(self.lda_topics[dominant][:5])
            print(f"  {period:<30} → Topic {dominant}  ({top_words})")

    def compute_embedding_drift(self, embeddings_path: str | None = None) -> None:
        print(f"\n{'='*60}")
        print("COMPUTING EMBEDDING DRIFT")
        print(f"{'='*60}")

        emb_path = None
        if embeddings_path and Path(embeddings_path).exists():
            emb_path = Path(embeddings_path)
        elif Path('data/embeddings.npy').exists():
            emb_path = Path('data/embeddings.npy')

        if emb_path is None:
            print("No ESD embeddings file found — skipping embedding drift analysis.")
            self.embedding_sanity_check   = {"alignment_method": "skipped", "reason": "no_embeddings_file"}
            self.embedding_clipping_stats = None
            return

        print(f"Loading ESD embeddings from: {emb_path}")
        esd_embeddings = np.load(emb_path)

        index_files = [
            Path(str(emb_path).replace('.npy', '_indices.npy')),
            Path(str(emb_path).replace('.npy', '_index.csv')),
        ]
        alignment_method = "index_file" if any(f.exists() for f in index_files) else "positional_first_n"

        esd_df_filtered = self.df[self.df['_source'] == 'esd']
        esd_csv_rows    = len(esd_df_filtered)
        n_emb           = len(esd_embeddings)

        if alignment_method == "positional_first_n":
            print(
                f"WARNING: No index file alongside {emb_path.name}. "
                f"embeddings.npy has {n_emb} rows; ESD after emoji-filter has {esd_csv_rows} rows. "
                f"Using positional first-N alignment."
            )

        esd_df_idx_to_emb_pos = {
            int(df_idx): int(src_idx)
            for df_idx, src_idx in zip(esd_df_filtered.index, esd_df_filtered['_source_row_idx'])
            if int(src_idx) < n_emb
        }

        sample_esd = esd_df_filtered.head(3)
        self.embedding_sanity_check = {
            "alignment_method":         alignment_method,
            "esd_embedding_rows":       n_emb,
            "esd_df_rows_after_filter": esd_csv_rows,
            "sample_aligned_texts":     [
                {
                    "df_index":     int(di),
                    "source_row":   int(si),
                    "text_preview": str(t)[:80],
                }
                for di, si, t in zip(
                    sample_esd.index,
                    sample_esd['_source_row_idx'],
                    sample_esd['text'],
                )
            ],
        }
        for s in self.embedding_sanity_check["sample_aligned_texts"]:
            print(f"  [Sanity] df_idx={s['df_index']} src_row={s['source_row']}  »  {s['text_preview']}")

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            print("sentence-transformers not installed — skipping embedding drift.")
            self.embedding_sanity_check["reason"] = "sentence_transformers_not_installed"
            self.embedding_clipping_stats = None
            return

        bs_df_filtered = self.df[self.df['_source'] == 'bluesky']
        if bs_df_filtered.empty:
            bs_df_filtered = self.df[self.df['period'] == P2]

        print(f"Encoding {len(bs_df_filtered):,} BlueSky/P2 texts with all-MiniLM-L6-v2...")
        model         = SentenceTransformer('all-MiniLM-L6-v2')
        bs_texts      = bs_df_filtered['text'].tolist()
        bs_embeddings = model.encode(bs_texts, batch_size=256, show_progress_bar=True)

        bs_df_idx_to_emb_pos = {
            int(df_idx): pos
            for pos, df_idx in enumerate(bs_df_filtered.index)
        }

        if P1 not in self.partition_sentiments or P2 not in self.partition_sentiments:
            p1, p2 = sorted(self.partition_sentiments.keys())[:2]
        else:
            p1, p2 = P1, P2

        drift_emojis = self.drift_results.loc[
            self.drift_results['drift_magnitude'].notna(), 'emoji'
        ].tolist()

        cos_dist_map: dict = {}
        coverage_map: dict = {}
        total_clipped: int = 0

        print(f"Computing embedding centroids for {len(drift_emojis)} emojis...")
        for emoji in tqdm(drift_emojis, desc="Embedding drift"):
            df_idx_p1   = self.emoji_row_index[emoji][p1]
            emb_pos_p1  = [esd_df_idx_to_emb_pos[i] for i in df_idx_p1 if i in esd_df_idx_to_emb_pos]
            original_p1 = len(df_idx_p1)
            clipped_p1  = original_p1 - len(emb_pos_p1)
            total_clipped += clipped_p1
            cov_p1 = len(emb_pos_p1) / original_p1 if original_p1 > 0 else 0.0
            if not emb_pos_p1:
                continue
            c1 = np.mean(esd_embeddings[emb_pos_p1], axis=0)

            df_idx_p2  = self.emoji_row_index[emoji][p2]
            emb_pos_p2 = [bs_df_idx_to_emb_pos[i] for i in df_idx_p2 if i in bs_df_idx_to_emb_pos]
            if not emb_pos_p2:
                continue
            c2 = np.mean(bs_embeddings[emb_pos_p2], axis=0)

            norm1, norm2 = np.linalg.norm(c1), np.linalg.norm(c2)
            if norm1 == 0 or norm2 == 0:
                continue
            c1 /= norm1
            c2 /= norm2
            cos_dist_map[emoji] = float(1.0 - np.dot(c1, c2))
            coverage_map[emoji] = cov_p1

        self.embedding_clipping_stats = {
            "total_esd_rows_clipped":           int(total_clipped),
            "emojis_with_coverage_below_50pct": int(sum(1 for v in coverage_map.values() if v < 0.5)),
            "min_emoji_coverage":               round(float(min(coverage_map.values())), 4) if coverage_map else None,
        }
        print(f"  ESD rows clipped (out-of-range): {total_clipped}")
        print(f"  Emojis with embedding coverage < 50%: "
              f"{self.embedding_clipping_stats['emojis_with_coverage_below_50pct']}")

        mask = self.drift_results['drift_magnitude'].notna()

        self.drift_results['embedding_cosine_distance'] = self.drift_results['emoji'].map(cos_dist_map)
        self.drift_results['embedding_coverage_p1']     = self.drift_results['emoji'].map(coverage_map)

        self.drift_results.loc[mask, 'embedding_low_coverage'] = (
            self.drift_results.loc[mask, 'embedding_coverage_p1'].fillna(1.0) < 0.5
        )

        self.drift_results.loc[mask, 'is_temporally_unstable'] = (
            (self.drift_results.loc[mask, 'drift_magnitude']
             >= TEMPORAL_THRESHOLDS["min_drift_detectable"])
            | (self.drift_results.loc[mask, 'embedding_cosine_distance']
               >= TEMPORAL_THRESHOLDS["embedding_drift_threshold"])
        )

        try:
            n_esd_sample = min(2500, len(esd_df_filtered))
            n_bs_sample  = min(2500, len(bs_df_filtered))

            esd_sample = esd_df_filtered.sample(n_esd_sample, random_state=self.seed)
            bs_sample  = bs_df_filtered.sample(n_bs_sample,  random_state=self.seed)

            esd_emb_sample = esd_embeddings[
                [esd_df_idx_to_emb_pos[i] for i in esd_sample.index if i in esd_df_idx_to_emb_pos]
            ]
            bs_emb_sample = bs_embeddings[
                [bs_df_idx_to_emb_pos[i] for i in bs_sample.index]
            ]

            if len(esd_emb_sample) > 0 and len(bs_emb_sample) > 0:
                sample_embs = np.vstack([esd_emb_sample, bs_emb_sample])
                sample_lbls = np.array([0] * len(esd_emb_sample) + [1] * len(bs_emb_sample))
                self.silhouette_score = float(
                    silhouette_score(sample_embs, sample_lbls, metric='cosine')
                )
                print(f"  Silhouette score (cosine, n={len(sample_embs)}): {self.silhouette_score:.4f}")
        except Exception as e:
            print(f"  Silhouette computation failed: {e}")
            self.silhouette_score = None

    def mann_kendall_trend(self, series: list) -> dict:
        series = [s for s in series if s is not None and not np.isnan(s)]

        if len(series) < 2:
            return {'trend': 'no trend', 'p_value': None, 'tau': None, 'note': 'insufficient_data'}

        if len(series) < 3:
            if series[-1] > series[0]:
                trend = 'increasing'
            elif series[-1] < series[0]:
                trend = 'decreasing'
            else:
                trend = 'no trend'
            return {
                'trend':   trend,
                'p_value': None,
                'tau':     None,
                'note':    'insufficient_points_for_mk_test_need_3_or_more',
            }

        try:
            import pymannkendall as mk
            result = mk.original_test(series)
            return {
                'trend':   result.trend,
                'p_value': float(result.p),
                'tau':     float(result.Tau),
                'note':    None,
            }
        except ImportError:
            print("pymannkendall not installed — falling back to directional inference.")
            trend = ('increasing' if series[-1] > series[0]
                     else 'decreasing' if series[-1] < series[0] else 'no trend')
            return {'trend': trend, 'p_value': None, 'tau': None, 'note': 'pymannkendall_not_installed'}

    def run_full_analysis(self, embeddings_path: str | None = None) -> dict:
        print(f"\n{'='*60}")
        print("TEMPORAL EMOJI ANALYSIS — RQ6: Does emoji meaning drift over time?")
        print(f"{'='*60}\n")

        self.compute_partition_sentiments()
        self.compute_sentiment_drift()
        self.run_lda_topic_modelling()
        self.compute_embedding_drift(embeddings_path=embeddings_path)

        sorted_periods = sorted(self.partition_sentiments.keys())
        mk_results: dict = {}

        for _, row in self.drift_results[self.drift_results['drift_magnitude'].notna()].iterrows():
            emoji  = row['emoji']
            series = [
                self.partition_sentiments[p].get(emoji, {}).get('sentiment')
                for p in sorted_periods
            ]
            mk_results[emoji] = self.mann_kendall_trend(series)

        stability_col = self.drift_results['is_temporally_unstable'].dropna()

        mk_applicable = any(r['p_value'] is not None for r in mk_results.values())
        n_significant = sum(
            1 for r in mk_results.values()
            if r['p_value'] is not None
            and r['p_value'] <= TEMPORAL_THRESHOLDS["mann_kendall_p_threshold"]
        )

        threshold_checks = {
            "min_emoji_coverage": {
                "value":     round(self.coverage, 4),
                "threshold": TEMPORAL_THRESHOLDS["min_emoji_coverage"],
                "passed":    bool(self.coverage >= TEMPORAL_THRESHOLDS["min_emoji_coverage"]),
            },
            "mann_kendall": {
                "n_significant": int(n_significant),
                "passed": "not_applicable" if not mk_applicable else bool(n_significant > 0),
                "note":   (
                    "Mann-Kendall requires ≥ 3 periods; direction-only used for 2-period comparison"
                    if not mk_applicable else None
                ),
            },
            "embedding_drift": {
                "n_unstable": int(stability_col.sum()),
                "passed":     bool(stability_col.any()),
            },
        }

        print(f"\n{'='*60}")
        print("THRESHOLD CHECKS")
        print(f"{'='*60}")
        for key, val in threshold_checks.items():
            passed = val.get("passed")
            if passed == "not_applicable":
                symbol = "N/A"
            elif passed:
                symbol = "✓"
            else:
                symbol = "✗"
            print(f"  {key:<25}  {symbol}")
            if val.get("note"):
                print(f"    ↳ {val['note']}")

        return {
            'drift_results':          self.drift_results,
            'mk_results':             mk_results,
            'lda_topics':             self.lda_topics,
            'lda_period_proportions': self.lda_period_proportions,
            'threshold_checks':       threshold_checks,
            'silhouette_score':       self.silhouette_score,
        }

    def save_results(self, output_dir: str = "emoji_temporal/results") -> None:
        os.makedirs(output_dir, exist_ok=True)
        print(f"\n{'='*60}")
        print(f"SAVING RESULTS → {output_dir}/")
        print(f"{'='*60}")

        csv_path = os.path.join(output_dir, "temporal_drift_results.csv")
        col_order = [
            'emoji', 'period1_sentiment', 'period2_sentiment', 'drift_magnitude',
            'embedding_cosine_distance', 'embedding_coverage_p1', 'embedding_low_coverage',
            'confidence', 'is_temporally_unstable', 'period1_sarcasm_rate', 'period2_sarcasm_rate',
        ]
        cols_present = [c for c in col_order if c in self.drift_results.columns]
        self.drift_results[cols_present].to_csv(csv_path, index=False)
        print(f"  ✓ temporal_drift_results.csv  ({len(self.drift_results)} rows)")

        lda_path = os.path.join(output_dir, "lda_topic_proportions.json")
        lda_payload = {
            "shared_topics":      self.lda_topics or {},
            "period_proportions": self.lda_period_proportions or {},
        }
        with open(lda_path, 'w', encoding='utf-8') as f:
            json.dump(lda_payload, f, indent=2, default=_convert, ensure_ascii=False)
        print(f"  ✓ lda_topic_proportions.json")

        period_counts = {
            str(p): int(cnt)
            for p, cnt in self.df['period'].value_counts().items()
        }

        n_unstable = int(self.drift_results['is_temporally_unstable'].dropna().sum())

        summary = {
            "timestamp":             datetime.now().isoformat(),
            "period_counts":         period_counts,
            "n_emojis_analysed":     self.n_emojis_analysed,
            "n_unstable_emojis":     n_unstable,
            "n_excluded_below_freq": self.n_excluded_below_freq,
            "p1_exclusive_count":    self.p1_exclusive_count,
            "p2_exclusive_count":    self.p2_exclusive_count,
            "coverage_fraction":     round(self.coverage, 4),
            "coverage_definition":   "fraction of p1-qualifying emojis (count>=min_emoji_freq) appearing in p2",
            "silhouette_score":      self.silhouette_score,
            "min_emoji_freq":        self.min_emoji_freq,
            "n_lda_topics":          self.n_lda_topics,
            "thresholds":            TEMPORAL_THRESHOLDS,
            "threshold_checks":      {},
            "mann_kendall_note":     (
                "Mann-Kendall requires ≥ 3 time periods. "
                "For 2-period comparison, direction is inferred directly from "
                "the sign of (period2_sentiment − period1_sentiment). "
                "Statistical significance (p-value, tau) cannot be computed."
            ),
            "embedding_alignment_sanity_check": self.embedding_sanity_check,
            "embedding_clipping":               self.embedding_clipping_stats,
        }

        if self.drift_results is not None:
            stability_col = self.drift_results['is_temporally_unstable'].dropna()
            summary["threshold_checks"] = {
                "min_emoji_coverage": {
                    "value":     round(self.coverage, 4),
                    "threshold": TEMPORAL_THRESHOLDS["min_emoji_coverage"],
                    "passed":    bool(self.coverage >= TEMPORAL_THRESHOLDS["min_emoji_coverage"]),
                },
                "embedding_drift": {
                    "n_unstable": int(stability_col.sum()),
                    "passed":     bool(stability_col.any()),
                },
                "mann_kendall": {
                    "passed": "not_applicable",
                    "note":   "Mann-Kendall requires ≥ 3 periods",
                },
            }

        summary_path = os.path.join(output_dir, "temporal_summary.json")
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, default=_convert, ensure_ascii=False)
        print(f"  ✓ temporal_summary.json")

        try:
            self._plot_sentiment_drift(output_dir)
        except Exception as e:
            print(f"  ✗ sentiment_drift_barplot.png failed: {e}")

        try:
            self._plot_embedding_drift(output_dir)
        except Exception as e:
            print(f"  ✗ embedding_drift_scatter.png failed: {e}")

        print(f"\nAll results saved to: {output_dir}/")

    def _plot_sentiment_drift(self, output_dir: str) -> None:
        df_plot = self.drift_results[self.drift_results['drift_magnitude'].notna()].copy()
        if df_plot.empty:
            print("  ✗ sentiment_drift_barplot.png: no drift data.")
            return

        top20 = df_plot.nlargest(20, 'drift_magnitude')

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        ax     = axes[0]
        colors = ['#e74c3c' if u else '#3498db' for u in top20['is_temporally_unstable'].fillna(False)]
        y_pos  = range(len(top20))
        ax.barh(y_pos, top20['drift_magnitude'], color=colors, alpha=0.8, edgecolor='black', linewidth=0.4)
        ax.set_yticks(list(y_pos))
        ax.set_yticklabels(top20['emoji'].tolist(), fontsize=13)
        ax.axvline(TEMPORAL_THRESHOLDS["min_drift_detectable"], color='black',
                   linestyle='--', alpha=0.6, linewidth=1.2)
        ax.set_xlabel('Drift Magnitude (|Δ VADER compound|)', fontsize=11)
        ax.set_title('Top-20 Emojis by Sentiment Drift', fontsize=12)
        ax.invert_yaxis()

        patch_unstable = mpatches.Patch(color='#e74c3c', label='Temporally Unstable')
        patch_stable   = mpatches.Patch(color='#3498db', label='Stable')
        ax.legend(handles=[patch_unstable, patch_stable], fontsize=10)

        ax2 = axes[1]
        ax2.scatter(
            df_plot['period1_sentiment'], df_plot['period2_sentiment'],
            s=50, alpha=0.6, edgecolors='black', linewidths=0.4,
            c=['#e74c3c' if u else '#3498db' for u in df_plot['is_temporally_unstable'].fillna(False)],
        )
        lim_min = min(df_plot['period1_sentiment'].min(), df_plot['period2_sentiment'].min()) - 0.05
        lim_max = max(df_plot['period1_sentiment'].max(), df_plot['period2_sentiment'].max()) + 0.05
        ax2.plot([lim_min, lim_max], [lim_min, lim_max], 'k--', alpha=0.3, linewidth=1.2)
        ax2.set_xlim(lim_min, lim_max)
        ax2.set_ylim(lim_min, lim_max)
        ax2.set_xlabel('Period 1 (Historical) Sentiment', fontsize=11)
        ax2.set_ylabel('Period 2 (Contemporary) Sentiment', fontsize=11)
        ax2.set_title('Sentiment Shift: Historical → Contemporary', fontsize=12)

        top10 = df_plot.nlargest(10, 'drift_magnitude')
        for _, r in top10.iterrows():
            ax2.annotate(
                r['emoji'],
                (r['period1_sentiment'], r['period2_sentiment']),
                textcoords="offset points", xytext=(4, 4), fontsize=11,
            )

        plt.tight_layout()
        path = os.path.join(output_dir, "sentiment_drift_barplot.png")
        fig.savefig(path, dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f"  ✓ sentiment_drift_barplot.png")

    def _plot_embedding_drift(self, output_dir: str) -> None:
        if self.drift_results is None:
            return

        df_plot = self.drift_results[
            self.drift_results['drift_magnitude'].notna() &
            self.drift_results['embedding_cosine_distance'].notna()
        ].copy()

        if df_plot.empty:
            print("  ✗ embedding_drift_scatter.png: no embedding data.")
            return

        fig, ax = plt.subplots(figsize=(10, 8))

        colors = ['#e74c3c' if u else '#3498db'
                  for u in df_plot['is_temporally_unstable'].fillna(False)]

        ax.scatter(
            df_plot['drift_magnitude'],
            df_plot['embedding_cosine_distance'],
            s=50, alpha=0.6, edgecolors='black', linewidths=0.4,
            c=colors,
        )

        ax.axhline(TEMPORAL_THRESHOLDS["embedding_drift_threshold"],
                   color='black', linestyle='--', alpha=0.5, linewidth=1.2)
        ax.axvline(TEMPORAL_THRESHOLDS["min_drift_detectable"],
                   color='gray', linestyle=':', alpha=0.5, linewidth=1.2)

        top10 = df_plot.nlargest(10, 'embedding_cosine_distance')
        for _, r in top10.iterrows():
            ax.annotate(
                r['emoji'],
                (r['drift_magnitude'], r['embedding_cosine_distance']),
                textcoords="offset points", xytext=(4, 4), fontsize=11,
            )

        ax.set_xlabel('Sentiment Drift Magnitude (|Δ VADER compound|)', fontsize=11)
        ax.set_ylabel('Embedding Cosine Distance (1 − cos(c₁, c₂))', fontsize=11)
        ax.set_title('Emoji Temporal Stability: Sentiment vs. Semantic Drift', fontsize=12)

        patch_unstable = mpatches.Patch(color='#e74c3c', label='Temporally Unstable')
        patch_stable   = mpatches.Patch(color='#3498db', label='Stable')
        ax.legend(handles=[
            patch_unstable,
            patch_stable,
            plt.Line2D([0], [0], color='black', linestyle='--', label='Embedding thr.'),
            plt.Line2D([0], [0], color='gray',  linestyle=':',  label='Sentiment thr.'),
        ], fontsize=10, loc='upper left')

        plt.tight_layout()
        path = os.path.join(output_dir, "embedding_drift_scatter.png")
        fig.savefig(path, dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f"  ✓ embedding_drift_scatter.png")
