import argparse
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from emoji_temporal.temporal_analysis import TemporalEmojiAnalyser


def parse_args():
    parser = argparse.ArgumentParser(
        description="RQ6: Temporal Emoji Drift Analysis — ESD (historical) vs BlueSky (contemporary)"
    )
    parser.add_argument(
        "--esd_path",
        required=True,
        help="Path to ESD preprocessed CSV (emoji_semantics/esd_text_preprocessed.csv)",
    )
    parser.add_argument(
        "--bluesky_sarcastic",
        default=None,
        help="Path to BlueSky sarcastic posts CSV (context_sarcastic.csv)",
    )
    parser.add_argument(
        "--bluesky_normal",
        default=None,
        help="Path to BlueSky normal posts CSV (context_normal.csv)",
    )
    parser.add_argument(
        "--parquet_path",
        default=None,
        help="Path to a parquet file with timestamps (Scenario A alternative to BlueSky CSVs)",
    )
    parser.add_argument(
        "--embeddings_path",
        default=None,
        help="Path to ESD embeddings .npy file (default: data/embeddings.npy if present)",
    )
    parser.add_argument(
        "--stability_path",
        default=None,
        help="Path to emoji stability prior CSV (optional)",
    )
    parser.add_argument(
        "--output_dir",
        default="emoji_temporal/results",
        help="Directory for output files (default: emoji_temporal/results)",
    )
    parser.add_argument(
        "--n_topics",
        type=int,
        default=10,
        help="Number of LDA topics (default: 10)",
    )
    parser.add_argument(
        "--min_emoji_freq",
        type=int,
        default=15,
        help="Minimum per-period emoji frequency for drift analysis (default: 15)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    bluesky_paths = [p for p in [args.bluesky_sarcastic, args.bluesky_normal] if p]

    if not bluesky_paths and not args.parquet_path:
        print(
            "ERROR: Provide at least one BlueSky CSV (--bluesky_sarcastic / --bluesky_normal) "
            "or a parquet file with timestamps (--parquet_path).",
            file=sys.stderr,
        )
        sys.exit(1)

    analyser = TemporalEmojiAnalyser(
        min_emoji_freq=args.min_emoji_freq,
        n_lda_topics=args.n_topics,
        seed=args.seed,
    )

    analyser.load_data(
        esd_path=args.esd_path,
        bluesky_paths=bluesky_paths if bluesky_paths else None,
        parquet_path=args.parquet_path,
        stability_path=args.stability_path,
    )

    analyser.run_full_analysis(embeddings_path=args.embeddings_path)

    analyser.save_results(output_dir=args.output_dir)


if __name__ == "__main__":
    main()
