import pandas as pd
import emoji

from nltk import pos_tag
from nltk.tokenize import word_tokenize, sent_tokenize
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
from scipy.stats import chi2_contingency
import pymannkendall as mk

from constants.constants import COMPLEX_PUNCT
from helpers.downloads import UtilityDownload


class EmojiPositionalAndProxyAnalyser:
    def __init__(self, df):
        self.df = df
        self.vader = SentimentIntensityAnalyzer()
        self.utd = UtilityDownload()

    def get_emoji_positions(self, raw_text):
        """
        For each emoji in the raw tweet return its character index, normalised
        relative position [0,1], and a positional label: 'start', 'middle', 'end'.
        Boundaries: start = first 20%, end = last 20%, middle = everything between.
        """
        if not isinstance(raw_text, str):
            return []
        entries = emoji.emoji_list(raw_text)
        n = len(raw_text)
        results = []
        for e in entries:
            char_idx = e["match_start"]
            rel = char_idx / n if n > 0 else 0
            if rel <= 0.20:
                label = "start"
            elif rel >= 0.80:
                label = "end"
            else:
                label = "middle"
            results.append(
                {
                    "emoji": e["emoji"],
                    "char_idx": char_idx,
                    "rel_pos": round(rel, 4),
                    "position": label,
                }
            )
        return results

    def classify_primary_position(self, raw_text):
        positions = self.get_emoji_positions(raw_text)
        return positions[0]["position"] if positions else None

    def get_pos_context(self, clean_text, raw_text):
        """
        Tokenise clean_text and POS-tag it.  For each token that *immediately
        neighbours* an emoji position in raw_text, record its POS tag.
        Returns the POS tag of the token just before the first emoji (if any),
        which indicates substitutive vs. additive placement.
        """
        if not isinstance(clean_text, str) or not isinstance(raw_text, str):
            return None, []
        tokens = word_tokenize(clean_text)
        tags = pos_tag(tokens)
        emoji_entries = emoji.emoji_list(raw_text)
        if not emoji_entries or not tokens:
            return None, tags

        first_emoji_char = emoji_entries[0]["match_start"]

        char_count = 0
        pre_emoji_pos_tag = None
        for tok, tag in tags:
            char_count += len(tok) + 1
            if char_count >= first_emoji_char:
                pre_emoji_pos_tag = tag
                break
        return pre_emoji_pos_tag, tags

    def is_substitutive(self, pre_emoji_pos_tag):
        """
        Heuristic: if the token immediately before the emoji is NOT punctuation,
        a conjunction, or a determiner, the emoji likely substitutes a sentiment
        word rather than decorating existing text.
        """
        if pre_emoji_pos_tag is None:
            return None
        non_substitutive = {"CC", "DT", "IN", "TO", ",", ".", ":", "LS"}
        return pre_emoji_pos_tag not in non_substitutive

    def vader_sentiment(self, text):
        if not isinstance(text, str) or text.strip() == "":
            return {"neg": None, "neu": None, "pos": None, "compound": None}
        scores = self.vader.polarity_scores(text)
        return scores

    def vader_label(self, compound):
        if compound is None:
            return None
        if compound >= 0.05:
            return "positive"
        if compound <= -0.05:
            return "negative"
        return "neutral"

    def textblob_sentiment(self, text):
        if not isinstance(text, str) or text.strip() == "":
            return {"polarity": None, "subjectivity": None}
        tb = TextBlob(text)
        return {
            "polarity": round(tb.sentiment.polarity, 4),
            "subjectivity": round(tb.sentiment.subjectivity, 4),
        }

    def token_level_sentiment(self, clean_text):
        """
        Run VADER on each sentence within the tweet (token-level proxy).
        Returns a list of {sentence, compound} dicts.
        """
        if not isinstance(clean_text, str):
            return []
        sentences = sent_tokenize(clean_text)
        return [
            {"sentence": s, "compound": self.vader.polarity_scores(s)["compound"]}
            for s in sentences
        ]

    def reading_load(self, raw_text):
        """
        Returns:
        - chars_before_first_emoji  : character length of text preceding first emoji
        - words_before_first_emoji  : word count preceding first emoji
        - complex_punct_count       : count of semicolons, colons, em-dashes, ellipses
        - has_complex_punct         : boolean flag
        """
        if not isinstance(raw_text, str):
            return {
                "chars_before_first_emoji": None,
                "words_before_first_emoji": None,
                "complex_punct_count": 0,
                "has_complex_punct": False,
            }
        entries = emoji.emoji_list(raw_text)
        if entries:
            first_pos = entries[0]["match_start"]
            pre_text = raw_text[:first_pos].strip()
        else:
            pre_text = raw_text.strip()
        chars_before = len(pre_text)
        words_before = len(pre_text.split()) if pre_text else 0

        complex_count = sum(raw_text.count(p) for p in COMPLEX_PUNCT)
        return {
            "chars_before_first_emoji": chars_before,
            "words_before_first_emoji": words_before,
            "complex_punct_count": complex_count,
            "has_complex_punct": complex_count > 0,
        }

    def analyse(self):

        self.utd.download_nltk_if_missing()

        print("Running positional classification…")
        self.df["emoji_position_detail"] = self.df["Comments"].apply(
            self.get_emoji_positions
        )
        self.df["primary_emoji_position"] = self.df["Comments"].apply(
            self.classify_primary_position
        )

        print("Running POS tagging…")
        pos_results = self.df.apply(
            lambda r: self.get_pos_context(r["clean_text"], r["Comments"]), axis=1
        )
        self.df["pre_emoji_pos_tag"] = pos_results.apply(lambda x: x[0])
        self.df["pos_tags"] = pos_results.apply(lambda x: x[1])
        self.df["is_substitutive"] = self.df["pre_emoji_pos_tag"].apply(
            self.is_substitutive
        )

        print("Running document-level sentiment (VADER)…")
        vader_scores = self.df["clean_text"].apply(self.vader_sentiment)
        self.df["vader_neg"] = vader_scores.apply(lambda x: x["neg"])
        self.df["vader_neu"] = vader_scores.apply(lambda x: x["neu"])
        self.df["vader_pos"] = vader_scores.apply(lambda x: x["pos"])
        self.df["vader_compound"] = vader_scores.apply(lambda x: x["compound"])
        self.df["vader_label"] = self.df["vader_compound"].apply(self.vader_label)

        print("Running document-level sentiment (TextBlob)…")
        tb_scores = self.df["clean_text"].apply(self.textblob_sentiment)
        self.df["tb_polarity"] = tb_scores.apply(lambda x: x["polarity"])
        self.df["tb_subjectivity"] = tb_scores.apply(lambda x: x["subjectivity"])

        print("Running token/sentence-level sentiment…")
        self.df["sentence_sentiments"] = self.df["clean_text"].apply(
            self.token_level_sentiment
        )

        print("Computing reading load proxies…")
        rl = self.df["Comments"].apply(self.reading_load)
        self.df["chars_before_emoji"] = rl.apply(
            lambda x: x["chars_before_first_emoji"]
        )
        self.df["words_before_emoji"] = rl.apply(
            lambda x: x["words_before_first_emoji"]
        )
        self.df["complex_punct_count"] = rl.apply(lambda x: x["complex_punct_count"])
        self.df["has_complex_punct"] = rl.apply(lambda x: x["has_complex_punct"])

        emoji_sentiment_pairs = (
            self.df.explode("emojis")
            .rename(columns={"emojis": "emoji_token"})[
                [
                    "emoji_token",
                    "vader_compound",
                    "vader_label",
                    "tb_polarity",
                    "primary_emoji_position",
                    "label",
                ]
            ]
            .dropna(subset=["emoji_token"])
        )

        positional_summary = (
            self.df.groupby("primary_emoji_position")
            .agg(
                count=("Comments", "size"),
                mean_vader=("vader_compound", "mean"),
                mean_tb_polarity=("tb_polarity", "mean"),
                mean_words_before=("words_before_emoji", "mean"),
                pct_complex_punct=("has_complex_punct", "mean"),
                pct_substitutive=("is_substitutive", "mean"),
            )
            .round(4)
            .reset_index()
        )

        print("\n── Positional distribution summary ──")
        print(positional_summary.to_string(index=False))

        print(f"\nTotal tweets analysed : {len(self.df)}")
        print(f"Emoji–sentiment pairs : {len(emoji_sentiment_pairs)}")

    def chi_square_tests(self):
        """Chi-square: position x sarcasm, position x vader_label."""
        results = {}
        for pair_name, col_a, col_b in [
            ('position_x_sarcasm', 'primary_emoji_position', 'label'),
            ('position_x_vader', 'primary_emoji_position', 'vader_label'),
        ]:
            ct = pd.crosstab(self.df[col_a], self.df[col_b])
            chi2, p, dof, _ = chi2_contingency(ct)
            n = ct.values.sum()
            k = min(ct.shape)
            cramers_v = (chi2 / (n * (k - 1))) ** 0.5 if n * (k - 1) > 0 else 0
            results[pair_name] = {
                'chi2': round(chi2, 4),
                'p_value': p,
                'dof': dof,
                'cramers_v': round(cramers_v, 4),
            }
        return results

    def mann_kendall_trend(self):
        """Mann-Kendall on VADER compound sorted by reading load."""
        ordered = self.df.sort_values('words_before_emoji')['vader_compound'].values
        result = mk.original_test(ordered)
        return {
            'tau': round(result.Tau, 4),
            'p_value': result.p,
            'trend': result.trend,
        }
