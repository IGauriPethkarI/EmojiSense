import re
import emoji

from constants.constants import SKIN_TONE_MODIFIERS, VARIATION_SELECTOR


class NormaliseText:
    def __init__(self, text):
        self.text = text

    @staticmethod
    def regex_preprocessing(text):
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = re.sub(r"http\S+|www\S+", "", text)
        text = re.sub(r"@\w+", "", text)
        text = re.sub(r"#(\w+)", r"\1", text)
        text = re.sub(r"\s+", " ", text).strip()

        return text

    def is_english(self, text):
        """
        Keep tweets with >= 85% ASCII alphabetic characters.
        """
        if not isinstance(text, str) or len(text) == 0:
            return False
        alpha_chars = sum(1 for c in text if c.isalpha())
        if alpha_chars == 0:
            return False
        ascii_alpha = sum(1 for c in text if c.isascii() and c.isalpha())
        return (ascii_alpha / alpha_chars) >= 0.85

    def extract_emojis(self, text):
        """
        Return a list of normalized (variant-free) emojis from the raw text.
        Skin-tone modifiers and variation selectors are removed so equivalent
        variants map to a single canonical form.
        """
        if not isinstance(text, str):
            return []

        raw_emojis = [e["emoji"] for e in emoji.emoji_list(text)]
        normalized = []
        for em in raw_emojis:
            base = "".join(c for c in em if self.normalize_emoji(c))
            if base:
                normalized.append(base)
        return normalized

    def normalize_emoji(self, char):
        """
        Strip skin-tone modifiers and variation selectors from an emoji.
        """
        return char not in SKIN_TONE_MODIFIERS and char != VARIATION_SELECTOR

    def normalise_text(self):
        self.text["clean_text"] = self.text["Comments"].apply(self.regex_preprocessing)

        self.text["clean_text"] = self.text["clean_text"].apply(
            lambda t: emoji.replace_emoji(t, replace="").strip()
        )
        self.text["clean_text"] = self.text["clean_text"].apply(
            lambda t: re.sub(r"\s+", " ", t).strip()
        )

        print(f"Before language filter: {len(self.text)} tweets")
        self.text = self.text[
            self.text["clean_text"].apply(self.is_english)
        ].reset_index(drop=True)
        print(f"After language filter:  {len(self.text)} tweets")

        self.text["emojis"] = self.text["Comments"].apply(self.extract_emojis)
        self.text["emoji_count"] = self.text["emojis"].apply(len)
        self.text["primary_emoji"] = self.text["emojis"].apply(
            lambda lst: lst[0] if lst else None
        )

        print(f"Before emoji filter: {len(self.text)} tweets")
        self.text = self.text[self.text["emoji_count"] > 0].reset_index(drop=True)
        print(f"After emoji filter:  {len(self.text)} tweets")

        return self.text
