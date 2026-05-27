import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

BASE_DIR = Path(__file__).parent.parent

from helpers.preprocess import Preprocess
from helpers.normalisation import NormaliseText
from positional_and_proxy_analyser import EmojiPositionalAndProxyAnalyser

if __name__ == "__main__":
    p = Preprocess(
        BASE_DIR / "data" / "raw_content.csv", BASE_DIR / "data" / "labels.csv"
    )
    preprocessed_text = p.preprocess_dataframe()

    n = NormaliseText(preprocessed_text)
    normalised_text = n.normalise_text()

    epp = EmojiPositionalAndProxyAnalyser(normalised_text)

    epp.analyse()
