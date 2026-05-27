import nltk

from constants.constants import NLTK_DOWNLOAD_LIST


class UtilityDownload:
    def __init__(self):
        pass

    @staticmethod
    def download_nltk_if_missing():
        for download_pack in NLTK_DOWNLOAD_LIST:
            try:
                nltk.data.find(download_pack[0])
            except LookupError:
                nltk.download(download_pack[1])
