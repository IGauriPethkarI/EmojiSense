import pandas as pd


class Preprocess:
    def __init__(self, data_path, labels_path):
        self.data = pd.read_csv(data_path)
        self.labels = pd.read_csv(labels_path)

    def preprocess_dataframe(self):
        self.data.drop(columns=["Unnamed: 1"], inplace=True)
        self.labels.rename(columns={"Comments": "label"}, inplace=True)
        self.data = pd.concat([self.data, self.labels], axis=1)

        return self.data
