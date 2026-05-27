import pandas as pd
import glob
from transformers import pipeline
from tqdm import tqdm

print("Downloading and loading RoBERTa Sarcasm/Irony detector...")
# device=0 uses GPU for massive speedups. Set to -1 if you only have a CPU.
sarcasm_pipeline = pipeline(
    "text-classification",
    model="cardiffnlp/twitter-roberta-base-irony",
    device=0
)

output_file = "bert_annotated_sarcasm.csv"

# Glob finds all files matching this exact naming pattern
# Adjust the string if you named your scraper outputs differently!
chunk_pattern = "general_bsky_posts_part*.csv"
all_chunk_files = glob.glob(chunk_pattern)

if not all_chunk_files:
    print(f"Error: No files found matching '{chunk_pattern}'.")
    print("Make sure the scraper finished and the files are in this exact folder.")
    exit()

print(f"Found {len(all_chunk_files)} chunk files. Combining them...")

# Read every CSV file found and concatenate them into one master DataFrame
df = pd.concat((pd.read_csv(f) for f in all_chunk_files), ignore_index=True)

# Drop any empty rows or accidental exact duplicates from the scraping process
df = df.dropna(subset=['text']).drop_duplicates(subset=['text']).reset_index(drop=True)

print(f"Annotating {len(df)} unique posts. This might take a moment...")

# Tqdm gives you a nice progress bar
tqdm.pandas()


def get_sarcasm_label(text):
    try:
        # The pipeline returns a list like: [{'label': 'irony', 'score': 0.98}]
        result = sarcasm_pipeline(str(text)[:512], truncation=True)[0]

        # We only want to label it as sarcastic if the model is very confident (> 80%)
        if result['label'] == 'irony' and result['score'] > 0.80:
            return 1
        elif result['label'] == 'non_irony' and result['score'] > 0.80:
            return 0
        else:
            return -1  # Mark as uncertain to drop later
    except Exception as e:
        return -1


# Apply the model to every row
df['label'] = df['text'].progress_apply(get_sarcasm_label)

# Drop the rows where the model wasn't confident (-1)
df_clean = df[df['label'] != -1].reset_index(drop=True)

df_clean.to_csv(output_file, index=False)
print(f"\nSuccess! Filtered down to {len(df_clean)} highly confident labels.")
print(df_clean.head())