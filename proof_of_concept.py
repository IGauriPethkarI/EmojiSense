import os
from dotenv import load_dotenv
import praw
from atproto import Client
import pandas as pd
import emoji
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from collections import Counter
import re

REDDIT_CLIENT_ID = 'YOUR_REDDIT_CLIENT_ID'
REDDIT_CLIENT_SECRET = 'YOUR_REDDIT_CLIENT_SECRET'
REDDIT_USER_AGENT = 'SarcasmScraper/1.0'

BLUESKY_HANDLE = os.getenv('BLUESKY_HANDLE')
BLUESKY_APP_PASSWORD = os.getenv('BLUESKY_APP_PASSWORD')

def scrape_reddit_rigorous(limit=200):
    print("Scraping Reddit using '/s' distant supervision...")
    try:
        reddit = praw.Reddit(client_id=REDDIT_CLIENT_ID, 
                             client_secret=REDDIT_CLIENT_SECRET, 
                             user_agent=REDDIT_USER_AGENT)
        data = []
        for comment in reddit.subreddit('politics+AskReddit+news').comments(limit=limit):
            text = comment.body
            if isinstance(text, str):
                text_lower = text.lower().strip()
                
                # Sarcastic Data: Look for /s, but remove it for training
                if text_lower.endswith('/s'):
                    clean_text = text.rsplit('/s', 1)[0].strip()
                    if len(clean_text) > 10: 
                        data.append({'text': clean_text, 'label': 1})
                
                # Normal Data: Ensure no accidental sarcasm tags exist
                elif '/s' not in text_lower and 'sarcasm' not in text_lower:
                    if len(text) > 10:
                        data.append({'text': text.strip(), 'label': 0})
        return pd.DataFrame(data)
    except Exception as e:
        print(f"Reddit scraping failed: {e}")
        return pd.DataFrame(columns=['text', 'label'])

def scrape_bluesky_rigorous(limit=500):
    print("Scraping Bluesky using creative distant supervision...")
    try:
        client = Client()
        client.login(BLUESKY_HANDLE, BLUESKY_APP_PASSWORD)
        
        sarcastic_triggers = ['#not', '#irony', '🙃']
        normal_triggers = ['today', 'the', 'thinking'] 
        data = []
        
        # 1. Gather Sarcastic Data
        for trigger in sarcastic_triggers:
            res = client.app.bsky.feed.search_posts({'q': trigger, 'limit': limit // len(sarcastic_triggers)})
            for p in res.posts:
                raw_text = p.record.text
                clean_text = raw_text.replace(trigger, '').replace(trigger.upper(), '').strip()
                if len(clean_text) > 10:
                    data.append({'text': clean_text, 'label': 1})

        # 2. Gather Normal Data
        for trigger in normal_triggers:
            res = client.app.bsky.feed.search_posts({'q': trigger, 'limit': limit // len(normal_triggers)})
            for p in res.posts:
                raw_text = p.record.text.lower()
                if not any(t in raw_text for t in sarcastic_triggers + ['#sarcasm', '/s']):
                    if len(raw_text) > 10:
                        data.append({'text': p.record.text.strip(), 'label': 0})
        return pd.DataFrame(data)
    except Exception as e:
        print(f"Bluesky scraping failed: {e}")
        return pd.DataFrame(columns=['text', 'label'])

def tokenize_and_extract(text):
    text = str(text).lower()
    emojis_in_text = [c for c in text if c in emoji.EMOJI_DATA]
    text_no_emoji = emoji.replace_emoji(text, replace=' ')
    words = re.findall(r'\b\w+\b', text_no_emoji)
    return words + emojis_in_text

class SarcasmDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=50):
        self.labels = torch.tensor(labels, dtype=torch.float32)
        self.sequences = []
        for text in texts:
            tokens = tokenize_and_extract(text)
            seq = [vocab.get(t, vocab['<UNK>']) for t in tokens][:max_len]
            seq += [vocab['<PAD>']] * (max_len - len(seq))
            self.sequences.append(seq)
        self.sequences = torch.tensor(self.sequences, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]

class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super(Attention, self).__init__()
        self.attention = nn.Linear(hidden_dim * 2, 1, bias=False)

    def forward(self, gru_outputs):
        attn_weights = F.softmax(self.attention(gru_outputs), dim=1)
        context_vector = torch.sum(attn_weights * gru_outputs, dim=1)
        return context_vector

class SarcasmModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=100, hidden_dim=64):
        super(SarcasmModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.attention = Attention(hidden_dim)
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x):
        embedded = self.embedding(x)
        gru_out, _ = self.gru(embedded)
        context = self.attention(gru_out)
        return torch.sigmoid(self.fc(context))

if __name__ == "__main__":
    dataset_filename = "sarcasm_dataset.csv"
    
    # 1. Fetch Data (Load from disk if it exists, otherwise scrape)
    if os.path.exists(dataset_filename):
        print(f"Found existing dataset. Loading {dataset_filename}...")
        df = pd.read_csv(dataset_filename)
        # Ensure text is treated as strings and drop empty rows
        df['text'] = df['text'].astype(str)
        df = df.dropna().sample(frac=1).reset_index(drop=True)
    else:
        print("No local dataset found. Starting scrapers...")
        # df_reddit = scrape_reddit_rigorous(limit=200)
        df_bluesky = scrape_bluesky_rigorous(limit=300)
        
        # df = pd.concat([df_reddit, df_bluesky]).dropna().sample(frac=1).reset_index(drop=True)
        df = pd.concat([df_bluesky]).dropna().sample(frac=1).reset_index(drop=True)

        if len(df) < 20:
            print("Not enough data scraped. Please check API credentials and limits.")
            exit()
            
        # SAVE THE DATASET TO YOUR HARD DRIVE
        df.to_csv(dataset_filename, index=False)
        print(f"\nSuccessfully scraped and saved {len(df)} posts to '{dataset_filename}'.")
        
    print(f"Dataset ready with {len(df)} posts. Building vocabulary...")
    
    # ... [The rest of the script continues exactly as before with Step 2. Build Vocabulary] ...
    # 2. Build Vocabulary
    all_tokens = []
    for text in df['text']:
        all_tokens.extend(tokenize_and_extract(text))
    
    vocab = {'<PAD>': 0, '<UNK>': 1}
    for word, _ in Counter(all_tokens).most_common(5000):
        if word not in vocab:
            vocab[word] = len(vocab)
            
    # 3. Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(df['text'].values, df['label'].values, test_size=0.2, random_state=42)
    
    train_loader = DataLoader(SarcasmDataset(X_train, y_train, vocab), batch_size=16, shuffle=True)
    test_dataset = SarcasmDataset(X_test, y_test, vocab)
    X_test_tensor, y_test_tensor = test_dataset.sequences, test_dataset.labels
    
    # 4. Initialize Model
    model = SarcasmModel(vocab_size=len(vocab))
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # 5. Training Loop
    print("\n--- Starting Training ---")
    epochs = 10
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for seqs, labels in train_loader:
            optimizer.zero_grad()
            predictions = model(seqs).squeeze()
            if predictions.dim() == 0: predictions = predictions.unsqueeze(0)
            loss = criterion(predictions, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs} | Training Loss: {total_loss/len(train_loader):.4f}")
        
    # 6. Evaluation Loop
    print("\n--- Evaluating on Test Data ---")
    model.eval()
    with torch.no_grad():
        test_preds = model(X_test_tensor).squeeze()
        if test_preds.dim() == 0: test_preds = test_preds.unsqueeze(0)
        test_preds_binary = (test_preds > 0.5).float()
        
        print(f"Accuracy: {accuracy_score(y_test_tensor, test_preds_binary):.4f}")
        print("\nDetailed Classification Report:")
        print(classification_report(y_test_tensor, test_preds_binary, target_names=["Normal (0)", "Sarcastic (1)"]))