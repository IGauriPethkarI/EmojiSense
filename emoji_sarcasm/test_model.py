import torch
import torch.nn.functional as F
from emoji_sarcasm.features import UnifiedFeatureExtractor
from emoji_sarcasm.model import UnifiedGEMAModel
import argparse

def run_test(text, model_path=None, device='cpu'):
    print(f"\n--- Testing Unified Sarcasm Model ---")
    print(f"Input Text: \"{text}\"")
    
    # 1. Feature Extraction
    fe = UnifiedFeatureExtractor()
    clean, emoji_f, struct_f = fe.extract_features(text)
    
    # Word IDs (simplified for testing)
    import re
    # We'd ideally load the vocab from training, but for a standalone test 
    # we'll use a placeholder or assume a standard vocab if available.
    # For now, let's just show the features.
    print(f"\n[Features]")
    print(f"  Cleaned text: {clean}")
    print(f"  Emoji signals: {emoji_f}")
    print(f"  Structural:    {struct_f}")
    
    # 2. Model Forward Pass
    # Note: This uses randomly initialized weights unless model_path is provided
    # Vocabulary size should match the one used during training.
    # Defaulting to 10000 as per unified_train's build_vocab default.
    model = UnifiedGEMAModel(vocab_size=10000).to(device)
    if model_path:
        print(f"Loading weights from {model_path}...")
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        print("Warning: No model weights provided. Using randomly initialized model for architecture verification.")
    
    model.eval()
    
    # Pre-process inputs
    dummy_vocab = {"<PAD>": 0, "<UNK>": 1} # Minimal vocab for example
    tokens = re.findall(r'\w+', clean.lower())
    word_ids = torch.tensor([[dummy_vocab.get(t, 1) for t in tokens][:50] + [0]*(50-len(tokens[:50]))]).to(device)
    
    bert_vec = fe.get_bert_embeddings(text, device=device)
    emoji_tensor = torch.tensor([emoji_f], dtype=torch.float32).to(device)
    struct_tensor = torch.tensor([struct_f], dtype=torch.float32).to(device)
    
    with torch.no_grad():
        sarc_logits, sent_logits = model(word_ids, bert_vec, emoji_tensor, struct_tensor)
        
        sarc_probs = torch.softmax(sarc_logits, dim=1)
        sent_probs = torch.softmax(sent_logits, dim=1)
        
        is_sarcastic = torch.argmax(sarc_probs, dim=1).item()
        sentiment = torch.argmax(sent_probs, dim=1).item()
        
        sent_map = {0: "Negative", 1: "Neutral", 2: "Positive"}
        
        print(f"\n[Results]")
        print(f"  Sarcasm Probability: {sarc_probs[0][1]:.4f}")
        print(f"  Final Prediction:    {'SARCASTIC' if is_sarcastic else 'NORMAL'}")
        print(f"  Inferred Sentiment:  {sent_map[sentiment]} ({sent_probs[0][sentiment]:.4f})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=str, default="Oh great, another bug to fix. I love my job! 🙄", help="Text to test")
    parser.add_argument("--model_path", type=str, help="Path to best_model.pt")
    parser.add_argument("--force_cpu", action="store_true", help="Force CPU usage")
    args = parser.parse_args()
    
    device = 'cpu' if args.force_cpu or not torch.cuda.is_available() else 'cuda'
    run_test(args.text, args.model_path, device)
