import torch
import torch.nn as nn
import torch.nn.functional as F

class AdditiveAttention(nn.Module):
    """Additive attention over sequence outputs."""
    def __init__(self, hidden_dim):
        super().__init__()
        self.W = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, h):
        # h: (batch, seq_len, hidden_dim)
        scores = self.v(torch.tanh(self.W(h))) # (batch, seq_len, 1)
        weights = F.softmax(scores, dim=1)
        context = torch.sum(weights * h, dim=1) # (batch, hidden_dim)
        return context, weights.squeeze(-1)

class GEMAGate(nn.Module):
    """
    Gated Emoji aware Multimodal Attention (GEMA).
    Dynamically weights text, emoji, and structural signals.
    """
    def __init__(self, text_dim, emoji_dim, struct_dim):
        super().__init__()
        combined = text_dim + emoji_dim + struct_dim
        self.gate_text = nn.Linear(combined, text_dim)
        self.gate_emoji = nn.Linear(combined, emoji_dim)
        self.gate_struct = nn.Linear(combined, struct_dim)

    def forward(self, text_repr, emoji_repr, struct_repr):
        combined = torch.cat([text_repr, emoji_repr, struct_repr], dim=-1)
        g_t = torch.sigmoid(self.gate_text(combined))
        g_e = torch.sigmoid(self.gate_emoji(combined))
        g_s = torch.sigmoid(self.gate_struct(combined))
        
        fused = torch.cat([
            g_t * text_repr,
            g_e * emoji_repr,
            g_s * struct_repr
        ], dim=-1)
        return fused

class UnifiedGEMAModel(nn.Module):
    """
    Unified Multi-task Sarcasm Detection Model.
    - Text: Bi-GRU + BERT [CLS] + Attention
    - Emoji: MLP over extracted sentiment and count features
    - Structure: MLP over positional and stylistic cues
    - Fusion: GEMA Gate
    - Multi-Task: Sarcasm (binary candidate) + Sentiment (3-class)
    """
    def __init__(self, vocab_size, embed_dim=128, bert_dim=768,
                 gru_hidden=64, emoji_feat_dim=3, struct_feat_dim=11,
                 dropout=0.3):
        super().__init__()
        
        # 1. Text Encoder
        # BERT [CLS] is concatenated with every word embedding in the sequence
        self.word_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim + bert_dim, gru_hidden, 
                          batch_first=True, bidirectional=True, 
                          num_layers=2, dropout=dropout)
        self.attention = AdditiveAttention(gru_hidden * 2)
        text_out_dim = gru_hidden * 2
        
        # 2. Emoji Encoder
        self.emoji_mlp = nn.Sequential(
            nn.Linear(emoji_feat_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 32)
        )
        emoji_out_dim = 32
        
        # 3. Structural Encoder
        self.struct_mlp = nn.Sequential(
            nn.Linear(struct_feat_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 32)
        )
        struct_out_dim = 32
        
        # 4. Fusion Engine
        self.gema = GEMAGate(text_out_dim, emoji_out_dim, struct_out_dim)
        fused_dim = text_out_dim + emoji_out_dim + struct_out_dim
        
        # 5. Multi-task Classifiers
        self.sarcasm_head = nn.Sequential(
            nn.Linear(fused_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2) # CrossEntropy
        )
        
        self.sentiment_head = nn.Sequential(
            nn.Linear(fused_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 3) # Neg, Neu, Pos (CrossEntropy)
        )
        
    def forward(self, word_ids, bert_vector, emoji_feats, struct_feats):
        # Text branch
        word_vectors = self.word_embedding(word_ids) # (B, S, E)
        # Expand BERT vector to match sequence length
        bert_expanded = bert_vector.unsqueeze(1).repeat(1, word_vectors.size(1), 1)
        full_text_input = torch.cat([word_vectors, bert_expanded], dim=-1) # (B, S, E+BERT)
        
        gru_out, _ = self.gru(full_text_input)
        text_repr, _ = self.attention(gru_out)
        
        # Emoji branch
        emoji_repr = self.emoji_mlp(emoji_feats)
        
        # Structural branch
        struct_repr = self.struct_mlp(struct_feats)
        
        # Fusion
        fused_repr = self.gema(text_repr, emoji_repr, struct_repr)
        
        # Multi-task outputs
        sarcasm_logits = self.sarcasm_head(fused_repr)
        sentiment_logits = self.sentiment_head(fused_repr)
        
        return sarcasm_logits, sentiment_logits

if __name__ == "__main__":
    model = UnifiedGEMAModel(vocab_size=1000)
    print("Unified GEMA Model initialized.")
    
    # Dummy forward pass
    batch_size = 4
    seq_len = 50
    words = torch.zeros((batch_size, seq_len), dtype=torch.long)
    bert = torch.randn((batch_size, 768))
    emoji = torch.randn((batch_size, 3))
    struct = torch.randn((batch_size, 11))
    
    sarc, sent = model(words, bert, emoji, struct)
    print(f"Output shapes: Sarcasm {sarc.shape}, Sentiment {sent.shape}")
