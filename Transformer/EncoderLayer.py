import torch
import torch.nn as nn
import FeedForward
import MultiHeadAttention

class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads):
        super(EncoderLayer, self).__init__()
        self.attention = MultiHeadAttention(d_model, num_heads) # 自注意力機制-多頭注意力層
        self.feed_forward = FeedForward(d_model) # 前饋神經網絡
        self.norm1 = nn.LayerNorm(d_model) # 層正規化1
        self.norm2 = nn.LayerNorm(d_model) # 層正規化2
        self.dropout1 = nn.Dropout(0.1)
        self.dropout2 = nn.Dropout(0.1)

    def forward(self, x, mask):
        # x 的形狀是 (batch_size, seq_len, d_model)
        attn_output = self.attention(x, x, x, mask)
        x = self.norm1(x + self.dropout1(attn_output))

        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout2(ff_output))
        return x 
