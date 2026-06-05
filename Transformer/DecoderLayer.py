import torch.nn as nn
import MultiHeadAttention
import FeedForward


class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads):
        super(DecoderLayer, self).__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads) # 自注意力機制-多頭注意力層
        self.cross_attention = MultiHeadAttention(d_model, num_heads) # 解碼器獨有 交叉注意力機制-多頭注意力層
        self.feed_forward = FeedForward(d_model) # 前饋神經網絡 
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(0.1)
        self.dropout2 = nn.Dropout(0.1)
        self.dropout3 = nn.Dropout(0.1)

    def forward(self, x, enc_src, src_mask ,target_mask):
        # enc_src 的形狀是 (batch_size, source_seq_len, d_model)
        # x 的形狀是       (batch_size, target_seq_len, d_model) 
        # target_mask 的形狀是 (batch_size, 1, target_seq_len, target_seq_len) , 用於遮蔽未來的詞 , 確保模型在預測當前詞時只能關注之前的詞
        # 1. Mask Multi-Head-Attention 和 Add & Norm
        attn_out = self.self_attention(x, x, x, target_mask)
        x = self.norm1(x + self.dropout1(attn_out))

        # 2. Cross-Attention(Multi-Head-Attention: Q來自decoder , K和V來自encoder輸出) 和 Add & Norm
        cross_attn_out = self.cross_attention(x, enc_src, enc_src, src_mask) # src_mask 遮掉 source 裡的 <Pad>
        x = self.norm2(x + self.dropout2(cross_attn_out))

        # 3. FeedForward 和 Add & Norm
        x = self.norm3(x + self.dropout3(self.feed_forward(x)))
        return x


            

