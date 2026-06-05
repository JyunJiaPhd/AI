import torch 
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0, "d_model 必須被 num_heads 整除"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # 每個頭的維度
        self.dropout = dropout

        # 定義 Q, K, V 的線性變換層，將輸入的詞向量轉換為 Q, K, V 向量
        self.W_q = nn.Linear(d_model, d_model) 
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model) # 最後的線性變化層, 將多頭注意力的輸出(拼接好)轉換回 d_model 維度

    def _split_heads(self, x):
        batch_size, seq_len, _ = x.size()
        x = x.view(batch_size, seq_len, self.num_heads, self.d_k)
        x = x.transpose(1, 2)
        return x
    
    def _combine_heads(self, x):
        batch_size, _ , seq_len, d_k = x.size()
        x = x.transpose(1, 2)
        x = x.contiguous().view(batch_size, seq_len, self.d_model)
        return x

    def forward(self, Q, K, V, mask=None):
        Q = self.W_q(Q)
        K = self.W_k(K)
        V = self.W_v(V)

        Q = self._split_heads(Q)
        K = self._split_heads(K)
        V = self._split_heads(V)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attention_scores = torch.softmax(scores, dim=-1)
        attention_scores = F.dropout(attention_scores, p=self.dropout, training=self.training)
        attention_output = torch.matmul(attention_scores, V)
        attention_output = self._combine_heads(attention_output)
        output = self.W_o(attention_output)

        return output
                            

        