import torch 
import torch.nn as nn
import math

# d_model 代表什麼意思?
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):  #d_model 代表詞向量的維度, max_len 代表最大序列長度
        super(PositionalEncoding, self).__init__()

        pe = torch.zeros(max_len,d_model) # max_len 代表這句話幾個token, d_model 代表每個token的詞向量維度

        position = torch.arange(0, max_len).unsqueeze(1)  #變成一個直排的向量（Column Vector）。形狀變成 [max_len, 1]。

        # torch.arange(0, max_len)：生成一個從 0 到 max_len - 1 的一維陣列 [0, 1, 2, ... ]。這代表第幾個字
        # unsqueeze(1)：將這個一維陣列轉換為二維陣列，形狀變為 (max_len, 1)。這樣做是為了後續的廣播操作。



        div_term = torch.exp (torch.arange(0, d_model, 2) * (- math.log(10000.0) / d_model))
        #代表從 0 開始，以步長為 2，生成一個一維陣列 [0, 2, 4, ...]

        pe[:, 0::2] = torch.sin( position * div_term )  # position 是 [max_len, 1]，div_term 是 [d_model/2]，經過廣播後，結果是 [max_len, d_model/2]。這代表詞向量的偶數維度的正弦值。
        pe[:, 1::2] = torch.cos( position * div_term )  # position 是 [max_len, 1]，div_term 是 [d_model/2]，經過廣播後，結果是 [max_len, d_model/2]。這代表詞向量的奇數維度的餘弦值。

        pe = pe.unsqueeze(0)  #在最前面增加一個維度，形狀變為 (1, max_len, d_model)。這樣做是為了後續的批次處理。
        self.register_buffer('pe', pe) #將 pe 註冊為模型的 buffer，這樣它就不會被視為模型的參數(不需要更新)，但仍然會被保存和加載。

    def forward(self, x):
        # x 的形狀是 (batch_size, seq_len, d_model)，pe 的形狀是 (1, max_len, d_model)。通過廣播機制，pe 會自動擴展到 (batch_size, seq_len, d_model)，然後與 x 相加。
        x = x + self.pe[:, :x.size(1), :] # 這裡的 x.size(1) 代表序列的長度，確保我們只取 pe 中對應序列長度的部分.
        return x




