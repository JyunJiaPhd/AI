import math

import torch
import torch.nn as nn 

import PositionalEncoding
import EncoderLayer
import DecoderLayer

class Transformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512, num_heads=8, num_layers=6, max_len=5000):
        super(Transformer, self).__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers

        # Embedding 層將輸入的 token 轉換為 d_model 維度的詞向量
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_len=max_len)
        self.dropout = nn.Dropout(0.1)

        self.encoder_layers = nn.ModuleList([EncoderLayer(d_model, num_heads) for _ in range(num_layers)])
        self.decoder_layers = nn.ModuleList([DecoderLayer(d_model, num_heads) for _ in range(num_layers)])

        # 最終線性層(將 d_model 轉回 目標詞彙表大小)
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)






    def generate_src_mask(self, src, src_pad_index):
        # src 的形狀是 (batch_size, seq_len)
        src_padding_mask = (src != src_pad_index).unsqueeze(1).unsqueeze(2)
        # 形狀變為 (batch_size, 1, 1, seq_len)
        return src_padding_mask

    def generate_tgt_mask(self, tgt, tgt_pad_index):
        # tgt 的形狀是 (batch_size, target_seq_len)
        tgt_padding_mask = (tgt != tgt_pad_index).unsqueeze(1).unsqueeze(2)
        # 形狀變為 (batch_size, 1, 1, target_seq_len)

        tgt_len = tgt.size(1)
        causal_mask = torch.tril(torch.ones((tgt_len, tgt_len), device=tgt.device)).bool()
        # 形狀 (tgt_len, tgt_len)
        tgt_mask = tgt_padding_mask & causal_mask.unsqueeze(0).unsqueeze(1)
        # 形狀變為 (batch_size, 1, tgt_len, tgt_len)
        return tgt_mask




    def forward(self, src, tgt, src_pad_index,  tgt_pad_index):
        
        src_mask = self.generate_src_mask(src, src_pad_index) # 遮掉 source 裡的 padding。
        tgt_mask = self.generate_tgt_mask(tgt, tgt_pad_index) # 訓練時 遮掉不能偷看未來(預測當前詞時只能關注之前的詞)  + 遮掉 target 裡的 padding




        # token id -> embedding vector
        src = self.src_embedding(src) * math.sqrt(self.d_model) # src 的形狀是 (batch_size, seq_len) , 經過 embedding 後變為 (batch_size, seq_len, d_model) 
        src = self.positional_encoding(src) # 加上位置編碼後, src 的形狀仍然是 (batch_size, seq_len, d_model)
        enc_src = self.dropout(src) # 在輸入的詞向量上應用 dropout

        # Encoder
        for layer in self.encoder_layers:
            enc_src = layer(enc_src, mask=src_mask) # 每一層編碼器都會接收上一層的輸出和 src_mask 作為輸入, 最終的 enc_src 的形狀是 (batch_size, seq_len, d_model) 


        # token id -> embedding vector
        tgt = self.tgt_embedding(tgt) * math.sqrt(self.d_model)
        tgt = self.positional_encoding(tgt)
        dec_tgt = self.dropout(tgt)

        # Decoder
        for layer in self.decoder_layers:
            dec_tgt = layer(dec_tgt, enc_src, src_mask, tgt_mask)

        output = self.fc_out(dec_tgt)
        return output    
        
