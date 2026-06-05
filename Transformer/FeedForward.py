import torch.nn as nn

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=2048, dropout=0.1):
        super(FeedForward, self).__init__()
        self.linear1 = nn.Linear(d_model, d_ff) # 將 d_model 維度的輸入轉換為 d_ff 維度 
        self.relu = nn.ReLU() # 激活函數
        self.linear2 = nn.Linear(d_ff, d_model) # 將 d_ff 維度的輸出轉換回 d_model 維度
        self.dropout = nn.Dropout(dropout) # dropout 把輸入張量中某些元素隨機設置為0, 以防止過擬合
   
    def forward(self, x):
        # x 的形狀是 (batch_size, seq_len, d_model)
        x = self.linear1(x) # 經過第一個線性層,形狀變為 (batch_size, seq_len, d_ff)
        x = self.relu(x) # 經過 ReLU ,形狀仍然是 (batch_size, seq_len, d_ff)
        x = self.dropout(x) # 經過 dropout ,形狀仍然是 (batch_size, seq_len, d_ff)
        x = self.linear2(x) # 經過第二個線性層,形狀變回 (batch_size, seq_len, d_model)
        return x
    


