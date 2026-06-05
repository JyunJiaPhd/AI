import math
import random

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from Transformer import Transformer

SRC_VOCAB_SIZE = 10000
TGT_VOCAB_SIZE = 10000
PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2
MAX_LEN = 32
BATCH_SIZE = 32
NUM_EPOCHS = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_dummy_sentence(vocab_size, max_len, pad_idx, sos_idx, eos_idx):
    length = random.randint(5, max_len - 2)
    tokens = [sos_idx] + [random.randint(3, vocab_size - 1) for _ in range(length)] + [eos_idx]
    return tokens


class DummyTranslationDataset(Dataset):
    def __init__(self, num_samples, src_vocab_size, tgt_vocab_size, max_len):
        self.samples = []
        for _ in range(num_samples):
            src = make_dummy_sentence(src_vocab_size, max_len, PAD_IDX, SOS_IDX, EOS_IDX)
            tgt = make_dummy_sentence(tgt_vocab_size, max_len, PAD_IDX, SOS_IDX, EOS_IDX)
            self.samples.append((src, tgt))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_batch(batch):
    src_batch, tgt_batch = zip(*batch)
    src_lens = [len(x) for x in src_batch]
    tgt_lens = [len(x) for x in tgt_batch]
    src_max = max(src_lens)
    tgt_max = max(tgt_lens)

    src_pad = [x + [PAD_IDX] * (src_max - len(x)) for x in src_batch]
    tgt_pad = [x + [PAD_IDX] * (tgt_max - len(x)) for x in tgt_batch]

    src_tensor = torch.LongTensor(src_pad)
    tgt_tensor = torch.LongTensor(tgt_pad)
    return src_tensor, tgt_tensor


def train_epoch(model, data_loader, criterion, optimizer):
    model.train()
    total_loss = 0

    for src, tgt in data_loader:
        src = src.to(DEVICE)
        tgt = tgt.to(DEVICE)

        tgt_input = tgt[:, :-1]
        tgt_output = tgt[:, 1:]

        optimizer.zero_grad()
        predictions = model(src, tgt_input, PAD_IDX, PAD_IDX)
        predictions = predictions.view(-1, predictions.size(-1))
        tgt_output = tgt_output.contiguous().view(-1)

        loss = criterion(predictions, tgt_output)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(data_loader)


def evaluate(model, data_loader, criterion):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for src, tgt in data_loader:
            src = src.to(DEVICE)
            tgt = tgt.to(DEVICE)

            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]

            predictions = model(src, tgt_input, PAD_IDX, PAD_IDX)
            predictions = predictions.view(-1, predictions.size(-1))
            tgt_output = tgt_output.contiguous().view(-1)

            loss = criterion(predictions, tgt_output)
            total_loss += loss.item()

    return total_loss / len(data_loader)


def main():
    train_dataset = DummyTranslationDataset(num_samples=2000, src_vocab_size=SRC_VOCAB_SIZE, tgt_vocab_size=TGT_VOCAB_SIZE, max_len=MAX_LEN)
    valid_dataset = DummyTranslationDataset(num_samples=400, src_vocab_size=SRC_VOCAB_SIZE, tgt_vocab_size=TGT_VOCAB_SIZE, max_len=MAX_LEN)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_batch)
    valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_batch)

    model = Transformer(SRC_VOCAB_SIZE, TGT_VOCAB_SIZE, d_model=512, num_heads=8, num_layers=6, max_len=MAX_LEN).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_epoch(model, train_loader, criterion, optimizer)
        valid_loss = evaluate(model, valid_loader, criterion)
        print(f"Epoch {epoch}: train_loss={train_loss:.4f}, valid_loss={valid_loss:.4f}")

    torch.save(model.state_dict(), "transformer_checkpoint.pt")
    print("¤wÀx¦s¼Ò«¬¡Gtransformer_checkpoint.pt")


if __name__ == "__main__":
    main()
