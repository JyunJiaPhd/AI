import math
import torch

from Transformer import Transformer

SRC_VOCAB_SIZE = 10000
TGT_VOCAB_SIZE = 10000
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2
MAX_LEN = 32


def greedy_decode(model, src, src_pad_idx, tgt_pad_idx, tgt_sos_idx, tgt_eos_idx, max_len=MAX_LEN):
    model.eval()
    src = src.to(DEVICE)

    with torch.no_grad():
        src_mask = model.generate_src_mask(src, src_pad_idx)
        src_emb = model.src_embedding(src) * math.sqrt(model.d_model)
        src_emb = model.positional_encoding(src_emb)
        enc_src = model.dropout(src_emb)

        for layer in model.encoder_layers:
            enc_src = layer(enc_src, src_mask)

        outputs = [tgt_sos_idx]
        for _ in range(max_len - 1):
            tgt_tensor = torch.LongTensor([outputs]).to(DEVICE)
            tgt_mask = model.generate_tgt_mask(tgt_tensor, tgt_pad_idx)

            tgt_emb = model.tgt_embedding(tgt_tensor) * math.sqrt(model.d_model)
            tgt_emb = model.positional_encoding(tgt_emb)
            dec_tgt = model.dropout(tgt_emb)

            for layer in model.decoder_layers:
                dec_tgt = layer(dec_tgt, enc_src, src_mask, tgt_mask)

            prediction = model.fc_out(dec_tgt)
            next_token = prediction[:, -1, :].argmax(dim=-1).item()
            outputs.append(next_token)

            if next_token == tgt_eos_idx:
                break

    return outputs


if __name__ == "__main__":
    model = Transformer(SRC_VOCAB_SIZE, TGT_VOCAB_SIZE, d_model=512, num_heads=8, num_layers=6, max_len=MAX_LEN).to(DEVICE)
    model.load_state_dict(torch.load("transformer_checkpoint.pt", map_location=DEVICE))

    sample_src = torch.LongTensor([[SOS_IDX, 10, 23, 45, EOS_IDX, PAD_IDX, PAD_IDX]])
    translated = greedy_decode(model, sample_src, PAD_IDX, PAD_IDX, SOS_IDX, EOS_IDX, max_len=20)
    print("Translated token ids:", translated)
