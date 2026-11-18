from collections import Counter
import torch
import torch.nn as nn
from torch.utils.data import Dataset


class Vocabulary:
    def __init__(self, min_freq=2, max_size=30000):
        self.min_freq = min_freq
        self.max_size = max_size
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.word2idx = {self.pad_token: 0, self.unk_token: 1}
        self.idx2word = {0: self.pad_token, 1: self.unk_token}

    def build(self, tokenized_texts):
        counter = Counter()
        for tokens in tokenized_texts:
            counter.update(tokens)

        most_common = counter.most_common(self.max_size)
        for word, freq in most_common:
            if freq >= self.min_freq and word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word

    def encode(self, tokens, max_len):
        ids = [self.word2idx.get(t, self.word2idx[self.unk_token]) for t in tokens[:max_len]]
        if len(ids) < max_len:
            ids += [self.word2idx[self.pad_token]] * (max_len - len(ids))
        return ids

    def __len__(self):
        return len(self.word2idx)


class SentimentDataset(Dataset):
    def __init__(self, encoded_texts, labels, is_multilabel=False):
        self.X = torch.tensor(encoded_texts, dtype=torch.long)
        if is_multilabel:
            self.y = torch.tensor(labels, dtype=torch.float32)
        else:
            self.y = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class BiLSTMClassifier(nn.Module):
    def __init__(
        self,
        vocab_size,
        num_classes,
        embed_dim=128,
        hidden_dim=128,
        num_layers=1,
        dropout=0.3,
        pad_idx=0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.emb_dropout = nn.Dropout(dropout)

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Kết hợp AvgPool và MaxPool trên 2 chiều BiLSTM -> kích thước = hidden_dim * 4
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        # x: (batch_size, seq_len)
        mask = (x != 0).unsqueeze(-1).float()  # (batch_size, seq_len, 1)
        emb = self.emb_dropout(self.embedding(x))
        lstm_out, _ = self.lstm(emb)  # (batch_size, seq_len, hidden_dim * 2)

        # Masked Average Pooling
        sum_out = torch.sum(lstm_out * mask, dim=1)
        lengths = torch.clamp(mask.sum(dim=1), min=1.0)
        avg_pool = sum_out / lengths

        # Masked Max Pooling
        masked_lstm = lstm_out.masked_fill(mask == 0, -1e9)
        max_pool, _ = torch.max(masked_lstm, dim=1)

        feat = torch.cat([avg_pool, max_pool], dim=1)
        logits = self.fc(feat)
        return logits