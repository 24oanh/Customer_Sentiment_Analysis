"""
Dataset và DataLoader cho Unified Sequence Labeling (ABSA — 7-label BIO).

Hỗ trợ cả DeBERTa-v3 (subword) và BiLSTM (word-level) qua tham số mode.

Labels: O(0), B-POS(1), I-POS(2), B-NEG(3), I-NEG(4), B-NEU(5), I-NEU(6)
"""

import json
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd

LABEL2ID = {
    "O": 0,
    "B-POS": 1, "I-POS": 2,
    "B-NEG": 3, "I-NEG": 4,
    "B-NEU": 5, "I-NEU": 6,
}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
NUM_LABELS = len(LABEL2ID)
IGNORE_INDEX = -100


# ──────────────────────────────────────────────────────────────────────────────
# Transformer Dataset (subword tokens — thêm [CLS] / [SEP])
# ──────────────────────────────────────────────────────────────────────────────

class UnifiedTransformerDataset(Dataset):
    """
    Dataset cho Transformer (DeBERTa-v3) + CRF unified.

    Input (từ file unified CSV):
        - tokens:     JSON string của list subword tokens
        - bio_labels: JSON string của list int nhãn BIO (0-6)

    Output mỗi sample:
        - input_ids:      tensor đã thêm [CLS]/[SEP] + padding
        - attention_mask: 1 cho real tokens, 0 cho padding
        - labels:         tensor nhãn BIO, -100 cho [CLS]/[SEP]/padding
    """

    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int = 128):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        tokens = json.loads(row["tokens"])
        bio_labels = json.loads(row["bio_labels"])

        max_tokens = self.max_len - 2
        tokens     = tokens[:max_tokens]
        bio_labels = bio_labels[:max_tokens]

        cls_id = self.tokenizer.cls_token_id
        sep_id = self.tokenizer.sep_token_id
        pad_id = self.tokenizer.pad_token_id

        token_ids = self.tokenizer.convert_tokens_to_ids(tokens)
        input_ids = [cls_id] + token_ids + [sep_id]
        labels    = [IGNORE_INDEX] + bio_labels + [IGNORE_INDEX]

        pad_len   = self.max_len - len(input_ids)
        input_ids = input_ids + [pad_id] * pad_len
        labels    = labels    + [IGNORE_INDEX] * pad_len
        attn_mask = [1] * (self.max_len - pad_len) + [0] * pad_len

        return {
            "input_ids":      torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            "labels":         torch.tensor(labels,    dtype=torch.long),
        }


# ──────────────────────────────────────────────────────────────────────────────
# BiLSTM Dataset (word-level tokens — padding only)
# ──────────────────────────────────────────────────────────────────────────────

class UnifiedBiLSTMDataset(Dataset):
    """
    Dataset cho BiLSTM + CRF unified.

    Input (từ file unified CSV):
        - tokens:     JSON string của list word tokens
        - bio_labels: JSON string của list int nhãn BIO (0–6)

    Output mỗi sample:
        - input_ids:      tensor word IDs (từ vocab)
        - attention_mask: 1 cho real tokens, 0 cho padding
        - labels:         tensor nhãn BIO, -100 cho padding
    """

    def __init__(self, df: pd.DataFrame, vocab: dict, max_len: int = 100):
        self.df = df.reset_index(drop=True)
        self.vocab = vocab
        self.max_len = max_len
        self.unk_id = vocab.get("<UNK>", vocab.get("<unk>", 1))
        self.pad_id = vocab.get("<PAD>", vocab.get("<pad>", 0))

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        tokens = json.loads(row["tokens"])
        bio_labels = json.loads(row["bio_labels"])

        tokens     = tokens[:self.max_len]
        bio_labels = bio_labels[:self.max_len]

        token_ids = [self.vocab.get(t, self.unk_id) for t in tokens]
        seq_len   = len(token_ids)

        pad_len   = self.max_len - seq_len
        input_ids = token_ids + [self.pad_id] * pad_len
        labels    = bio_labels + [IGNORE_INDEX] * pad_len
        attn_mask = [1] * seq_len + [0] * pad_len

        return {
            "input_ids":      torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            "labels":         torch.tensor(labels,    dtype=torch.long),
        }


# ──────────────────────────────────────────────────────────────────────────────
# Vocab builder (cho BiLSTM)
# ──────────────────────────────────────────────────────────────────────────────

def build_vocab_from_csv(csv_paths: list[str], min_freq: int = 1) -> dict:
    """
    Build word → ID vocab từ list CSV files.
    Reserves: 0 = <PAD>, 1 = <UNK>
    """
    from collections import Counter
    counter = Counter()
    for path in csv_paths:
        df = pd.read_csv(path)
        for tokens_json in df["tokens"]:
            tokens = json.loads(tokens_json)
            counter.update(tokens)

    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, freq in counter.most_common():
        if freq >= min_freq:
            vocab[word] = len(vocab)
    return vocab


def load_glove_embeddings(
    glove_path: str, vocab: dict, embedding_dim: int = 300
) -> torch.Tensor:
    """
    Load GloVe embeddings cho các từ trong vocab.
    Trả về weight matrix [vocab_size, embedding_dim].
    """
    import numpy as np
    vocab_size = len(vocab)
    embeddings = np.random.uniform(-0.25, 0.25, (vocab_size, embedding_dim))
    embeddings[0] = 0.0  # <PAD>

    # Tập hợp các từ trong vocab chưa có embedding (để lowercase fallback)
    pending = set(vocab.keys()) - {"<PAD>", "<UNK>"}

    loaded = 0
    with open(glove_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            word = parts[0]
            if word in pending:
                vec = np.array(parts[1:], dtype=np.float32)
                if len(vec) == embedding_dim:
                    embeddings[vocab[word]] = vec
                    loaded += 1
                    pending.discard(word)

    # Lowercase fallback: nếu "OUTSTANDING" chưa match, thử dùng vec của "outstanding"
    if pending:
        lower_map: dict[str, list[str]] = {}
        for w in list(pending):
            lw = w.lower()
            if lw != w:
                lower_map.setdefault(lw, []).append(w)

        if lower_map:
            fallback = 0
            with open(glove_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.rstrip().split(" ")
                    word = parts[0]
                    if word in lower_map:
                        vec = np.array(parts[1:], dtype=np.float32)
                        if len(vec) == embedding_dim:
                            for orig in lower_map[word]:
                                embeddings[vocab[orig]] = vec
                                fallback += 1
                                pending.discard(orig)
                            del lower_map[word]
                    if not lower_map:
                        break
            loaded += fallback
            print(f"  GloVe: lowercase fallback matched {fallback} extra words")

    print(f"  GloVe: loaded {loaded:,}/{vocab_size:,} words "
          f"({loaded/vocab_size*100:.1f}%), "
          f"OOV remaining: {len(pending):,}")
    return torch.FloatTensor(embeddings)


# ──────────────────────────────────────────────────────────────────────────────
# DataLoader factories
# ──────────────────────────────────────────────────────────────────────────────

def build_transformer_dataloader(
    csv_path: str, tokenizer, max_len: int = 128,
    batch_size: int = 16, shuffle: bool = True, num_workers: int = 2
) -> DataLoader:
    """Tạo DataLoader cho Transformer (DeBERTa-v3) unified."""
    df = pd.read_csv(csv_path)
    dataset = UnifiedTransformerDataset(df, tokenizer, max_len)
    return DataLoader(dataset, batch_size=batch_size,
                      shuffle=shuffle, num_workers=num_workers)


def build_bilstm_dataloader(
    csv_path: str, vocab: dict, max_len: int = 100,
    batch_size: int = 64, shuffle: bool = True, num_workers: int = 2
) -> DataLoader:
    """Tạo DataLoader cho BiLSTM unified."""
    df = pd.read_csv(csv_path)
    dataset = UnifiedBiLSTMDataset(df, vocab, max_len)
    return DataLoader(dataset, batch_size=batch_size,
                      shuffle=shuffle, num_workers=num_workers)
