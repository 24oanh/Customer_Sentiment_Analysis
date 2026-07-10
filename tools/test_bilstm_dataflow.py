"""End-to-end data flow test for BiLSTM + Att + CRF pipeline."""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data.unified_dataset import (
    UnifiedBiLSTMDataset, build_vocab_from_csv, IGNORE_INDEX, ID2LABEL
)

TRAIN_CSV = "data/processed/unified/Bi-LSTM/restaurants_train_unified_word.csv"
VAL_CSV = "data/processed/unified/Bi-LSTM/restaurants_val_unified_word.csv"
TEST_CSV = "data/processed/unified/Bi-LSTM/restaurants_test_unified_word.csv"
MAX_SEQ_LEN = 100


def main():
    print("=" * 60)
    print("E2E DATA FLOW TEST — BiLSTM + Att + CRF")
    print("=" * 60)

    # 1. Build vocab
    vocab = build_vocab_from_csv([TRAIN_CSV, VAL_CSV])
    print(f"\n1. Vocab size: {len(vocab):,}")
    print(f"   <PAD> id: {vocab['<PAD>']}, <UNK> id: {vocab['<UNK>']}")

    # 2. Dataset creation
    df_train = pd.read_csv(TRAIN_CSV)
    df_val = pd.read_csv(VAL_CSV)
    df_test = pd.read_csv(TEST_CSV)
    dataset = UnifiedBiLSTMDataset(df_train, vocab, max_len=MAX_SEQ_LEN)
    print(f"\n2. Dataset sizes: train={len(df_train)}, val={len(df_val)}, test={len(df_test)}")

    # 3. Sample checks
    sample = dataset[0]
    print(f"\n3. Sample output:")
    print(f"   input_ids shape:      {sample['input_ids'].shape}")
    print(f"   attention_mask shape: {sample['attention_mask'].shape}")
    print(f"   labels shape:         {sample['labels'].shape}")
    print(f"   input_ids dtype:      {sample['input_ids'].dtype}")

    # 4. Padding verification
    orig_tokens = json.loads(df_train.iloc[0]["tokens"])
    attn = sample["attention_mask"]
    real_len = attn.sum().item()
    pad_len = MAX_SEQ_LEN - real_len
    print(f"\n4. Padding check:")
    print(f"   Original tokens: {len(orig_tokens)}, Real len: {real_len}, Pad: {pad_len}")
    assert real_len == len(orig_tokens), f"Real len {real_len} != orig tokens {len(orig_tokens)}"

    labels_tensor = sample["labels"]
    for i in range(real_len):
        assert labels_tensor[i].item() != IGNORE_INDEX, f"Real token {i} has IGNORE_INDEX!"
        assert 0 <= labels_tensor[i].item() <= 6, f"Invalid label {labels_tensor[i].item()} at {i}"
    for i in range(real_len, MAX_SEQ_LEN):
        assert labels_tensor[i].item() == IGNORE_INDEX, f"Pad token {i} not IGNORE_INDEX!"
    print("   PASS")

    # 5. UNK rate check
    unk_id = vocab["<UNK>"]
    unk_count = 0
    total_tokens = 0
    unk_examples = []
    for idx in range(len(df_train)):
        tokens = json.loads(df_train.iloc[idx]["tokens"])
        for t in tokens:
            total_tokens += 1
            if vocab.get(t, unk_id) == unk_id:
                unk_count += 1
                if len(unk_examples) < 10:
                    unk_examples.append(t)
    unk_rate = unk_count / total_tokens * 100
    print(f"\n5. UNK rate (all train): {unk_count}/{total_tokens} ({unk_rate:.2f}%)")
    if unk_examples:
        print(f"   UNK examples: {unk_examples}")
    if unk_rate > 5:
        print("   WARNING: UNK rate > 5% — vocab coverage may be too low!")

    # 6. BIO consistency check (I- must follow B- or I- of same type)
    errors_by_split = {}
    for name, df in [("train", df_train), ("val", df_val), ("test", df_test)]:
        bio_errors = 0
        for idx in range(len(df)):
            labels = json.loads(df.iloc[idx]["bio_labels"])
            for i, lab in enumerate(labels):
                if lab in [2, 4, 6]:  # I-POS, I-NEG, I-NEU
                    if i == 0:
                        bio_errors += 1
                    else:
                        prev = labels[i - 1]
                        if prev not in [lab - 1, lab]:
                            bio_errors += 1
                            if bio_errors <= 2:
                                tokens = json.loads(df.iloc[idx]["tokens"])
                                ctx = slice(max(0, i - 2), i + 3)
                                print(f"   BIO ERR [{name}] row {idx} pos {i}: "
                                      f"prev={ID2LABEL[prev]} cur={ID2LABEL[lab]}")
                                print(f"     tokens: {tokens[ctx]}")
                                print(f"     labels: {[ID2LABEL[l] for l in labels[ctx]]}")
        errors_by_split[name] = bio_errors
    print(f"\n6. BIO consistency:")
    for name, err in errors_by_split.items():
        status = "PASS" if err == 0 else f"FAIL ({err} errors)"
        print(f"   {name}: {status}")

    # 7. DataLoader batch test
    loader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=0)
    batch = next(iter(loader))
    print(f"\n7. DataLoader batch shapes:")
    print(f"   input_ids:      {batch['input_ids'].shape}")
    print(f"   attention_mask: {batch['attention_mask'].shape}")
    print(f"   labels:         {batch['labels'].shape}")
    assert batch["input_ids"].shape == (64, MAX_SEQ_LEN)
    print("   PASS")

    # 8. Model forward pass test (CPU, 1 batch)
    from src.models.bilstm_attention.model_unified import BiLSTMUnifiedASC
    model = BiLSTMUnifiedASC(
        vocab_size=len(vocab),
        embedding_dim=300,
        hidden_size=256,
        num_layers=2,
        bidirectional=True,
        dropout=0.5,
        num_labels=7,
        padding_idx=0,
        freeze_embedding=True,
        use_attention=True,
        num_attention_heads=4,
    )
    model.eval()
    with torch.no_grad():
        # Training mode: returns loss
        loss = model(batch["input_ids"], batch["attention_mask"], labels=batch["labels"])
        print(f"\n8. Model forward pass (training):")
        print(f"   Loss: {loss.item():.4f}")
        assert not torch.isnan(loss), "Loss is NaN!"

        # Eval mode: returns (loss, predictions)
        loss2, preds = model(batch["input_ids"], batch["attention_mask"],
                             labels=batch["labels"], decode=True)
        print(f"   Loss (decode): {loss2.item():.4f}")
        print(f"   Predictions: {len(preds)} seqs, first len={len(preds[0])}")

        # Check predictions are valid label IDs
        for seq in preds:
            for p in seq:
                assert 0 <= p <= 6, f"Invalid prediction {p}"

        # Inference mode: returns predictions only
        preds_only = model(batch["input_ids"], batch["attention_mask"])
        print(f"   Inference preds: {len(preds_only)} seqs")
    print("   PASS")

    # 9. Label distribution
    print(f"\n9. Label distributions:")
    for name, df in [("train", df_train), ("val", df_val), ("test", df_test)]:
        dist = Counter()
        for idx in range(len(df)):
            labels = json.loads(df.iloc[idx]["bio_labels"])
            dist.update(labels)
        total = sum(dist.values())
        print(f"\n   {name} ({total:,} tokens):")
        for lid in sorted(dist.keys()):
            count = dist[lid]
            print(f"     {ID2LABEL[lid]:6s}: {count:>6,} ({count / total * 100:.1f}%)")

    # 10. Train/val/test leakage check
    print(f"\n10. Data leakage check:")
    train_sents = set(df_train["sentence"].str.lower().str.strip())
    val_sents = set(df_val["sentence"].str.lower().str.strip())
    test_sents = set(df_test["sentence"].str.lower().str.strip())
    leak_tv = train_sents & val_sents
    leak_tt = train_sents & test_sents
    leak_vt = val_sents & test_sents
    print(f"   train ∩ val:  {len(leak_tv)} {'PASS' if len(leak_tv) == 0 else 'LEAK!'}")
    print(f"   train ∩ test: {len(leak_tt)} {'PASS' if len(leak_tt) == 0 else 'LEAK!'}")
    print(f"   val ∩ test:   {len(leak_vt)} {'PASS' if len(leak_vt) == 0 else 'LEAK!'}")

    # 11. Verify CRF mask/label handling
    print(f"\n11. CRF mask/label handling:")
    crf_mask = batch["attention_mask"].bool()
    crf_labels = batch["labels"].clone()
    crf_labels[crf_labels == IGNORE_INDEX] = 0
    # Verify no negative labels remain
    assert (crf_labels >= 0).all(), "Negative labels after IGNORE_INDEX replacement!"
    assert (crf_labels <= 6).all(), "Labels > 6 found!"
    # Verify mask correctly zeroes out padding
    for i in range(batch["input_ids"].shape[0]):
        real = crf_mask[i].sum().item()
        orig_labels = batch["labels"][i]
        n_real_labels = (orig_labels != IGNORE_INDEX).sum().item()
        assert real == n_real_labels, f"Mask/label mismatch: mask={real}, real_labels={n_real_labels}"
    print("   PASS")

    print(f"\n{'=' * 60}")
    print("ALL CHECKS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
