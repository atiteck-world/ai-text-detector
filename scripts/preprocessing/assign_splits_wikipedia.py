"""
Assign train/val/test splits to the Wikipedia history sentences and write a
meta file in the same format as human_meta.jsonl.

Reads  data/processed/human/wikipedia_history_sentences.jsonl
Writes data/processed/embeddings/wikipedia_history_meta.jsonl

Split ratios (reproducible, stratified by source):
  train 80 %  |  val 10 %  |  test 10 %

Usage:
    python scripts/preprocessing/assign_splits_wikipedia.py
"""

import json
import random
from collections import defaultdict
from pathlib import Path

ROOT       = Path(__file__).resolve().parents[2]
INPUT      = ROOT / 'data/processed/human/wikipedia_history_sentences.jsonl'
OUT_DIR    = ROOT / 'data/processed/embeddings'
OUT_META   = OUT_DIR / 'wikipedia_history_meta.jsonl'

TRAIN_FRAC = 0.80
VAL_FRAC   = 0.10
SEED       = 42


def main():
    print(f'Loading {INPUT} …')
    records = [json.loads(l) for l in INPUT.read_text(encoding='utf-8').splitlines() if l.strip()]
    print(f'  {len(records):,} sentences loaded')

    rng = random.Random(SEED)
    by_source: dict[str, list[int]] = defaultdict(list)
    for i, rec in enumerate(records):
        by_source[rec['source']].append(i)

    splits = [''] * len(records)
    for source, indices in by_source.items():
        rng.shuffle(indices)
        n       = len(indices)
        n_train = int(n * TRAIN_FRAC)
        n_val   = int(n * VAL_FRAC)
        for idx in indices[:n_train]:
            splits[idx] = 'train'
        for idx in indices[n_train:n_train + n_val]:
            splits[idx] = 'val'
        for idx in indices[n_train + n_val:]:
            splits[idx] = 'test'

    for rec, split in zip(records, splits):
        rec['split'] = split

    counts = {s: sum(1 for r in records if r['split'] == s) for s in ('train', 'val', 'test')}
    print(f'  train: {counts["train"]:,}  val: {counts["val"]:,}  test: {counts["test"]:,}')

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_META.write_text(
        '\n'.join(json.dumps(r, ensure_ascii=False) for r in records),
        encoding='utf-8'
    )
    print(f'Written → {OUT_META}')


if __name__ == '__main__':
    main()
