"""
Assign train/val/test splits to the combined human sentences file.

Reads  data/processed/human/combined_sentences.jsonl
Writes data/processed/human/combined_sentences.jsonl  (in place)

Split ratios (reproducible, stratified by source so both domains are
represented proportionally in every split):
  train 80 %  |  val 10 %  |  test 10 %

Usage:
    python scripts/preprocessing/assign_splits_combined.py
"""

import json
import random
from collections import defaultdict
from pathlib import Path

ROOT       = Path(__file__).resolve().parents[2]
COMBINED   = ROOT / 'data/processed/human/combined_sentences.jsonl'

TRAIN_FRAC = 0.80
VAL_FRAC   = 0.10
SEED       = 42


def main():
    print(f'Loading {COMBINED.name} …')
    records = [json.loads(l) for l in COMBINED.read_text(encoding='utf-8').splitlines() if l.strip()]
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

    by_source_split = defaultdict(lambda: defaultdict(int))
    for rec in records:
        by_source_split[rec['source']][rec['split']] += 1
    for source, sc in sorted(by_source_split.items()):
        print(f'  {source}: train={sc["train"]:,}  val={sc["val"]:,}  test={sc["test"]:,}')

    COMBINED.write_text(
        '\n'.join(json.dumps(r, ensure_ascii=False) for r in records),
        encoding='utf-8'
    )
    print(f'\nWritten → {COMBINED}')


if __name__ == '__main__':
    main()
