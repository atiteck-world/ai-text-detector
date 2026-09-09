"""
Combine the raw human sources (Bundestag + Wikipedia) into a single
domain-balanced sample for training.

Reads  data/processed/human/bundestag_sentences.jsonl        (all 6 periods)
       data/processed/human/wikipedia_history_sentences.jsonl
Writes data/processed/human/combined_sentences.jsonl

Replaces the earlier (obsolete) combine step, which only drew from 3 of the
6 scraped Bundestag periods (p15, p17, p19) and a fixed 200k Wikipedia slice.
This version:
  - samples the political half proportionally across all 6 Bundestag
    periods (weighted by each period's share of the raw pool), instead of
    an arbitrary subset of periods
  - samples the historical half uniformly from the full Wikipedia pool
  - keeps the two domains balanced 50/50, matching the confirmed-experiment
    design reported in the paper
  - re-applies SHA-256 dedup across the *combined* selection, since the
    per-source files were only deduplicated within themselves
  - backs up the existing combined_sentences.jsonl (if present) before
    overwriting, so the file behind the already-reported 800k-corpus
    results stays reproducible

The `split` field is left blank; run assign_splits_combined.py afterward to
assign the 80/10/10 train/val/test split.

Usage:
    python scripts/preprocessing/combine_human_sources.py
    python scripts/preprocessing/combine_human_sources.py --target 1000000
"""

import argparse
import hashlib
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

ROOT           = Path(__file__).resolve().parents[2]
BUNDESTAG_FILE = ROOT / 'data/processed/human/bundestag_sentences.jsonl'
WIKIPEDIA_FILE = ROOT / 'data/processed/human/wikipedia_history_sentences.jsonl'
OUT_FILE       = ROOT / 'data/processed/human/combined_sentences.jsonl'
BACKUP_FILE    = ROOT / 'data/processed/human/combined_sentences_800k_confirmed.jsonl'

SEED = 42


def sha256(text: str) -> str:
    return hashlib.sha256(text.strip().lower().encode()).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def sample_bundestag(records: list[dict], target: int, rng: random.Random) -> list[dict]:
    """Proportionally sample `target` sentences across all periods present,
    weighted by each period's share of the raw pool."""
    by_period: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_period[rec['source']].append(rec)

    total = len(records)
    selected: list[dict] = []
    for period, period_records in sorted(by_period.items()):
        rng.shuffle(period_records)
        share = len(period_records) / total
        n = round(target * share)
        selected.extend(period_records[:n])
        print(f'    {period}: {len(period_records):,} available -> {n:,} sampled ({share:.1%} share)')

    return selected


def sample_uniform(records: list[dict], target: int, rng: random.Random) -> list[dict]:
    rng.shuffle(records)
    return records[:target]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--target', type=int, default=1_000_000,
                        help='Total human sentences to sample (default 1,000,000, split 50/50 by domain)')
    args = parser.parse_args()

    half = args.target // 2

    print(f'Loading {BUNDESTAG_FILE.name} …')
    bundestag = load_jsonl(BUNDESTAG_FILE)
    print(f'  {len(bundestag):,} sentences loaded across {len({r["source"] for r in bundestag})} periods')

    print(f'Loading {WIKIPEDIA_FILE.name} …')
    wikipedia = load_jsonl(WIKIPEDIA_FILE)
    print(f'  {len(wikipedia):,} sentences loaded')

    rng = random.Random(SEED)

    print(f'\nSampling political half ({half:,} target, proportional across periods):')
    political = sample_bundestag(bundestag, half, rng)

    print(f'\nSampling historical half ({half:,} target, uniform from Wikipedia pool):')
    historical = sample_uniform(wikipedia, half, rng)

    combined = political + historical
    rng.shuffle(combined)

    print(f'\nDeduplicating combined selection ({len(combined):,} sentences) …')
    seen: set[str] = set()
    deduped: list[dict] = []
    for rec in combined:
        h = sha256(rec['text'])
        if h in seen:
            continue
        seen.add(h)
        rec['split'] = ''
        deduped.append(rec)
    n_dropped = len(combined) - len(deduped)
    print(f'  Dropped {n_dropped:,} cross-source duplicates -> {len(deduped):,} unique sentences')

    if OUT_FILE.exists():
        print(f'\nBacking up existing {OUT_FILE.name} -> {BACKUP_FILE.name} (preserves the confirmed 800k-corpus results)')
        shutil.copy2(OUT_FILE, BACKUP_FILE)

    with open(OUT_FILE, 'w', encoding='utf-8') as f:
        for rec in deduped:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')

    by_source_final = defaultdict(int)
    for rec in deduped:
        by_source_final[rec['source']] += 1
    print(f'\nWrote {len(deduped):,} sentences to {OUT_FILE}')
    for source, n in sorted(by_source_final.items()):
        print(f'    {source}: {n:,}')
    print('\nNext: python scripts/preprocessing/assign_splits_combined.py')


if __name__ == '__main__':
    main()
