"""
Combine the raw per-model AI generation files into a single AI corpus for
training.

Reads  data/processed/ai/ai_sentences_gemma3_political.jsonl
       data/processed/ai/ai_sentences_gemma3_historical.jsonl
       data/processed/ai/ai_sentences_qwen2.5.jsonl
       data/processed/ai/ai_sentences_qwen_historical.jsonl
       data/processed/ai/ai_sentences_mistral.jsonl
       data/processed/ai/ai_sentences_mistral_historical.jsonl
       data/processed/ai/ai_sentences_llama3.1.jsonl
       data/processed/ai/ai_sentences_llama3.1_historical.jsonl
Writes data/processed/ai/ai_sentences_all.jsonl

Each source file already carries a per-record 'split' from generation-time
(80/20 train/test), which does not match the 80/10/10 train/val/test scheme
the human side and the training scripts expect. This script discards that
field and re-assigns 80/10/10 splits stratified by source, matching
assign_splits_combined.py's convention on the human side.

Also re-applies SHA-256 dedup across all AI sources, and against the current
human corpus (data/processed/human/combined_sentences.jsonl), to confirm the
zero-overlap guarantee still holds after combining files generated at
different times.

Backs up the existing ai_sentences_all.jsonl (if present) before overwriting,
so the file behind the already-reported 800k-corpus results stays
reproducible.

Usage:
    python scripts/preprocessing/combine_ai_sources.py
"""

import hashlib
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

ROOT        = Path(__file__).resolve().parents[2]
AI_DIR      = ROOT / 'data/processed/ai'
HUMAN_FILE  = ROOT / 'data/processed/human/combined_sentences.jsonl'
OUT_FILE    = AI_DIR / 'ai_sentences_all.jsonl'
BACKUP_FILE = AI_DIR / 'ai_sentences_all_400k_confirmed.jsonl'

SOURCE_FILES = [
    'ai_sentences_gemma3_political.jsonl',
    'ai_sentences_gemma3_historical.jsonl',
    'ai_sentences_qwen2.5.jsonl',
    'ai_sentences_qwen_historical.jsonl',
    'ai_sentences_mistral.jsonl',
    'ai_sentences_mistral_historical.jsonl',
    'ai_sentences_llama3.1.jsonl',
    'ai_sentences_llama3.1_historical.jsonl',
]

TRAIN_FRAC = 0.80
VAL_FRAC   = 0.10
SEED       = 42


def sha256(text: str) -> str:
    return hashlib.sha256(text.strip().lower().encode()).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        print(f'    [!] missing, skipped: {path.name}')
        return []
    records = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main():
    print('Loading human corpus (for cross-corpus dedup check) …')
    human_hashes = {sha256(json.loads(l)['text']) for l in HUMAN_FILE.read_text(encoding='utf-8').splitlines() if l.strip()}
    print(f'  {len(human_hashes):,} human hashes loaded')

    print('\nLoading AI source files:')
    all_records: list[dict] = []
    for fname in SOURCE_FILES:
        recs = load_jsonl(AI_DIR / fname)
        print(f'    {fname}: {len(recs):,}')
        all_records.extend(recs)
    print(f'  {len(all_records):,} raw AI records loaded')

    print('\nDeduplicating (within AI, and against human corpus) …')
    seen: set[str] = set()
    deduped: list[dict] = []
    n_intra_dup = 0
    n_human_overlap = 0
    for rec in all_records:
        h = sha256(rec['text'])
        if h in human_hashes:
            n_human_overlap += 1
            continue
        if h in seen:
            n_intra_dup += 1
            continue
        seen.add(h)
        deduped.append(rec)
    print(f'  Dropped {n_intra_dup:,} intra-AI duplicates, {n_human_overlap:,} human-corpus overlaps')
    print(f'  {len(deduped):,} unique AI sentences remain')

    print('\nAssigning 80/10/10 splits (stratified by source) …')
    rng = random.Random(SEED)
    by_source: dict[str, list[int]] = defaultdict(list)
    for i, rec in enumerate(deduped):
        by_source[rec['source']].append(i)

    for source, indices in sorted(by_source.items()):
        rng.shuffle(indices)
        n       = len(indices)
        n_train = int(n * TRAIN_FRAC)
        n_val   = int(n * VAL_FRAC)
        for idx in indices[:n_train]:
            deduped[idx]['split'] = 'train'
        for idx in indices[n_train:n_train + n_val]:
            deduped[idx]['split'] = 'val'
        for idx in indices[n_train + n_val:]:
            deduped[idx]['split'] = 'test'
        print(f'    {source}: {n:,} (train {n_train:,} / val {n_val:,} / test {n - n_train - n_val:,})')

    if OUT_FILE.exists() and not BACKUP_FILE.exists():
        print(f'\nBacking up existing {OUT_FILE.name} -> {BACKUP_FILE.name} (preserves the confirmed 800k-corpus results)')
        shutil.copy2(OUT_FILE, BACKUP_FILE)

    with open(OUT_FILE, 'w', encoding='utf-8') as f:
        for rec in deduped:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')

    print(f'\nWrote {len(deduped):,} sentences to {OUT_FILE}')


if __name__ == '__main__':
    main()
