"""
Extract sentence embeddings using deepset/gbert-base.

Reads  data/processed/human/combined_sentences.jsonl   — must have split field already assigned
Writes data/processed/embeddings/human_embeddings.npy  — float32 array (N, 768)
       data/processed/embeddings/human_meta.jsonl      — one record per row, split preserved

Checkpoint/resume: embeddings already saved to the .npy are skipped on restart.
Progress and estimated time are printed to stdout.

--train_sample caps how many TRAIN-split sentences get embedded (val/test are
always embedded in full, since evaluation needs them complete). Useful when
only a downstream subsample is ever actually used for training (e.g.
train_ocsvm.py's default --subsample 100_000) and embedding the full pool
would be wasted CPU time.

Usage:
    python scripts/preprocessing/extract_embeddings.py [--batch_size 32] [--max_length 128]
    python scripts/preprocessing/extract_embeddings.py --train_sample 150000
"""

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import BertModel, BertTokenizer

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT         = Path(__file__).resolve().parents[2]
INPUT_JSONL  = ROOT / 'data/processed/human/combined_sentences.jsonl'
OUT_DIR      = ROOT / 'data/processed/embeddings'
OUT_EMB      = OUT_DIR / 'human_embeddings.npy'
OUT_META     = OUT_DIR / 'human_meta.jsonl'
CKPT_EMB     = OUT_DIR / 'human_embeddings_ckpt.npy'
CKPT_META    = OUT_DIR / 'human_meta_ckpt.jsonl'

MODEL_NAME   = 'deepset/gbert-base'


# ── Helpers ───────────────────────────────────────────────────────────────────

def mean_pool(token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Average token embeddings, ignoring padding."""
    mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size',  type=int, default=32)
    parser.add_argument('--max_length',  type=int, default=128)
    parser.add_argument('--train_sample', type=int, default=None,
                        help='Cap on TRAIN-split sentences to embed (val/test always embedded in full). '
                             'Default: no cap.')
    parser.add_argument('--seed',        type=int, default=42,
                        help='Seed for the --train_sample draw (default 42).')
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load records ──────────────────────────────────────────────────────────
    print(f'[1/4] Loading {INPUT_JSONL} …')
    records = [json.loads(l) for l in INPUT_JSONL.read_text(encoding='utf-8').splitlines() if l.strip()]
    print(f'      {len(records):,} sentences available')

    # ── Optionally cap the train split ────────────────────────────────────────
    if args.train_sample is not None:
        by_split_records = defaultdict(list)
        for r in records:
            by_split_records[r['split']].append(r)
        train_records = by_split_records['train']
        if len(train_records) > args.train_sample:
            rng = random.Random(args.seed)
            train_records = rng.sample(train_records, args.train_sample)
        records = train_records + by_split_records['val'] + by_split_records['test']
        print(f'      --train_sample {args.train_sample:,} applied (seed {args.seed}) '
              f'-> {len(train_records):,} train + {len(by_split_records["val"]):,} val '
              f'+ {len(by_split_records["test"]):,} test = {len(records):,} total to embed')

    n_total = len(records)

    # ── Already-complete short-circuit (for safe/fast reruns in automated pipelines) ──
    if OUT_EMB.exists() and OUT_META.exists():
        existing_n = sum(1 for _ in OUT_META.open(encoding='utf-8'))
        if existing_n == n_total:
            print(f'\n  {OUT_EMB.name} and {OUT_META.name} already exist with the '
                  f'expected {n_total:,} rows — nothing to do. Delete them (or change '
                  f'--train_sample) to force a re-extraction.')
            return

    # ── Read existing splits (assigned by assign_splits_combined.py) ──────────
    print('[2/4] Reading splits from combined_sentences.jsonl …')
    counts = defaultdict(int)
    for r in records:
        counts[r['split']] += 1
    for split in ('train', 'val', 'test'):
        print(f'      {split}: {counts[split]:,}')

    # ── Resume detection ──────────────────────────────────────────────────────
    start_idx = 0
    embeddings_so_far = []

    if CKPT_EMB.exists() and CKPT_META.exists():
        done = sum(1 for _ in CKPT_META.open(encoding='utf-8'))
        if 0 < done < n_total:
            print(f'      Resuming from checkpoint at row {done:,}')
            embeddings_so_far = list(np.load(str(CKPT_EMB)))
            start_idx = done
        elif done >= n_total:
            print('      Checkpoint is complete — copying to final output.')
            import shutil
            shutil.copy(CKPT_EMB, OUT_EMB)
            shutil.copy(CKPT_META, OUT_META)
            print('Done.')
            return

    # ── Load model ────────────────────────────────────────────────────────────
    print(f'[3/4] Loading {MODEL_NAME} …')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'      Device: {device}')
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    model     = BertModel.from_pretrained(MODEL_NAME).to(device).eval()

    # ── Extract embeddings ────────────────────────────────────────────────────
    print('[4/4] Extracting embeddings …')
    texts     = [r['text'] for r in records]
    remaining = texts[start_idx:]
    bs        = args.batch_size

    ckpt_meta_fh = open(CKPT_META, 'a', encoding='utf-8') if start_idx > 0 else open(CKPT_META, 'w', encoding='utf-8')

    with torch.no_grad():
        for batch_start in tqdm(range(0, len(remaining), bs), unit='batch'):
            batch_texts = remaining[batch_start:batch_start + bs]
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors='pt',
            ).to(device)

            outputs = model(**encoded)
            vecs    = mean_pool(outputs.last_hidden_state, encoded['attention_mask'])
            embeddings_so_far.extend(vecs.cpu().float().numpy())

            global_idx = start_idx + batch_start
            for rec in records[global_idx:global_idx + len(batch_texts)]:
                ckpt_meta_fh.write(json.dumps(rec, ensure_ascii=False) + '\n')

            # Save checkpoint every 500 batches
            if (batch_start // bs + 1) % 500 == 0:
                np.save(str(CKPT_EMB), np.array(embeddings_so_far, dtype=np.float32))
                ckpt_meta_fh.flush()

    ckpt_meta_fh.close()

    # ── Save final outputs ────────────────────────────────────────────────────
    emb_array = np.array(embeddings_so_far, dtype=np.float32)
    np.save(str(OUT_EMB), emb_array)

    with open(OUT_META, 'w', encoding='utf-8') as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')

    print(f'\n  Embeddings : {OUT_EMB}  shape={emb_array.shape}')
    print(f'  Metadata   : {OUT_META}')

    # Clean up checkpoint files
    CKPT_EMB.unlink(missing_ok=True)
    CKPT_META.unlink(missing_ok=True)


if __name__ == '__main__':
    t0 = time.time()
    main()
    print(f'\nTotal time: {(time.time() - t0) / 60:.1f} min')