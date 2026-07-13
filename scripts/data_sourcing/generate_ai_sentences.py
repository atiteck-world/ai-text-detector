"""
Script 03: Generate AI-written German sentences using local Ollama models.
==========================================================================
Uses few-shot prompting with randomly sampled human sentences as stylistic
examples. This ensures AI text covers the same topical distribution and
register as the human corpus.

Output: data/processed/ai/<output_file>
        {"text": "...", "label": 1, "source": "ollama_<model>",
         "domain": "political|historical", "split": "train"|"test"}

Splits are assigned at generation time (default 80% train / 20% test)
so each output file is self-contained and reproducible.

Usage:
    # Political domain (Bundestag)
    python scripts/data_sourcing/03_generate_ai_text.py \
        --model qwen2.5:7b \
        --domain political \
        --target 5000 \
        --output ai_sentences_qwen_political.jsonl

    # Historical domain (Wikipedia)
    python scripts/data_sourcing/03_generate_ai_text.py \
        --model llama3.1:8b \
        --domain historical \
        --target 5000 \
        --output ai_sentences_llama_historical.jsonl
"""

import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path

import ollama

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT      = Path(__file__).resolve().parents[2]
OUT_DIR   = ROOT / 'data/processed/ai'

HUMAN_SOURCES = {
    'political':  ROOT / 'data/processed/human/bundestag_sentences.jsonl',
    'historical': ROOT / 'data/processed/human/wikipedia_history_sentences.jsonl',
}

# ── Quality thresholds ────────────────────────────────────────────────────────

MIN_LEN   = 60
MAX_LEN   = 600
MIN_ALPHA = 0.60
MIN_WORDS = 8

# ── Helpers ───────────────────────────────────────────────────────────────────

_ABBREV_RE = re.compile(
    r'\b(Dr|Prof|Nr|Abs|Parl|Mrd|Mio|bzw|ca|ggf|Art|usw|etc|d\.h|z\.B|u\.a)\.',
    re.IGNORECASE
)

def split_sentences(text: str) -> list[str]:
    protected = _ABBREV_RE.sub(r'\1◦', text)
    protected = re.sub(r'(\d+)\.', r'\1◦', protected)
    parts     = re.split(r'(?<=[.!?])\s+(?=[A-ZÄÖÜ„])', protected)
    return [p.replace('◦', '.').strip() for p in parts]


def passes_quality(text: str) -> bool:
    if '\n' in text:
        return False
    if len(text) < MIN_LEN or len(text) > MAX_LEN:
        return False
    if sum(c.isalpha() for c in text) / len(text) < MIN_ALPHA:
        return False
    if len(text.split()) < MIN_WORDS:
        return False
    # Reject non-Latin scripts (Chinese, Japanese, Cyrillic)
    if re.search(r'[\u4e00-\u9fff\u3040-\u30ff\u0400-\u04ff]', text):
        return False
    # Reject slash artifacts
    if re.search(r'\w/\w', text):
        return False
    # Reject sentences starting lowercase
    if text and text[0].islower():
        return False
    # Reject numbered list items
    if re.match(r'^\d+[\.\)]\s', text.strip()):
        return False
    # Reject meta-instructions leaking into output
    if re.search(r'(ohne Nummerierung|ohne Erklärung|Wichtig:|Antworte|NUR auf Deutsch)', text):
        return False
    # Reject multiple English content words
    english_indicators = {
        'the', 'and', 'that', 'with', 'for', 'this', 'from', 'are',
        'stone', 'industry', 'foundation', 'cornerstone', 'growth',
    }
    words_lower = {w.lower().strip('.,;:()') for w in text.split()}
    if len(words_lower & english_indicators) >= 2:
        return False
    return True


def sha256(text: str) -> str:
    return hashlib.sha256(text.strip().lower().encode()).hexdigest()


def load_human_sentences(source_file: Path) -> list[str]:
    """Load all human sentences from a JSONL file."""
    sentences = []
    with open(source_file, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                sentences.append(json.loads(line)['text'])
    return sentences


def build_few_shot_prompt(examples: list[str], domain: str) -> list[dict]:
    """
    Build a few-shot prompt using real human sentences as stylistic examples.
    The model is asked to generate new sentences in the same style and domain.
    """
    example_text = '\n'.join(f'• {s}' for s in examples)

    if domain == 'political':
        system = (
            'Du bist ein erfahrener Bundestagsabgeordneter. '
            'Du schreibst im Stil authentischer deutscher Plenarbeiträge — '
            'sachlich, argumentativ, mit parlamentarischer Sprache.'
        )
        instruction = (
            'Hier sind echte Sätze aus Bundestagsdebatten:\n\n'
            f'{example_text}\n\n'
            'Formuliere fünf neue Sätze im exakt gleichen Stil und über '
            'ähnliche politische Themen. Schreibe wie ein echter Parlamentarier.\n\n'
            'Antworte NUR auf Deutsch. Keine Nummerierung, keine Einleitung, '
            'keine Erklärungen. Nur die fünf Sätze.'
        )
    else:  # historical
        system = (
            'Du bist ein deutschsprachiger Historiker und Sachbuchautor. '
            'Du schreibst im Stil akademischer deutscher Geschichtstexte — '
            'präzise, informativ, mit historischem Fachvokabular.'
        )
        instruction = (
            'Hier sind echte Sätze aus deutschen Geschichtstexten:\n\n'
            f'{example_text}\n\n'
            'Formuliere fünf neue Sätze im exakt gleichen Stil und über '
            'ähnliche historische Themen. Schreibe wie ein Historiker.\n\n'
            'Antworte NUR auf Deutsch. Keine Nummerierung, keine Einleitung, '
            'keine Erklärungen. Nur die fünf Sätze.'
        )

    return [
        {'role': 'system', 'content': system},
        {'role': 'user',   'content': instruction},
    ]


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Generate AI German sentences using few-shot prompting'
    )
    parser.add_argument('--model',   default='qwen2.5:7b',
                        help='Ollama model name')
    parser.add_argument('--domain',  default='political',
                        choices=['political', 'historical'],
                        help='Domain: political (Bundestag) or historical (Wikipedia)')
    parser.add_argument('--target',  type=int, default=5000,
                        help='Target number of sentences')
    parser.add_argument('--temp',    type=float, default=0.7,
                        help='Sampling temperature (default: 0.7)')
    parser.add_argument('--seed',    type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--n_examples', type=int, default=3,
                        help='Number of human examples per prompt (default: 3)')
    parser.add_argument('--train_ratio', type=float, default=0.8,
                        help='Fraction of sentences assigned to train split (default: 0.8)')
    parser.add_argument('--output',  default=None,
                        help='Output filename (default: auto-generated)')
    args = parser.parse_args()

    # Every Nth sentence is test; the rest are train.
    # E.g. train_ratio=0.8 → test_every=5 → positions 4,9,14,… are test.
    test_every = round(1.0 / (1.0 - args.train_ratio))

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Auto-generate output filename if not specified
    model_slug = args.model.replace(':', '_').replace('.', '_')
    out_filename = args.output or f'ai_sentences_{model_slug}_{args.domain}.jsonl'
    out_path = OUT_DIR / out_filename

    # Load human source sentences
    source_file = HUMAN_SOURCES[args.domain]
    if not source_file.exists():
        print(f'[!] Human source file not found: {source_file}')
        print(f'    Run the appropriate scraper first.')
        return

    print(f'[→] Loading human sentences from {source_file.name} …')
    human_sentences = load_human_sentences(source_file)
    print(f'    Loaded {len(human_sentences):,} human sentences')

    # Set random seed
    rng = random.Random(args.seed)

    # Resume if output file already exists
    seen:  set[str] = set()
    saved: int      = 0

    if out_path.exists():
        for line in out_path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                rec = json.loads(line)
                seen.add(sha256(rec['text']))
                saved += 1
        if saved > 0:
            print(f'[→] Resuming — {saved:,} sentences already saved.')

    source_tag = f'ollama_{model_slug}'

    print(f'\n  Model       : {args.model}')
    print(f'  Domain      : {args.domain}')
    print(f'  Target      : {args.target:,} sentences')
    print(f'  Train ratio : {args.train_ratio:.0%}  (test every {test_every}th sentence)')
    print(f'  Temp        : {args.temp}')
    print(f'  Seed        : {args.seed}')
    print(f'  Output      : {out_path}')
    print()

    out_fh   = open(out_path, 'a', encoding='utf-8')
    calls    = 0
    t0       = time.time()

    while saved < args.target:
        # Sample random human sentences as few-shot examples
        examples = rng.sample(human_sentences, k=args.n_examples)
        messages = build_few_shot_prompt(examples, args.domain)
        calls   += 1

        try:
            response = ollama.chat(
                model=args.model,
                messages=messages,
                options={
                    'temperature': args.temp,
                    'seed':        args.seed,
                },
            )
            raw = response['message']['content'].strip()
        except Exception as exc:
            print(f'\n  [!] Ollama error: {exc}')
            time.sleep(2)
            continue

        # Split response line-by-line first so that bullet-separated responses
        # (lines starting with •, -, *) are processed as individual sentences
        # rather than a single multi-line record.
        new_this_call = 0
        lines = raw.splitlines()
        sentences_from_response: list[str] = []
        for line in lines:
            line = re.sub(r'^\s*[•\-\*]\s*', '', line).strip()
            if line:
                sentences_from_response.extend(split_sentences(line))

        for sentence in sentences_from_response:
            if not passes_quality(sentence):
                continue
            h = sha256(sentence)
            if h in seen:
                continue
            seen.add(h)

            split = 'test' if (saved % test_every) == (test_every - 1) else 'train'
            record = {
                'text':   sentence,
                'label':  1,
                'source': source_tag,
                'domain': args.domain,
                'split':  split,
            }
            out_fh.write(json.dumps(record, ensure_ascii=False) + '\n')
            saved          += 1
            new_this_call  += 1
            if saved >= args.target:
                break

        elapsed = time.time() - t0
        rate    = saved / elapsed if elapsed > 0 else 0
        eta     = (args.target - saved) / rate if rate > 0 else float('inf')
        print(
            f'\r  calls={calls:4d}  saved={saved:5,}/{args.target:,}'
            f'  +{new_this_call}  rate={rate:.1f}/s  eta={eta/60:.1f}min   ',
            end='', flush=True
        )

    out_fh.close()
    elapsed = time.time() - t0
    print(f'\n\n  Done — {saved:,} sentences saved to {out_path}')
    print(f'  Total time: {elapsed/60:.1f} minutes')
    print(f'  Total API calls: {calls:,}')
    print(f'  Avg sentences per call: {saved/calls:.1f}')


if __name__ == '__main__':
    main()