"""
Generate AI-written German political speech sentences using a local ollama model.

Output: data/processed/ai/ai_sentences.jsonl
        {"text": "...", "label": 1, "source": "ollama_<model>",
         "split": "train"|"test", "prompt_idx": <int>}

Splits are assigned at generation time (default 80% train / 20% test) so the
file is self-contained and reproducible. Run once per model; the dedup hash
prevents cross-model duplicates accumulating in the same file.

Prompts span a broad range of topics and speech contexts (Bundestag debate,
government statement, opposition critique, committee hearing) so the AI output
covers the same stylistic space as the human training data.

Usage:
    python scripts/data_sourcing/generate_ai_text.py --model qwen2.5:7b
    python scripts/data_sourcing/generate_ai_text.py --model qwen2.5:7b --target 5000
    python scripts/data_sourcing/generate_ai_text.py --model mistral:7b-instruct --target 5000
"""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import ollama

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT     = Path(__file__).resolve().parents[2]
OUT_DIR  = ROOT / 'data/processed/ai'
OUT_FILE = OUT_DIR / 'ai_sentences.jsonl'

# ── Quality thresholds (mirrors bundestag_scraper.py) ─────────────────────────

MIN_LEN        = 60
MAX_LEN        = 600
MIN_ALPHA      = 0.60
MIN_WORDS      = 8

# ── Prompt templates ──────────────────────────────────────────────────────────
# Each entry is (system_context, user_prompt).
# We rotate through all of them to maximise stylistic diversity.

PROMPTS = [
    # Economy & finance
    (
        "Du bist ein Bundestagsabgeordneter und hältst eine Rede im Plenum.",
        "Formuliere drei Sätze über die Notwendigkeit von Haushaltsdisziplin und solider Finanzpolitik in Deutschland."
    ),
    (
        "Du bist Bundeswirtschaftsminister und gibst eine Regierungserklärung ab.",
        "Formuliere drei Sätze darüber, wie Deutschland seine Wettbewerbsfähigkeit in der globalen Wirtschaft stärken kann."
    ),
    (
        "Du bist Oppositionspolitiker im Deutschen Bundestag.",
        "Formuliere drei Sätze mit Kritik an der Wirtschaftspolitik der Bundesregierung und der steigenden Staatsverschuldung."
    ),
    # Europe & foreign policy
    (
        "Du bist Bundesaußenminister und sprichst im Bundestag über Europapolitik.",
        "Formuliere drei Sätze über die Bedeutung der europäischen Integration und der deutsch-französischen Zusammenarbeit."
    ),
    (
        "Du bist Mitglied des Auswärtigen Ausschusses des Bundestages.",
        "Formuliere drei Sätze über die Herausforderungen der deutschen Außenpolitik angesichts globaler Sicherheitsrisiken."
    ),
    (
        "Du bist Bundestagsabgeordneter der Opposition.",
        "Formuliere drei Sätze mit Kritik an der Europapolitik der Bundesregierung und fehlender europäischer Solidarität."
    ),
    # Climate & environment
    (
        "Du bist Bundesumweltminister und hältst eine Rede zur Klimapolitik.",
        "Formuliere drei Sätze über die Notwendigkeit eines ambitionierten Klimaschutzes und den Ausbau erneuerbarer Energien."
    ),
    (
        "Du bist Industriepolitiker und sprichst im Bundestag.",
        "Formuliere drei Sätze darüber, wie Klimaschutz und wirtschaftliche Wettbewerbsfähigkeit miteinander vereinbart werden können."
    ),
    # Social policy & demographics
    (
        "Du bist Bundesarbeitsminister und sprichst über Sozialpolitik.",
        "Formuliere drei Sätze über die Reform des Rentensystems und die Sicherung sozialer Gerechtigkeit in einer alternden Gesellschaft."
    ),
    (
        "Du bist sozialpolitische Sprecherin deiner Fraktion im Bundestag.",
        "Formuliere drei Sätze über die Notwendigkeit, Kinderarmut zu bekämpfen und Chancengleichheit in der Bildung herzustellen."
    ),
    # Rule of law & democracy
    (
        "Du bist Bundesjustizminister und hältst eine Grundsatzrede zur Demokratie.",
        "Formuliere drei Sätze über die Bedeutung des Rechtsstaates und den Schutz demokratischer Institutionen."
    ),
    (
        "Du bist Abgeordneter und sprichst über innere Sicherheit.",
        "Formuliere drei Sätze über die Herausforderungen durch politischen Extremismus und die Stärkung der Sicherheitsbehörden."
    ),
    # Defence & security
    (
        "Du bist Bundesverteidigungsminister und gibst eine Erklärung im Bundestag ab.",
        "Formuliere drei Sätze über die Verantwortung Deutschlands im Rahmen der NATO und zur Verteidigung der europäischen Sicherheitsordnung."
    ),
    # Digital policy
    (
        "Du bist digitalpolitischer Sprecher deiner Fraktion im Bundestag.",
        "Formuliere drei Sätze über die Chancen und Risiken der Digitalisierung für Wirtschaft und Gesellschaft."
    ),
    # Immigration & integration
    (
        "Du bist innenpolitischer Sprecher und hältst eine Rede zur Migrationspolitik.",
        "Formuliere drei Sätze über eine geordnete Einwanderungspolitik und die Integration von Zugewanderten in die Gesellschaft."
    ),
    # Health policy
    (
        "Du bist Bundesgesundheitsminister und sprichst im Bundestag.",
        "Formuliere drei Sätze über die Reform des Gesundheitssystems und die Sicherstellung der Versorgungsqualität."
    ),
    # Parliamentary procedure and reform
    (
        "Du bist Verfassungsrechtler und Abgeordneter im Bundestag.",
        "Formuliere drei Sätze über die Notwendigkeit einer Parlamentsreform zur Stärkung der gesetzgebenden Funktion des Bundestages."
    ),
    # Long-form argumentation
    (
        "Du bist erfahrener Bundestagsabgeordneter in einer langen Plenardebatte.",
        "Formuliere einen ausführlichen, argumentativen Satz über die Notwendigkeit, kurzfristige Haushaltszwänge mit langfristigen Investitionen in Bildung und Infrastruktur in Einklang zu bringen."
    ),
    (
        "Du bist Fraktionsvorsitzender und hältst eine programmatische Rede.",
        "Formuliere einen langen, argumentativen Satz darüber, wie eine moderne Industriegesellschaft gleichzeitig ökologisch nachhaltig, sozial gerecht und wirtschaftlich wettbewerbsfähig sein kann."
    ),
]

# ── Helpers ───────────────────────────────────────────────────────────────────

_ABBREV_RE = re.compile(
    r'\b(Dr|Prof|Nr|Abs|Parl|Mrd|Mio|bzw|ca|ggf|Art|usw|etc|d\.h|z\.B|u\.a)\.',
    re.IGNORECASE
)

def split_sentences(text: str) -> list[str]:
    protected = _ABBREV_RE.sub(r'\1◦', text)
    protected = re.sub(r'(\d+)\.', r'\1◦', protected)
    parts = re.split(r'(?<=[.!?])\s+(?=[A-ZÄÖÜ„])', protected)
    return [p.replace('◦', '.').strip() for p in parts]


def passes_quality(text: str) -> bool:
    if len(text) < MIN_LEN or len(text) > MAX_LEN:
        return False
    if sum(c.isalpha() for c in text) / len(text) < MIN_ALPHA:
        return False
    if len(text.split()) < MIN_WORDS:
        return False
    # Reject garbled column-merge artifacts
    if re.search(r'[.!?]\s+[a-zäöüß][a-zäöüß]{2,}', text):
        return False
    # Reject CJK / Arabic / Cyrillic script bleed
    if re.search(r'[一-鿿぀-ヿ؀-ۿЀ-ӿ]', text):
        return False
    # Reject mid-word slashes ("als/Foundation", "Die/momentane")
    if re.search(r'\w/\w', text):
        return False
    return True


def sha256(text: str) -> str:
    return hashlib.sha256(text.strip().lower().encode()).hexdigest()


def build_prompt(system: str, user: str) -> list[dict]:
    return [
        {'role': 'system', 'content': system},
        {'role': 'user',   'content': (
            user + '\n\n'
            'Wichtig: Antworte NUR mit den deutschen Sätzen, ohne Nummerierung, '
            'ohne Erklärungen, ohne Einleitung.'
        )},
    ]


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',       default='qwen2.5:7b',
                        help='Ollama model name (must be pulled first)')
    parser.add_argument('--target',      type=int,   default=5000,
                        help='Target number of sentences to generate')
    parser.add_argument('--temp',        type=float, default=0.9,
                        help='Sampling temperature')
    parser.add_argument('--train_ratio', type=float, default=0.8,
                        help='Fraction of sentences assigned to train split (default 0.8)')
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Every Nth sentence is test; the rest are train.
    # E.g. train_ratio=0.8 → test_every=5 → positions 4,9,14,… are test.
    test_every = round(1.0 / (1.0 - args.train_ratio))

    seen:     set[str] = set()
    saved:    int      = 0
    attempts: int      = 0
    source    = f'ollama_{args.model.replace(":", "_")}'

    # Resume if output file already exists — continue the counter from where it stopped.
    if OUT_FILE.exists():
        for line in OUT_FILE.read_text(encoding='utf-8').splitlines():
            if line.strip():
                rec = json.loads(line)
                seen.add(sha256(rec['text']))
                saved += 1
        print(f'Resuming — {saved:,} sentences already saved.')

    out_fh = open(OUT_FILE, 'a', encoding='utf-8')
    prompt_idx = 0
    t0 = time.time()

    print(f'Model       : {args.model}')
    print(f'Target      : {args.target:,} sentences')
    print(f'Train ratio : {args.train_ratio:.0%}  (test every {test_every}th sentence)')
    print()

    while saved < args.target:
        system, user = PROMPTS[prompt_idx % len(PROMPTS)]
        cur_prompt_idx = prompt_idx % len(PROMPTS)
        prompt_idx += 1
        attempts += 1

        try:
            response = ollama.chat(
                model=args.model,
                messages=build_prompt(system, user),
                options={'temperature': args.temp},
            )
            raw = response['message']['content'].strip()
            # Strip numbered-list markers and markdown bold that qwen2.5 often adds
            raw = re.sub(r'(?m)^\s*\d+[.)]\s*', '', raw)
            raw = re.sub(r'\*{1,2}([^*]+)\*{1,2}', r'\1', raw)
        except Exception as exc:
            print(f'  [!] ollama error: {exc}')
            time.sleep(2)
            continue

        new_this_call = 0
        for sentence in split_sentences(raw):
            if not passes_quality(sentence):
                continue
            h = sha256(sentence)
            if h in seen:
                continue
            seen.add(h)
            split = 'test' if (saved % test_every) == (test_every - 1) else 'train'
            record = {
                'text':       sentence,
                'label':      1,
                'source':     source,
                'split':      split,
                'prompt_idx': cur_prompt_idx,
            }
            out_fh.write(json.dumps(record, ensure_ascii=False) + '\n')
            saved += 1
            new_this_call += 1
            if saved >= args.target:
                break

        elapsed = time.time() - t0
        rate    = saved / elapsed if elapsed > 0 else 0
        eta     = (args.target - saved) / rate if rate > 0 else float('inf')
        print(
            f'\r  calls={attempts:4d}  saved={saved:5,}/{args.target:,}'
            f'  +{new_this_call}  rate={rate:.1f}/s  eta={eta/60:.1f}min   ',
            end='', flush=True
        )

    out_fh.close()
    print(f'\n\nDone — {saved:,} AI sentences saved to {OUT_FILE}')


if __name__ == '__main__':
    main()
