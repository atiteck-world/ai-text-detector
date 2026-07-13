"""
Script 03: Bundestag — Extract Sessions
========================================
Processes XML files from downloaded Bundestag period folders.
Pre-loads SHA-256 hashes from the existing bundestag_sentences.jsonl so
no sentence is added twice. Appends new sentences to the same file.

By default processes all periods found in data/raw/bundestag/ that are
not already covered by the pp151719 folder. Pass --periods to target
specific periods only.

Usage:
    python scripts/data_sourcing/03_bundestag_scraper_remaining.py
    python scripts/data_sourcing/03_bundestag_scraper_remaining.py --periods 12 13 14 16 18
    python scripts/data_sourcing/03_bundestag_scraper_remaining.py --dry_run
"""

import re
import json
import hashlib
import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT       = Path(__file__).resolve().parents[2]
RAW_DIR    = ROOT / 'data/raw/bundestag'
OUT_FILE   = ROOT / 'data/processed/human/bundestag_sentences.jsonl'

# Already-processed folders → set of filenames covered
ALREADY_PROCESSED_DIR = RAW_DIR / 'pp151719'

# Folders to process now
NEW_DIRS = [
    RAW_DIR / 'pp11',
    RAW_DIR / 'pp15',
    RAW_DIR / 'pp17',
    RAW_DIR / 'pp19',
]

# ── Config (same as script 02) ────────────────────────────────────────────────

MIN_SENTENCE_LEN = 60
MAX_SENTENCE_LEN = 600
MIN_SPEECH_LEN   = 300
MIN_ALPHA_RATIO  = 0.60
MIN_WORD_COUNT   = 8

NOISE_PATTERNS = [
    r'^\s*\d+\s*$',
    r'Deutscher Bundestag.*Sitzung.*Berlin',
    r'^\s*\(A\)\s*\(C\)\s*$',
    r'^\s*\(B\)\s*\(D\)\s*$',
    r'^\s*\.\s+\.\s+\.',
    r'Beginn:\s+\d+',
    r'Ende:\s+\d+',
    r'Stenografischer Bericht',
    r'^\s*Redetext\b',
    r'^\s*Inhalt:\s*$',
    r'I\s+n\s+h\s+a\s+l\s+t',
    r'Tagesordnungspunkt\s+\d+',
    r'^\s*Anlage\s+\d+\s*$',
    r'Drucksache\s+\d+',
    r'Wahlausweis', r'Stimmkart', r'Namensaufruf',
    r'Feststellung\s+der\s+Beschlussfähigkeit',
    r'Wahl\s+des\s+Präsidenten\s+verbunden',
    r'Wahlkabine', r'Ausgabetisch', r'Wahlgang', r'Eidesleistung',
    r'Ausschuss\s+für',
    r'^\s*ZP\s+\d+',
    r'Nächste Sitzung',
    r'Liste der entschuldigten',
    r'Namensverzeichnis der Mitglieder',
    r'Amtliche Mitteilungen',
    r'^\s*\(Unterbrechung',
    r'Unterbrechung\s+von\s+\d+',
    r'^Das Wort hat\b',
    r'^Das Wort erteile ich\b',
    r'^\s*[A-ZÄÖÜ][a-zA-ZäöüÄÖÜß]{2,}\s+[A-ZÄÖÜ][a-zA-ZäöüÄÖÜß]{2,}\s*:\s',
]
NOISE_RE = [re.compile(p, re.IGNORECASE) for p in NOISE_PATTERNS]

CEREMONIAL_PATTERNS = [
    r'^Ich begrüße\b', r'^Wir freuen uns,\s+Herr\b',
    r'^Herzliche\s+Glückwünsche', r'^Ich\s+gratuliere\b',
    r'^Ich\s+darf\s+.{0,40}\s+bitten.*Platz',
    r'^Ich\s+rufe\s+.{0,40}\s+auf\s*[.:]',
    r'^Die\s+Sitzung\s+ist\s+(eröffnet|geschlossen|unterbrochen)',
    r'^Ich\s+eröffne\s+die\s+(Sitzung|Wahl|Aussprache)',
    r'^Ich\s+unterbreche\s+die\s+Sitzung',
    r'^Ich\s+schließe\s+die\s+(Sitzung|Aussprache)',
    r'^Die\s+Wahl\s+findet', r'^Gewählt\s+ist,\s+wer',
    r'^Bitte\s+kontrollieren\s+Sie', r'^Ich\s+bitte\s+die\s+Schriftführer',
    r'^Ich\s+bitte\s+Sie,\s+(sich|von|Platz|den\s+Namen)',
    r'^Haben\s+alle\s+Schriftführer', r'^Ich\s+eröffne\s+die\s+Wahl',
    r'zum\s+\d+\.\s+Geburtstag\s+gratulier',
    r'^Damit\s+ist\s+(der\s+Namensaufruf|die\s+Wahl)',
]
CEREMONIAL_RE = [re.compile(p, re.IGNORECASE) for p in CEREMONIAL_PATTERNS]

NON_SPEAKER_WORDS = {
    'inhalt', 'tagesordnung', 'redetext', 'stenografischer',
    'tagesordnungspunkt', 'anlage', 'drucksache', 'nächste',
}
NAME_TOKEN_RE = re.compile(r'[A-ZÄÖÜ][a-zäöüß]{2,}')
SPEAKER_RE    = re.compile(r'^([A-ZÄÖÜ][a-zA-ZäöüÄÖÜß\s\.\-,\(\)/]+?):\s*$')
ABBREVS       = ['Dr', 'Prof', 'Nr', 'Abs', 'Abb', 'Vgl', 'vgl',
                 'Parl', 'Mrd', 'Mio', 'bzw', 'ca', 'ggf', 'Art', 'usw', 'etc']
ABBREV_RE     = re.compile(r'\b(' + '|'.join(re.escape(a) for a in ABBREVS) + r')\.')
PAGE_HEADER_RE = re.compile(
    r'^(?:Alterspräsident(?:in|en)?|Vizepräsident(?:in|en)?'
    r'|Bundesminister(?:in|s|n)?)(?:\s+Dr\.)?(?:\s+[A-ZÄÖÜ][a-zäöüß]{3,})*\s*$'
)
PAGE_HEADER_PREFIX_RE = re.compile(
    r'^(?:Präsident(?:in)?|Alterspräsident(?:in|en)?|Vizepräsident(?:in|en)?'
    r'|Bundesminister(?:in|s|n)?)(?:\s+Dr\.)?(?:\s+[A-ZÄÖÜ][a-zäöüß]{3,}){1,3}\s+'
)


# ── Helpers (identical to script 02) ─────────────────────────────────────────

def sha256_hash(text: str) -> str:
    return hashlib.sha256(text.strip().lower().encode()).hexdigest()

def is_noise(line: str) -> bool:
    return any(p.search(line) for p in NOISE_RE)

def is_speaker_line(line: str) -> bool:
    line = line.strip()
    if not line.endswith(':') or len(line) > 120:
        return False
    candidate = line.rstrip(':').strip()
    if not NAME_TOKEN_RE.search(candidate):
        return False
    if any(w in candidate.lower() for w in NON_SPEAKER_WORDS):
        return False
    return bool(SPEAKER_RE.match(line))

def is_name_list(text: str) -> bool:
    segments = [s.strip() for s in text.split(',')]
    if len(segments) < 5:
        return False
    if sum(1 for s in segments if s and s[0].isupper()) / len(segments) > 0.70:
        return True
    words = text.split()
    if len(words) > 10 and sum(1 for w in words if w and w[0].islower()) < 3:
        return True
    return False

def is_ceremonial(text: str) -> bool:
    return any(p.search(text) for p in CEREMONIAL_RE)

def passes_quality_filter(text: str) -> bool:
    if len(text) < MIN_SENTENCE_LEN or len(text) > MAX_SENTENCE_LEN:
        return False
    if sum(c.isalpha() for c in text) / len(text) < MIN_ALPHA_RATIO:
        return False
    if len(text.split()) < MIN_WORD_COUNT:
        return False
    if is_name_list(text) or is_ceremonial(text):
        return False
    if re.search(r'[A-ZÄÖÜ][a-zA-ZäöüÄÖÜß]{2,} [A-ZÄÖÜ][a-zA-ZäöüÄÖÜß]{2,}\s*:\s', text):
        return False
    if re.search(r'https?://', text) or re.search(r'\S+@\S+\.\S+', text):
        return False
    if text.rstrip().endswith(':') or re.search(r'–\s*–\s*–', text):
        return False
    return True

def clean_text(text: str) -> str:
    text = re.sub(r'(\w)-\s+(\w)', r'\1\2', text)
    text = re.sub(r'\([^)]{1,500}\)', '', text)
    text = re.sub(r'\[[^\]]{1,80}\]', '', text)
    text = re.sub(r'Redetext\s+', '', text)
    text = re.sub(r'\b\d{5}\s*[A-D]\b', '', text)
    text = re.sub(r'(\s*\.\s*){3,}', ' ', text)
    text = re.sub(r'\s+–\s+$', '', text)
    text = re.sub(r'^\s*–\s+', '', text)
    return re.sub(r'\s+', ' ', text).strip()

def split_sentences(text: str) -> list[str]:
    protected = ABBREV_RE.sub(r'\1◦', text)
    protected = re.sub(r'(\d+)\.', r'\1◦', protected)
    sentences = []
    for s in re.split(r'(?<=[.!?])\s+(?=[A-ZÄÖÜ])', protected):
        s = s.replace('◦', '.').strip()
        if passes_quality_filter(s):
            sentences.append(s)
    return sentences

def parse_protocol_xml(xml_path: Path) -> dict:
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except ET.ParseError as e:
        print(f'\n  [!] XML parse error in {xml_path.name}: {e}')
        return {}

    period   = root.findtext('WAHLPERIODE', '').strip()
    raw_text = root.findtext('TEXT', '')
    if not raw_text:
        return {}

    lines, speeches = raw_text.splitlines(), []
    current_speaker, current_lines = None, []

    for line in lines:
        ls = line.strip()
        if not ls or is_noise(ls):
            continue
        if is_speaker_line(ls):
            if current_speaker and current_lines:
                speech_text = clean_text(' '.join(current_lines))
                if len(speech_text) >= MIN_SPEECH_LEN:
                    speeches.append(speech_text)
            current_speaker, current_lines = ls.rstrip(':').strip(), []
        else:
            if current_speaker:
                if not PAGE_HEADER_RE.match(ls):
                    ls = PAGE_HEADER_PREFIX_RE.sub('', ls)
                    if ls:
                        current_lines.append(ls)

    if current_speaker and current_lines:
        speech_text = clean_text(' '.join(current_lines))
        if len(speech_text) >= MIN_SPEECH_LEN:
            speeches.append(speech_text)

    return {'period': period, 'speeches': speeches}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--periods', type=int, nargs='+', default=None,
                        help='Wahlperioden to process (e.g. 12 13 14). '
                             'Default: all downloaded periods not in pp151719.')
    parser.add_argument('--dry_run', action='store_true',
                        help='Count files and estimate yield without writing')
    args = parser.parse_args()

    # ── Step 1: load existing hashes ─────────────────────────────────────────
    print('[1/4] Loading existing sentence hashes …')
    seen_hashes: set[str] = set()
    if OUT_FILE.exists():
        with open(OUT_FILE, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    seen_hashes.add(sha256_hash(json.loads(line)['text']))
    print(f'      {len(seen_hashes):,} existing sentences loaded')

    # ── Step 2: determine which files to process ──────────────────────────────
    print('\n[2/4] Identifying new XML files …')
    already_done = {p.name for p in ALREADY_PROCESSED_DIR.glob('*.xml')}

    if args.periods:
        # Process only the explicitly requested period folders
        dirs_to_scan = []
        for p in args.periods:
            d = RAW_DIR / f'pp{p:02d}'
            if d.exists():
                dirs_to_scan.append(d)
            else:
                print(f'      [!] {d} not found, skipping')
        # For explicitly requested periods, don't filter by already_done
        # (the hash dedup handles duplicates)
        new_files: list[Path] = []
        for d in dirs_to_scan:
            new_files.extend(sorted(d.glob('*.xml')))
    else:
        # Default: all downloaded period folders, skip files already in pp151719
        new_files = []
        for d in NEW_DIRS:
            if not d.exists():
                print(f'      [!] {d} not found, skipping')
                continue
            for xml in sorted(d.glob('*.xml')):
                if xml.name not in already_done:
                    new_files.append(xml)

    from collections import Counter
    period_counts = Counter(xml.name[:2] for xml in new_files)
    print(f'      {len(new_files):,} files to process:')
    for period, count in sorted(period_counts.items()):
        print(f'        p{period}: {count} files')

    if args.dry_run:
        print('\n[dry run] Estimated yield: '
              f'~{len(new_files) * 2000:,} sentences (≈2,000/file)')
        return

    # ── Step 3: process and append ────────────────────────────────────────────
    print('\n[3/4] Processing XML files …')
    new_sentences = 0
    duplicates    = 0

    with open(OUT_FILE, 'a', encoding='utf-8') as out_f:
        for xml_path in tqdm(new_files, unit='file'):
            result = parse_protocol_xml(xml_path)
            if not result or not result.get('speeches'):
                continue
            for speech_text in result['speeches']:
                for sentence in split_sentences(speech_text):
                    h = sha256_hash(sentence)
                    if h in seen_hashes:
                        duplicates += 1
                        continue
                    seen_hashes.add(h)
                    record = {
                        'text':   sentence,
                        'label':  0,
                        'source': f'bundestag_p{result["period"]}',
                        'split':  '',
                    }
                    out_f.write(json.dumps(record, ensure_ascii=False) + '\n')
                    new_sentences += 1

    # ── Step 4: summary ───────────────────────────────────────────────────────
    total = len(seen_hashes)
    print(f'\n[4/4] Done.')
    print(f'      New sentences added : {new_sentences:,}')
    print(f'      Duplicates skipped  : {duplicates:,}')
    print(f'      Total in file       : {total:,}')
    print(f'      Output              : {OUT_FILE}')


if __name__ == '__main__':
    main()
