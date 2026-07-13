"""
Script 02: Bundestag — Extract Speeches from Plain-Text XML
============================================================
Parses Bundestag plenary protocol XML files (all periods using
flat <TEXT> format) and extracts clean German political sentences.

Input:  XML files from:
        https://www.bundestag.de/services/opendata/plenarprotokolle
Output: data/processed/human/bundestag_sentences.jsonl

Each line:
  {"text": "...", "label": 0, "source": "bundestag_p19", "split": ""}

Usage:
    python scripts/data_sourcing/02_bundestag_scraper.py \
        --xml_dir data/raw/bundestag/pp19/ \
        --output_dir data/processed/human/
"""

import re
import json
import hashlib
import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

# ── Config ────────────────────────────────────────────────────────────────────

MIN_SENTENCE_LEN  = 60     # characters — filters short fragments
MAX_SENTENCE_LEN  = 600    # tighter upper bound — avoids name list run-ons
MIN_SPEECH_LEN    = 300    # minimum characters for a speech block
MIN_ALPHA_RATIO   = 0.60   # at least 60% alphabetic characters
MIN_WORD_COUNT    = 8      # minimum words per sentence

# ── Noise line patterns ───────────────────────────────────────────────────────

NOISE_PATTERNS = [
    r'^\s*\d+\s*$',                           # standalone page numbers
    r'Deutscher Bundestag.*Sitzung.*Berlin',   # session headers
    r'^\s*\(A\)\s*\(C\)\s*$',                # column markers
    r'^\s*\(B\)\s*\(D\)\s*$',
    r'^\s*\.\s+\.\s+\.',                      # dot leaders from TOC
    r'Beginn:\s+\d+',                         # session start time
    r'Ende:\s+\d+',                           # session end time
    r'Stenografischer Bericht',
    r'^\s*Redetext\b',
    r'^\s*Inhalt:\s*$',
    r'I\s+n\s+h\s+a\s+l\s+t',               # spaced-out TOC heading
    r'Tagesordnungspunkt\s+\d+',
    r'^\s*Anlage\s+\d+\s*$',
    r'Drucksache\s+\d+',
    r'Wahlausweis',
    r'Stimmkart',
    r'Namensaufruf',
    r'Feststellung\s+der\s+Beschlussfähigkeit',
    r'Wahl\s+des\s+Präsidenten\s+verbunden',
    r'Wahlkabine',
    r'Ausgabetisch',
    r'Wahlgang',
    r'Eidesleistung',
    r'Ausschuss\s+für',
    r'^\s*ZP\s+\d+',
    r'Nächste Sitzung',
    r'Liste der entschuldigten',
    r'Namensverzeichnis der Mitglieder',
    r'Amtliche Mitteilungen',
    r'^Das Wort hat\b',
    r'^Das Wort erteile ich\b',
    r'^\s*[A-ZÄÖÜ][a-zA-ZäöüÄÖÜß]{2,}\s+[A-ZÄÖÜ][a-zA-ZäöüÄÖÜß]{2,}\s*:\s',
]

NOISE_RE = [re.compile(p, re.IGNORECASE) for p in NOISE_PATTERNS]

# ── Ceremonial / procedural sentence patterns ─────────────────────────────────
# These pass length filters but carry no political discourse value

CEREMONIAL_PATTERNS = [
    r'^Ich begrüße\b',
    r'^Wir freuen uns,\s+Herr\b',
    r'^Herzliche\s+Glückwünsche',
    r'^Ich\s+gratuliere\b',
    r'^Ich\s+darf\s+.{0,40}\s+bitten.*Platz',
    r'^Ich\s+rufe\s+.{0,40}\s+auf\s*[.:]',
    r'^Die\s+Sitzung\s+ist\s+(eröffnet|geschlossen|unterbrochen)',
    r'^Ich\s+eröffne\s+die\s+(Sitzung|Wahl|Aussprache)',
    r'^Ich\s+unterbreche\s+die\s+Sitzung',
    r'^Ich\s+schließe\s+die\s+(Sitzung|Aussprache)',
    r'^Die\s+Wahl\s+findet',
    r'^Gewählt\s+ist,\s+wer',
    r'^Bitte\s+kontrollieren\s+Sie',
    r'^Ich\s+bitte\s+die\s+Schriftführer',
    r'^Ich\s+bitte\s+Sie,\s+(sich|von|Platz|den\s+Namen)',
    r'^Haben\s+alle\s+Schriftführer',
    r'^Ich\s+eröffne\s+die\s+Wahl',
    r'zum\s+\d+\.\s+Geburtstag\s+gratulier',
    r'^Damit\s+ist\s+(der\s+Namensaufruf|die\s+Wahl)',
]

CEREMONIAL_RE = [re.compile(p, re.IGNORECASE) for p in CEREMONIAL_PATTERNS]

# ── Speaker detection ─────────────────────────────────────────────────────────

NON_SPEAKER_WORDS = {
    'inhalt', 'tagesordnung', 'redetext', 'stenografischer',
    'tagesordnungspunkt', 'anlage', 'drucksache', 'nächste',
}

NAME_TOKEN_RE = re.compile(r'[A-ZÄÖÜ][a-zäöüß]{2,}')

SPEAKER_RE = re.compile(
    r'^([A-ZÄÖÜ][a-zA-ZäöüÄÖÜß\s\.\-,\(\)/]+?):\s*$'
)

# ── Abbreviation protection ───────────────────────────────────────────────────

ABBREVS = [
    'Dr', 'Prof', 'Nr', 'Abs', 'Abb', 'Vgl', 'vgl',
    'Parl', 'Mrd', 'Mio', 'bzw', 'ca', 'ggf', 'Art', 'usw', 'etc',
]
ABBREV_RE = re.compile(r'\b(' + '|'.join(re.escape(a) for a in ABBREVS) + r')\.')

# ── Page header patterns ──────────────────────────────────────────────────────

PAGE_HEADER_RE = re.compile(
    r'^(?:Alterspräsident(?:in|en)?|Vizepräsident(?:in|en)?'
    r'|Bundesminister(?:in|s|n)?)'
    r'(?:\s+Dr\.)?(?:\s+[A-ZÄÖÜ][a-zäöüß]{3,})*\s*$'
)

PAGE_HEADER_PREFIX_RE = re.compile(
    r'^(?:Präsident(?:in)?|Alterspräsident(?:in|en)?|Vizepräsident(?:in|en)?'
    r'|Bundesminister(?:in|s|n)?)'
    r'(?:\s+Dr\.)?(?:\s+[A-ZÄÖÜ][a-zäöüß]{3,}){1,3}\s+'
)

# ── Quality filters ───────────────────────────────────────────────────────────

def is_noise(line: str) -> bool:
    """Return True if the line is structural noise."""
    for pattern in NOISE_RE:
        if pattern.search(line):
            return True
    return False


def is_speaker_line(line: str) -> bool:
    """Return True if the line introduces a new speaker."""
    line = line.strip()
    if not line.endswith(':'):
        return False
    if len(line) > 120:
        return False
    candidate = line.rstrip(':').strip()
    if not NAME_TOKEN_RE.search(candidate):
        return False
    if any(w in candidate.lower() for w in NON_SPEAKER_WORDS):
        return False
    return bool(SPEAKER_RE.match(line))


def is_name_list(text: str) -> bool:
    """
    Detect sentences that are predominantly proper name lists.
    German capitalises all nouns, so we check for sentences with
    many comma-separated segments that start with uppercase AND
    very few lowercase function words.
    """
    segments = [s.strip() for s in text.split(',')]
    if len(segments) < 5:
        return False
    uppercase_segments = sum(
        1 for s in segments
        if s and s[0].isupper()
    )
    # If more than 70% of comma segments start uppercase — name list
    if uppercase_segments / len(segments) > 0.70:
        return True
    # Secondary check: very few lowercase words in a long sentence
    words = text.split()
    if len(words) > 10:
        lowercase_words = sum(1 for w in words if w and w[0].islower())
        if lowercase_words < 3:
            return True
    return False


def is_ceremonial(text: str) -> bool:
    """Return True if the sentence is ceremonial or procedural."""
    for pattern in CEREMONIAL_RE:
        if pattern.search(text):
            return True
    return False


def passes_quality_filter(text: str) -> bool:
    """Full quality gate combining all checks."""
    # Length
    if len(text) < MIN_SENTENCE_LEN or len(text) > MAX_SENTENCE_LEN:
        return False
    # Alpha ratio
    alpha_ratio = sum(c.isalpha() for c in text) / len(text)
    if alpha_ratio < MIN_ALPHA_RATIO:
        return False
    # Word count
    words = text.split()
    if len(words) < MIN_WORD_COUNT:
        return False
    # Name list
    if is_name_list(text):
        return False
    # Ceremonial / procedural
    if is_ceremonial(text):
        return False
    # Mid-sentence speaker label: "Firstname Lastname : text"
    if re.search(r'[A-ZÄÖÜ][a-zA-ZäöüÄÖÜß]{2,} [A-ZÄÖÜ][a-zA-ZäöüÄÖÜß]{2,}\s*:\s', text):
        return False
    # No URLs
    if re.search(r'https?://', text):
        return False
    # No email addresses
    if re.search(r'\S+@\S+\.\S+', text):
        return False
    # Ends with colon — likely a header fragment
    if text.rstrip().endswith(':'):
        return False
    # Triple dashes — formatting artifact
    if re.search(r'–\s*–\s*–', text):
        return False
    return True


# ── Text cleaning ─────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Clean extracted speech text."""
    # Join hyphenated line breaks: "Fra- gestunde" → "Fragestunde"
    text = re.sub(r'(\w)-\s+(\w)', r'\1\2', text)
    # Strip parenthetical interjections: (Heiterkeit), (Beifall bei ...), etc.
    text = re.sub(r'\([^)]{1,500}\)', '', text)
    # Strip bracket interjections: [Unruhe], [Zwischenruf]
    text = re.sub(r'\[[^\]]{1,80}\]', '', text)
    # Strip inline Redetext page-header labels
    text = re.sub(r'Redetext\s+', '', text)
    # Remove page references like "22446 D"
    text = re.sub(r'\b\d{5}\s*[A-D]\b', '', text)
    # Remove dot leaders
    text = re.sub(r'(\s*\.\s*){3,}', ' ', text)
    # Remove orphaned dashes at sentence boundaries
    text = re.sub(r'\s+–\s+$', '', text)
    text = re.sub(r'^\s*–\s+', '', text)
    # Collapse whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ── Sentence splitting ────────────────────────────────────────────────────────

def split_sentences(text: str) -> list[str]:
    """Split speech text into individual sentences."""
    # Protect abbreviations and ordinal numbers
    protected = ABBREV_RE.sub(r'\1◦', text)
    protected = re.sub(r'(\d+)\.', r'\1◦', protected)

    raw = re.split(r'(?<=[.!?])\s+(?=[A-ZÄÖÜ])', protected)
    sentences = []
    for s in raw:
        s = s.replace('◦', '.').strip()
        if passes_quality_filter(s):
            sentences.append(s)
    return sentences


# ── Hashing ───────────────────────────────────────────────────────────────────

def sha256_hash(text: str) -> str:
    """SHA-256 hash for deduplication — replaces MD5."""
    return hashlib.sha256(text.strip().lower().encode()).hexdigest()


# ── XML parser ────────────────────────────────────────────────────────────────

def parse_protocol_xml(xml_path: Path) -> dict:
    """Parse a Bundestag protocol XML file and extract speech blocks."""
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except ET.ParseError as e:
        print(f"\n  [!] XML parse error in {xml_path.name}: {e}")
        return {}

    period   = root.findtext('WAHLPERIODE', '').strip()
    doc_nr   = root.findtext('NR', '').strip()
    date     = root.findtext('DATUM', '').strip()
    raw_text = root.findtext('TEXT', '')

    if not raw_text:
        return {}

    lines            = raw_text.splitlines()
    speeches         = []
    current_speaker  = None
    current_lines    = []

    for line in lines:
        line_stripped = line.strip()

        if not line_stripped:
            continue
        if is_noise(line_stripped):
            continue

        if is_speaker_line(line_stripped):
            # Flush previous speaker
            if current_speaker and current_lines:
                speech_text = clean_text(' '.join(current_lines))
                if len(speech_text) >= MIN_SPEECH_LEN:
                    speeches.append(speech_text)
            current_speaker = line_stripped.rstrip(':').strip()
            current_lines   = []
        else:
            if current_speaker:
                if not PAGE_HEADER_RE.match(line_stripped):
                    line_stripped = PAGE_HEADER_PREFIX_RE.sub('', line_stripped)
                    if line_stripped:
                        current_lines.append(line_stripped)

    # Flush final speaker
    if current_speaker and current_lines:
        speech_text = clean_text(' '.join(current_lines))
        if len(speech_text) >= MIN_SPEECH_LEN:
            speeches.append(speech_text)

    return {
        'period':   period,
        'date':     date,
        'speeches': speeches
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Bundestag speech sentence extractor"
    )
    parser.add_argument(
        '--xml_dir', type=str, default='data/raw/bundestag',
        help='Directory containing XML files (searched recursively)'
    )
    parser.add_argument(
        '--output_dir', type=str, default='data/processed/human',
        help='Output directory for JSONL file'
    )
    args = parser.parse_args()

    xml_dir     = Path(args.xml_dir)
    output_dir  = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / 'bundestag_sentences.jsonl'

    # Search recursively so subfolders per period work automatically
    xml_files = sorted(xml_dir.glob('**/*.xml'))
    if not xml_files:
        print(f"[!] No XML files found in {xml_dir}")
        return

    print(f"[→] Processing {len(xml_files):,} XML files from {xml_dir}")
    print(f"[→] Output: {output_path}")
    print()

    total_sentences = 0
    total_speeches  = 0
    total_protocols = 0
    seen_hashes     = set()
    duplicates      = 0

    with open(output_path, 'w', encoding='utf-8') as out_f:

        for i, xml_path in enumerate(xml_files):
            print(
                f"\r  [{i+1:4d}/{len(xml_files):4d}] {xml_path.name:<35}"
                f"sentences: {total_sentences:>8,}",
                end='', flush=True
            )

            result = parse_protocol_xml(xml_path)
            if not result or not result.get('speeches'):
                continue

            total_protocols += 1

            for speech_text in result['speeches']:
                sentences = split_sentences(speech_text)

                for sentence in sentences:
                    h = sha256_hash(sentence)
                    if h in seen_hashes:
                        duplicates += 1
                        continue
                    seen_hashes.add(h)

                    record = {
                        'text':   sentence,
                        'label':  0,
                        'source': f'bundestag_p{result["period"]}',
                        'split':  ''
                    }
                    out_f.write(json.dumps(record, ensure_ascii=False) + '\n')
                    total_sentences += 1

                total_speeches += 1

    print(f"\n\n{'='*55}")
    print(f"  Bundestag extraction complete")
    print(f"  Protocols processed : {total_protocols:,}")
    print(f"  Speeches extracted  : {total_speeches:,}")
    print(f"  Sentences extracted : {total_sentences:,}")
    print(f"  Duplicates removed  : {duplicates:,}")
    print(f"  Output              : {output_path}")
    print(f"{'='*55}")


if __name__ == '__main__':
    main()