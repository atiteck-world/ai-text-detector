"""
This scriptextract speeches from Bundestag plenary protocol XML files
and extracts clean German political sentences.
============================================================

Input:  XML files from:
        https://www.bundestag.de/services/opendata/plenarprotokolle 
        downloaded separately with a different script automatically
Output: data/processed/human/bundestag_sentences.jsonl

Each line:
  {"text": "...", "label": 0, "source": "bundestag_p19", "split": ""}

Usage:
    python scripts/data_sourcing/bundestag_scraper.py \
        --xml_dir data/raw/bundestag

        OR

        python scripts/data_sourcing/bundestag_scraper.py \
            --periods 15 16 17 18 19

"""

import re
import json
import hashlib
import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

# ── Config ────────────────────────────────────────────────────────────────────

MIN_SENTENCE_LEN  = 60     # characters
MAX_SENTENCE_LEN  = 600    # characters
MIN_SPEECH_LEN    = 300    # minimum characters for a speech block
MIN_ALPHA_RATIO   = 0.60   # at least 60% alphabetic characters
MIN_WORD_COUNT    = 8      # minimum words per sentence

# ── German function words — used in truncation detection ──────────────────────

GERMAN_FUNCTION_WORDS = {
    'zu', 'in', 'an', 'auf', 'im', 'am', 'um', 'ob', 'da', 'so',
    'es', 'er', 'sie', 'wir', 'ihr', 'du', 'ich', 'mir', 'uns',
    'den', 'dem', 'der', 'die', 'das', 'ein', 'und', 'von', 'ist',
    'hat', 'war', 'für', 'als', 'mit', 'bei', 'bis', 'or', 'not',
    'nur', 'auch', 'noch', 'aber', 'oder', 'wenn', 'wie', 'was',
    'wer', 'wo', 'nun', 'ja', 'dr.', 'nr.', 'bzw', 'etc', 'ggf',
}

# ── Noise line patterns ───────────────────────────────────────────────────────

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
    r'Nächste\s+Sitzung',
    r'Liste\s+der\s+entschuldigten',
    r'Namensverzeichnis\s+der\s+Mitglieder',
    r'Amtliche\s+Mitteilungen',
    r'^\s*\(Unterbrechung',
    r'Unterbrechung\s+von\s+\d+',
    r'^Das Wort hat\b',
    r'^Das Wort erteile ich\b',
    r'^\s*[A-ZÄÖÜ][a-zA-ZäöüÄÖÜß]{2,}\s+[A-ZÄÖÜ][a-zA-ZäöüÄÖÜß]{2,}\s*:\s',
]

NOISE_RE = [re.compile(p, re.IGNORECASE) for p in NOISE_PATTERNS]

# ── Ceremonial / procedural sentence patterns ─────────────────────────────────

CEREMONIAL_PATTERNS = [
    # Greetings and welcomes
    r'^Ich\s+begrüße\b',
    r'\bbegrüße\s+ich\b',                          # "... begrüße ich ..." (verb-subject)
    r'^Ich\s+freue\s+mich.*begrüß',                # "Ich freue mich, ... begrüßen zu dürfen"
    r'\bherzlich\s+willkommen\b',                   # "herzlich willkommen"
    r'^Im\s+Namen\s+des\s+Hauses\b',               # institutional greeting opener
    r'^Mein\s+herzlicher?\s+Gruß\b',               # "Mein herzlicher Gruß gilt"
    r'^Wir\s+freuen\s+uns\b',                      # "Wir freuen uns (sehr|,)"
    r'^Herzliche\s+Glückwünsche',
    r'^Ich\s+gratuliere\b',
    r'zum\s+\d+\.\s+Geburtstag\s+gratulier',
    r'^Ich\s+darf\s+.{0,40}\s+bitten.*Platz',
    r'^Ich\s+bitte\s+die\s+Abgeordneten\b',        # seating instruction
    r'\bbitte\s+ich\s+Sie,\s+sich\b',              # "bitte ich Sie, sich zu erheben"
    r'^Ich\s+möchte.*bitten.*Platz\s+zu\s+nehmen',
    # Session management
    r'^Die\s+Sitzung\s+ist\s+(eröffnet|geschlossen|unterbrochen)',
    r'\bunterbrochene\s+Sitzung\s+ist\s+wieder',   # "die unterbrochene Sitzung ist wieder"
    r'^Ich\s+eröffne\s+die\s+(Sitzung|Wahl|Aussprache)',
    r'^Ich\s+unterbreche\s+die\s+Sitzung',
    r'\bunterbreche\s+ich\s+die\s+Sitzung\b',      # verb-subject order
    r'^Ich\s+schließe\s+die',                       # close any procedural item
    r'^Ich\s+rufe\s+.{0,40}\s+auf\s*[.:]',
    r'^Ich\s+bitte\s+jetzt\b',                     # "Ich bitte jetzt um/die..."
    # Voting procedures
    r'^Die\s+Wahl\s+findet',
    r'^Gewählt\s+ist,\s+wer',
    r'Stimmt\s+jemand\s+dagegen',
    r'Enthält\s+sich\s+jemand',
    r'mit\s+Ja,\s+Nein\s+oder\s+Enthaltung',
    r'Darf\s+ich\s+Ihr\s+Einverständnis',
    r'Darf\s+ich\s+fragen,\s+ob.*Vorschläge',
    r'Darf\s+ich\s+Sie\s+fragen.*Wahl\s+annehmen',
    r'^Bitte\s+kontrollieren\s+Sie',
    r'^Ich\s+bitte\s+die\s+Schriftführer',
    r'^Haben\s+alle\s+Schriftführer',
    r'^Ich\s+eröffne\s+die\s+Wahl',
    r'^Damit\s+ist\s+(der\s+Namensaufruf|die\s+Wahl)',
    # Vote results
    r'Jastimmen.*Neinstimmen.*Enthaltungen',
    r'Mit\s+Ja\s+haben\s+gestimmt',
    r'\bMit\s+Ja\s+haben\s+\d+',                  # "Mit Ja haben 357 Abgeordnete"
    r'Es\s+wurden\s+\d+\s+Stimmen\s+abgegeben',
    r'\d+\s+Jastimmen\s+bei\s+\d+\s+Neinstimmen',
    r'ungültige\s+Stimmen',
    r'Beschlussfähigkeit.*festgestellt',
    r'Stimmen\s+der\s+Mehrheit\s+der\s+Mitglieder', # election result declaration
    r'Werden\s+weitere\s+Vorschläge\s+gemacht',
    r'Nehmen\s+Sie\s+die\s+Wahl\s+an',
    r'^Ich\s+stelle\s+fest.*Stimmen\s+der',
    # Heckling fragments
    r'^Na\s+ja\b',
    r'^Jawohl\b',
    r'^Sehr\s+richtig\b',
    r'^Ach\s+so\b',
    r'^\s*–\s+[A-Z][a-z]+\s+[A-Z][a-z]+\s*:',
    # Procedural instructions
    r'^Ich\s+bitte\s+Sie,\s+(sich|von|Platz|den\s+Namen)',
    r'^Ich\s+bitte\s+jetzt\s+die',
    r'^Ich\s+darf\s+jetzt\s+die\s+Schriftführer',
    # Speaker grants and nominations
    r'^Ich\s+erteile\s+das\s+Wort\b',
    r'\bschlägt\s+(die\s+Abgeordnete|den\s+Abgeordneten)\b',
    # Vote and session administration
    r'^Ich\s+gebe\s+das\s+Ergebnis\s+der\s+Wahl\b',
    r'^Interfraktionell\s+ist\s+vereinbart\b',
    r'Schriftführerinnen\s+und\s+Schriftführer',
    r'Klingel(?:zeichen|signal)',
    r'\bnehme\s+die\s+Wahl\s+an\b',
    r'^Ich\s+übermittle\b',
    r'mit\s+diesem\s+Verfahren\s+einverstanden',
    r'^Wer\s+stimmt\s+für\b',
    r'^Wie\s+wir\s+soeben\s+beschlossen\s+haben\b',
    r'Zahl\s+der\s+Stellvertreter\s+des\s+Präsidenten',
    r'^Die\s+Wahlen\s+sollen\s+entsprechend\b',
    r'\bbitten.*sich\s+von\s+Ihren\s+Plätzen\s+zu\s+erheben\b',
    # Congratulations (various phrasings)
    r'\bgratuliere\b',
    r'\bGlückwünsche\s+zu\s+(Ihrer|Ihrem|seiner|seiner)\b',
    r'\bGlückwünsche\s+zu\s+Ihrer\b',
    # Oath ceremony
    r'\bEid\s+(vorsprechen|leisten|zu\s+leisten)\b',
    r'\bEid\s+geleistet\s+hat\b',
    r'überreiche\s+Ihnen\s+das\s+Grundgesetz\b',
    # Vote count results
    r'Abgegebene\s+Stimmen',
    r'gültige\s+Stimmen',
    r'\d+\s+Abgeordnete\s+(haben|stimmten)\b',
    r'mit\s+Nein\s+(gestimmt|haben)\b',
    r'Enthaltungen\s+\d+',
]

CEREMONIAL_RE = [re.compile(p, re.IGNORECASE) for p in CEREMONIAL_PATTERNS]

# ── Speaker detection ─────────────────────────────────────────────────────────

NON_SPEAKER_WORDS = {
    'inhalt', 'tagesordnung', 'redetext', 'stenografischer',
    'tagesordnungspunkt', 'anlage', 'drucksache', 'nächste',
    'festlegung', 'amtsübernahme', 'wahl', 'beschlussfassung',
}

NAME_TOKEN_RE  = re.compile(r'[A-ZÄÖÜ][a-zäöüß]{2,}')
SPEAKER_RE     = re.compile(r'^([A-ZÄÖÜ][a-zA-ZäöüÄÖÜß\s\.\-,\(\)/]+?):\s*$')

# ── Abbreviation protection ───────────────────────────────────────────────────

ABBREVS = [
    'Dr', 'Prof', 'Nr', 'Abs', 'Abb', 'Vgl', 'vgl', 'Parl',
    'Mrd', 'Mio', 'bzw', 'ca', 'ggf', 'Art', 'usw', 'etc',
    'h.c', 'h. c',
]
ABBREV_RE = re.compile(r'\b(' + '|'.join(re.escape(a) for a in ABBREVS) + r')\.')

# ── Page header patterns ──────────────────────────────────────────────────────

PAGE_HEADER_RE = re.compile(
    r'^(?:Alterspräsident(?:in|en)?|Vizepräsident(?:in|en)?'
    r'|Bundesminister(?:in|s|n)?)'
    r'(?:\s+Dr\.)?(?:\s+[A-ZÄÖÜ][a-zäöüß]{3,})*\s*$'
)

PAGE_HEADER_PREFIX_RE = re.compile(
    r'^(?:Präsident(?:in)?|Alterspräsident(?:in|en)?'
    r'|Vizepräsident(?:in|en)?|Bundesminister(?:in|s|n)?)'
    r'(?:\s+Dr\.)?(?:\s+[A-ZÄÖÜ][a-zäöüß]{3,}){1,3}\s+'
)

# Speaker name bleed at start of accumulated line
SPEAKER_BLEED_RE = re.compile(
    r'^[A-ZÄÖÜ][a-zA-ZäöüÄÖÜß\s\.\-]+?'
    r'(?:\s*\([^)]+\))?'
    r'(?:\s*,\s*[A-ZÄÖÜ][a-zA-ZäöüÄÖÜß\s\.]+)?'
    r':\s+'
)

# ── Quality filters ───────────────────────────────────────────────────────────

def is_noise(line: str) -> bool:
    for pattern in NOISE_RE:
        if pattern.search(line):
            return True
    return False


def is_speaker_line(line: str) -> bool:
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
    """Detect sentences that are predominantly proper name lists."""
    # Comma-separated lists: >70 % of segments start with uppercase
    segments = [s.strip() for s in text.split(',')]
    if len(segments) >= 5:
        uppercase_segments = sum(1 for s in segments if s and s[0].isupper())
        if uppercase_segments / len(segments) > 0.70:
            return True
    # Space-separated lists (no commas): very few lowercase function words
    words = text.split()
    if len(words) > 10:
        lowercase_words = sum(1 for w in words if w and w[0].islower())
        if lowercase_words < 3:
            return True
    return False


def is_ceremonial(text: str) -> bool:
    for pattern in CEREMONIAL_RE:
        if pattern.search(text):
            return True
    return False


def has_truncation(text: str) -> bool:
    """
    Detect sentences truncated by PDF two-column layout errors.
    These contain short non-function word fragments that indicate
    mid-word line breaks from column merging.
    """
    words = text.split()
    # Short word fragments that are not German function words
    suspicious = [
        w for w in words
        if len(w) <= 3
        and w.lower().rstrip('.,;:') not in GERMAN_FUNCTION_WORDS
        and not w[0].isupper()          # not a proper noun
        and not w.isdigit()             # not a number
        and not re.match(r'^\d', w)     # not starting with digit
    ]
    return len(suspicious) >= 2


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
    # Truncated PDF column artifact
    if has_truncation(text):
        return False
    # No URLs or emails
    if re.search(r'https?://', text):
        return False
    if re.search(r'\S+@\S+\.\S+', text):
        return False
    # Ends with colon — header fragment
    if text.rstrip().endswith(':'):
        return False
    # Triple dashes — formatting artifact
    if re.search(r'–\s*–\s*–', text):
        return False
    # Isolated dash interjection remnant
    if re.match(r'^\s*–\s+[A-Z]', text) and len(words) < 12:
        return False
    # Period/question/exclamation followed by lowercase or German open-quote continuation
    # indicates a merged PDF column fragment or appended option fragment
    # (real German sentences always resume with uppercase after sentence stops)
    if re.search(r'[.!?]\s+(?:[a-zäöüß][a-zäöüß]{2,}|[„"«»])', text):
        return False
    # Speaker name injected mid-sentence with colon: "...Schmidt Beck : ..."
    if re.search(r'[A-ZÄÖÜ][a-zA-ZäöüÄÖÜß]{2,} [A-ZÄÖÜ][a-zA-ZäöüÄÖÜß]{2,}\s*:\s', text):
        return False
    # Duplicate speaker name without colon: "Thierse Thierse"
    if re.search(r'\b([A-ZÄÖÜ][a-zäöüß]{3,})\s+\1\b', text):
        return False
    # PDF column-merge word join: lowercase letters immediately followed by uppercase
    # inside a single token (e.g. "SchriftfühNamen", "BündnisWeitergeltung")
    if re.search(r'[a-zäöüß]{3}[A-ZÄÖÜ][a-zäöüß]', text):
        return False
    return True


# ── Text cleaning ─────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Clean extracted speech text."""
    # Normalize soft hyphens (U+00AD) to regular hyphens before joining
    text = text.replace('­', '-')
    # Fix hyphenated line breaks — but not compound words with "und"
    # "Fra- gestunde" → "Fragestunde" but "Luft- und Raumfahrt" stays
    text = re.sub(r'(\w)-\s+(?!und\b)(\w)', r'\1\2', text)
    # Strip parenthetical interjections (up to 400 chars to catch long Beifall blocks)
    text = re.sub(r'\([^)]{1,400}\)', '', text)
    # Strip bracket interjections
    text = re.sub(r'\[[^\]]{1,80}\]', '', text)
    # Strip dash-separated audience reactions after sentence-ending punctuation:
    # "...übertrifft? – Das ist offenbar nicht der Fall."
    # Limit raised to 150 to catch longer reactions like vote-result announcements.
    text = re.sub(r'(?<=[.!?])\s*–\s+[A-ZÄÖÜ][^.!?]{0,150}[.!?]', '', text)
    # Strip speaker bleed at start of accumulated content
    text = SPEAKER_BLEED_RE.sub('', text)
    # Strip inline Redetext page-header labels
    text = re.sub(r'Redetext\s+', '', text)
    # Remove page references like "22446 D"
    text = re.sub(r'\b\d{5}\s*[A-D]\b', '', text)
    # Remove dot leaders
    text = re.sub(r'(\s*\.\s*){3,}', ' ', text)
    # Remove orphaned dashes at boundaries
    text = re.sub(r'\s+–\s*$', '', text)
    text = re.sub(r'^\s*–\s+', '', text)
    # Collapse whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ── Sentence splitting ────────────────────────────────────────────────────────

def split_sentences(text: str) -> list[str]:
    """Split speech text into individual sentences."""
    # Protect abbreviations and ordinal numbers from triggering splits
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
    """SHA-256 hash for deduplication."""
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
    date     = root.findtext('DATUM', '').strip()
    raw_text = root.findtext('TEXT', '')

    if not raw_text:
        return {}

    lines           = raw_text.splitlines()
    speeches        = []
    current_speaker = None
    current_lines   = []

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
        'speeches': speeches,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Bundestag speech sentence extractor"
    )
    parser.add_argument(
        '--xml_dir', type=str, default='data/raw/bundestag',
        help='Base directory containing ppXX/ folders (searched recursively if --periods not set)'
    )
    parser.add_argument(
        '--periods', type=int, nargs='+', default=None,
        help='Wahlperioden to process (e.g. 15 16 17 18 19). Default: all XML files found recursively.'
    )
    parser.add_argument(
        '--output_dir', type=str, default='data/processed/human',
        help='Output directory for JSONL file'
    )
    parser.add_argument(
        '--fresh', action='store_true',
        help='Overwrite existing output file instead of appending (default: append + skip duplicates)'
    )
    args = parser.parse_args()

    xml_dir     = Path(args.xml_dir)
    output_dir  = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / 'bundestag_sentences.jsonl'

    if args.periods:
        xml_files = []
        for p in sorted(args.periods):
            period_dir = xml_dir / f'pp{p:02d}'
            if not period_dir.exists():
                print(f"[!] {period_dir} not found — skipping")
                continue
            xml_files.extend(sorted(period_dir.glob('*.xml')))
        print(f"[→] Periods {args.periods}: {len(xml_files):,} XML files")
    else:
        xml_files = sorted(xml_dir.glob('**/*.xml'))

    if not xml_files:
        print(f"[!] No XML files found in {xml_dir}")
        return

    append_mode = not args.fresh
    print(f"[→] Processing {len(xml_files):,} XML files")
    print(f"[→] Output: {output_path}  ({'append' if append_mode else 'overwrite'})")
    print()

    seen_hashes: set[str] = set()
    if append_mode and output_path.exists():
        print("[→] Pre-loading existing hashes …")
        with open(output_path, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    seen_hashes.add(sha256_hash(json.loads(line)['text']))
        print(f"    {len(seen_hashes):,} existing sentences loaded\n")

    total_sentences = 0
    total_speeches  = 0
    total_protocols = 0
    duplicates      = 0

    write_mode = 'a' if append_mode else 'w'
    with open(output_path, write_mode, encoding='utf-8') as out_f:

        for i, xml_path in enumerate(xml_files):
            print(
                f"\r  [{i+1:4d}/{len(xml_files):4d}] "
                f"{xml_path.name:<35} "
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
                        'split':  '',
                    }
                    out_f.write(json.dumps(record, ensure_ascii=False) + '\n')
                    total_sentences += 1

                total_speeches += 1

    total_in_file = len(seen_hashes)
    print(f"\n\n{'='*55}")
    print(f"  Bundestag extraction complete")
    print(f"  Protocols processed : {total_protocols:,}")
    print(f"  Speeches extracted  : {total_speeches:,}")
    print(f"  New sentences added : {total_sentences:,}")
    print(f"  Duplicates skipped  : {duplicates:,}")
    print(f"  Total in file       : {total_in_file:,}")
    print(f"  Output              : {output_path}")
    print(f"{'='*55}")


if __name__ == '__main__':
    main()