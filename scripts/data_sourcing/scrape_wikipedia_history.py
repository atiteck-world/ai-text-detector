"""
Scrape German Wikipedia articles on German history topics and extract sentences.

Strategy:
  1. Start from seed categories covering German history on de.wikipedia.org
  2. Crawl subcategories breadth-first (configurable max depth)
  3. For each article, fetch plain text via the Wikipedia extracts API
  4. Split into sentences, apply the same quality filters as the Bundestag scraper
  5. Skip articles whose topic is clearly post-2021 (year >= 2022 in title)

Output format matches bundestag_sentences.jsonl:
  {"text": "...", "label": 0, "source": "wikipedia_de_history", "split": ""}

Resume-safe: already-processed article IDs are tracked in a sidecar file
(.processed_ids) so interrupted runs continue from where they stopped.

Usage:
    python scripts/data_sourcing/scrape_wikipedia_history.py
    python scripts/data_sourcing/scrape_wikipedia_history.py --target 200000
    python scripts/data_sourcing/scrape_wikipedia_history.py --target 200000 --depth 4
"""

import argparse
import hashlib
import json
import re
import time
from collections import deque
from pathlib import Path

import mwparserfromhell
import requests
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT     = Path(__file__).resolve().parents[2]
OUT_DIR  = ROOT / 'data/processed/human'
OUT_FILE = OUT_DIR / 'wikipedia_history_sentences.jsonl'
IDS_FILE = OUT_DIR / '.wikipedia_processed_ids'

# ── Wikipedia API ─────────────────────────────────────────────────────────────

API_URL   = 'https://de.wikipedia.org/w/api.php'
USER_AGENT = 'ai-text-detector-research/1.0 (academic; contact: research@example.com)'
DELAY_S   = 1.5   # seconds between API calls — polite rate limit

# ── Seed categories (German history, breadth-first traversal) ─────────────────
# Each is a German Wikipedia category covering a distinct period or aspect
# of German history. Subcategories are discovered automatically.

SEED_CATEGORIES = [
    # ── German history by period ─────────────────────────────────────────────
    'Geschichte (Deutschland)',
    'Geschichte der Bundesrepublik Deutschland',
    'Deutsche Demokratische Republik',
    'Weimarer Republik',
    'Deutsches Kaiserreich',
    'Bismarckzeit',
    'Preußen',
    'Heiliges Römisches Reich',
    'Frühe Neuzeit',
    'Mittelalter',
    'Völkerwanderung',
    'Antike (Deutschland)',
    # ── Key events and regimes ───────────────────────────────────────────────
    'Nationalsozialismus',
    'Zweiter Weltkrieg',
    'Erster Weltkrieg',
    'Dreißigjähriger Krieg',
    'Reformation',
    'Revolutionen von 1848',
    'Deutsche Teilung',
    'Wiedervereinigung Deutschlands',
    'Kalter Krieg',
    # ── Broader European history (context for German history) ─────────────────
    'Geschichte Europas',
    'Geschichte Österreichs',
    'Europäische Geschichte',
    'Napoleonische Kriege',
]

# ── Quality thresholds (mirrors bundestag_scraper.py) ─────────────────────────

MIN_LEN   = 60
MAX_LEN   = 600
MIN_ALPHA = 0.60
MIN_WORDS = 8

# ── Helpers ───────────────────────────────────────────────────────────────────

_ABBREV_RE = re.compile(
    r'\b(Dr|Prof|Nr|Abs|Mrd|Mio|bzw|ca|ggf|Art|usw|etc|d\.h|z\.B|u\.a'
    r'|Jh|Jhd|Jhr|Bd|ebd|vgl|hrsg|ders|dies|eig|evtl|ggf|inkl|inkl'
    r'|Jan|Feb|Mär|Apr|Jun|Jul|Aug|Sep|Okt|Nov|Dez'
    r'|Abb|Tab|Kap|Abs|Lit|Anm|S|S|Sp|f|ff|Hg|Hgg)\.',
    re.IGNORECASE
)
# Matches a year >= 2022 appearing as the sole/leading topic in a title
_POST_2021_RE = re.compile(r'^\d{4}$|^(20(2[2-9]|[3-9]\d))\b')


def split_sentences(text: str) -> list[str]:
    protected = _ABBREV_RE.sub(r'\1◦', text)
    protected = re.sub(r'(\d+)\.(\s)', r'\1◦\2', protected)
    parts = re.split(r'(?<=[.!?])\s+(?=[A-ZÄÖÜ„\"\'0-9])', protected)
    return [p.replace('◦', '.').strip() for p in parts if p.strip()]


def passes_quality(text: str) -> bool:
    if len(text) < MIN_LEN or len(text) > MAX_LEN:
        return False
    alpha = sum(c.isalpha() for c in text)
    if alpha / len(text) < MIN_ALPHA:
        return False
    if len(text.split()) < MIN_WORDS:
        return False
    # Reject list-style artifacts (lines starting with *)
    if re.match(r'^[*#]', text):
        return False
    # Reject lines that are mostly a URL or file reference
    if re.search(r'https?://|www\.|\.jpg|\.png|\.svg', text, re.IGNORECASE):
        return False
    # Reject CJK / Arabic / Cyrillic bleed
    if re.search(r'[一-鿿぀-ヿ؀-ۿЀ-ӿ]', text):
        return False
    # Reject mid-word slashes
    if re.search(r'\w/\w', text):
        return False
    # Reject bibliographic / citation lines that leaked through
    if re.search(r'\bISBN\b', text):
        return False
    if re.match(r'^In:\s', text):
        return False
    if re.match(r'^Siehe auch:', text):
        return False
    # Reject fragments ending with a colon (intro lines) or bare abbreviations
    if text.rstrip().endswith(':'):
        return False
    if re.search(r'\s[a-zäöüA-ZÄÖÜ]\.$', text):   # ends with single-letter abbrev like "z." or "W."
        return False
    if re.search(r'\b(Hrsg|Hg)\.', text):
        return False
    if re.search(r',\s+S\.\s+\d+', text):      # page number: "S. 364"
        return False
    if re.search(r'\.\s+Auflage', text):         # edition: "2. Auflage"
        return False
    if re.search(r'\b(Verlag|Vandenhoeck|Suhrkamp|Beck|Fischer|Rowohlt|Springer)\b', text):
        return False
    return True


def is_post_2021_title(title: str) -> bool:
    """Return True if the article title clearly refers to a post-2021 topic."""
    m = re.match(r'^(\d{4})', title)
    if m and int(m.group(1)) >= 2022:
        return True
    return False


def sha256(text: str) -> str:
    return hashlib.sha256(text.strip().lower().encode()).hexdigest()


def api_get(params: dict, session: requests.Session) -> dict:
    params.setdefault('format', 'json')
    params.setdefault('formatversion', '2')
    for attempt in range(8):
        try:
            r = session.get(API_URL, params=params, timeout=30)
            if r.status_code == 429:
                retry_after = int(r.headers.get('Retry-After', 2 ** attempt))
                print(f'\n  [!] Rate limited — waiting {retry_after}s…')
                time.sleep(retry_after)
                continue
            r.raise_for_status()
            return r.json()
        except requests.HTTPError as exc:
            wait = 2 ** attempt
            print(f'\n  [!] HTTP error ({exc}), retrying in {wait}s…')
            time.sleep(wait)
        except Exception as exc:
            wait = 2 ** attempt
            print(f'\n  [!] API error ({exc}), retrying in {wait}s…')
            time.sleep(wait)
    return {}


# ── Category traversal ────────────────────────────────────────────────────────

def get_subcategories(cat_name: str, session: requests.Session) -> list[str]:
    """Return list of subcategory names (without 'Kategorie:' prefix)."""
    subcats = []
    cont = {}
    while True:
        params = {
            'action': 'query',
            'list': 'categorymembers',
            'cmtitle': f'Kategorie:{cat_name}',
            'cmtype': 'subcat',
            'cmlimit': '500',
            **cont,
        }
        data = api_get(params, session)
        time.sleep(DELAY_S)
        for member in data.get('query', {}).get('categorymembers', []):
            title = member['title']
            # Strip 'Kategorie:' prefix
            subcats.append(title.replace('Kategorie:', '', 1))
        if 'continue' not in data:
            break
        cont = data['continue']
    return subcats


def get_article_ids(cat_name: str, session: requests.Session) -> list[int]:
    """Return list of article page IDs in a category."""
    ids = []
    cont = {}
    while True:
        params = {
            'action': 'query',
            'list': 'categorymembers',
            'cmtitle': f'Kategorie:{cat_name}',
            'cmtype': 'page',
            'cmlimit': '500',
            'cmprop': 'ids|title',
            **cont,
        }
        data = api_get(params, session)
        time.sleep(DELAY_S)
        for member in data.get('query', {}).get('categorymembers', []):
            if not is_post_2021_title(member['title']):
                ids.append(member['pageid'])
        if 'continue' not in data:
            break
        cont = data['continue']
    return ids


def fetch_article_texts(page_ids: list[int], session: requests.Session) -> list[tuple[int, str, str]]:
    """Fetch wikitext for a batch of page IDs. Returns list of (page_id, title, wikitext)."""
    results = []
    params = {
        'action': 'query',
        'pageids': '|'.join(str(i) for i in page_ids),
        'prop': 'revisions',
        'rvprop': 'content',
        'rvslots': 'main',
    }
    data = api_get(params, session)
    time.sleep(DELAY_S)
    pages_raw = data.get('query', {}).get('pages', [])
    pages_iter = pages_raw.values() if isinstance(pages_raw, dict) else pages_raw
    for page in pages_iter:
        if 'revisions' not in page:
            continue
        wikitext = page['revisions'][0].get('slots', {}).get('main', {}).get('content', '')
        if wikitext:
            results.append((page['pageid'], page.get('title', ''), wikitext))
    return results


def wikitext_to_sentences(wikitext: str) -> list[str]:
    """Parse wikitext, strip markup, return quality-filtered sentences."""
    # Strip <ref>…</ref> footnote content BEFORE parsing — mwparserfromhell
    # collapses ref content inline, causing citation text to bleed into sentences.
    wikitext = re.sub(r'<ref[^>]*>.*?</ref>', '', wikitext, flags=re.DOTALL)
    wikitext = re.sub(r'<ref[^>]*/>', '', wikitext)

    try:
        parsed = mwparserfromhell.parse(wikitext)
        text = parsed.strip_code(
            normalize=True,
            collapse=True,
            keep_template_params=False,
        )
    except Exception:
        return []

    # Remove lines that are section headers, table remnants, or file refs
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if re.match(r'^[=|!{}\[\]]', line):
            continue
        if re.match(r'^(Datei|File|Bild|Image|Kategorie|Category):', line, re.IGNORECASE):
            continue
        # Strip image thumbnail captions (mini|, mini|hochkant|, etc.)
        if re.match(r'^(mini|thumb|hochkant)\|', line, re.IGNORECASE):
            continue
        lines.append(line)

    sentences = []
    for line in lines:
        for sent in split_sentences(line):
            if passes_quality(sent):
                sentences.append(sent)
    return sentences


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--target', type=int, default=1_000_000,
                        help='Target number of sentences (default 1000000)')
    parser.add_argument('--depth',  type=int, default=4,
                        help='Max subcategory depth to traverse (default 4)')
    parser.add_argument('--batch',  type=int, default=10,
                        help='Articles per API request (default 10)')
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({'User-Agent': USER_AGENT})

    # ── Resume state ──────────────────────────────────────────────────────────
    processed_ids: set[int] = set()
    seen_hashes:   set[str] = set()
    saved = 0

    if IDS_FILE.exists():
        processed_ids = {int(x) for x in IDS_FILE.read_text().splitlines() if x.strip()}
    if OUT_FILE.exists():
        for line in OUT_FILE.read_text(encoding='utf-8').splitlines():
            if line.strip():
                rec = json.loads(line)
                seen_hashes.add(sha256(rec['text']))
                saved += 1
        print(f'Resuming — {saved:,} sentences already saved, {len(processed_ids):,} articles processed.')

    ids_fh = open(IDS_FILE, 'a')
    out_fh = open(OUT_FILE, 'a', encoding='utf-8')

    # ── Category BFS ──────────────────────────────────────────────────────────
    print(f'\nTarget  : {args.target:,} sentences')
    print(f'Max depth: {args.depth}')
    print('\nCollecting article IDs via category BFS …')

    # Queue entries: (category_name, depth)
    queue: deque[tuple[str, int]] = deque()
    seen_cats: set[str] = set()

    for seed in SEED_CATEGORIES:
        if seed not in seen_cats:
            queue.append((seed, 0))
            seen_cats.add(seed)

    article_ids: list[int] = []
    cat_bar = tqdm(desc='Categories', unit='cat')

    while queue and saved < args.target:
        cat_name, depth = queue.popleft()
        cat_bar.update(1)
        cat_bar.set_postfix(depth=depth, articles=len(article_ids), saved=saved)

        # Collect article IDs from this category
        ids = get_article_ids(cat_name, session)
        for pid in ids:
            if pid not in processed_ids:
                article_ids.append(pid)

        # Recurse into subcategories
        if depth < args.depth:
            for subcat in get_subcategories(cat_name, session):
                if subcat not in seen_cats:
                    seen_cats.add(subcat)
                    queue.append((subcat, depth + 1))

        # Process accumulated article IDs in batches
        while len(article_ids) >= args.batch and saved < args.target:
            batch_ids = article_ids[:args.batch]
            article_ids = article_ids[args.batch:]

            for page_id, title, wikitext in fetch_article_texts(batch_ids, session):
                if page_id in processed_ids:
                    continue
                processed_ids.add(page_id)
                ids_fh.write(f'{page_id}\n')
                ids_fh.flush()

                for sent in wikitext_to_sentences(wikitext):
                    h = sha256(sent)
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)
                    record = {
                        'text':   sent,
                        'label':  0,
                        'source': 'wikipedia_de_history',
                        'split':  '',
                    }
                    out_fh.write(json.dumps(record, ensure_ascii=False) + '\n')
                    saved += 1
                    if saved >= args.target:
                        break

    cat_bar.close()

    # Process any remaining article IDs
    while article_ids and saved < args.target:
        batch_ids = article_ids[:args.batch]
        article_ids = article_ids[args.batch:]
        for page_id, title, wikitext in fetch_article_texts(batch_ids, session):
            if page_id in processed_ids:
                continue
            processed_ids.add(page_id)
            ids_fh.write(f'{page_id}\n')
            ids_fh.flush()
            for sent in wikitext_to_sentences(wikitext):
                h = sha256(sent)
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                record = {
                    'text':   sent,
                    'label':  0,
                    'source': 'wikipedia_de_history',
                    'split':  '',
                }
                out_fh.write(json.dumps(record, ensure_ascii=False) + '\n')
                saved += 1
                if saved >= args.target:
                    break

    ids_fh.close()
    out_fh.close()

    print(f'\nDone — {saved:,} sentences saved to {OUT_FILE}')
    print(f'Articles processed: {len(processed_ids):,}')
    print(f'Categories visited: {len(seen_cats):,}')


if __name__ == '__main__':
    main()
