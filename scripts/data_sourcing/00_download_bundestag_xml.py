"""
Script 00: Download Bundestag Plenary Protocol ZIP Files
========================================================
Discovers download URLs from the Bundestag open data page and downloads
ZIP archives for the requested parliamentary periods (Wahlperioden).

Downloads go to: data/raw/bundestag/ppXX/
Already-present periods are skipped automatically.

Source: https://www.bundestag.de/services/opendata/plenarprotokolle

Usage:
    python scripts/data_sourcing/00_download_bundestag_xml.py
    python scripts/data_sourcing/00_download_bundestag_xml.py --periods 12 13 14 16 18
    python scripts/data_sourcing/00_download_bundestag_xml.py --dry_run
"""

import argparse
import re
import time
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT    = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / 'data/raw/bundestag'

# ── Bundestag AJAX endpoint for the plenary protocols page ────────────────────

AJAX_URL    = ('https://www.bundestag.de/ajax/filterlist/de/'
               'services/opendata/plenarprotokolle/488214-488214')
BASE_URL    = 'https://www.bundestag.de'
USER_AGENT  = 'ai-text-detector-research/1.0 (academic)'
DELAY_S     = 2.0   # polite delay between requests

# ── Default periods to download (excluding already-downloaded 11,15,17,19) ───

DEFAULT_PERIODS = [15, 16, 17, 18, 19]


def discover_urls(session: requests.Session) -> dict[int, str]:
    """Scrape all ZIP download URLs from the Bundestag open data AJAX endpoint."""
    urls: dict[int, str] = {}
    offset = 0

    while True:
        params = {'offset': offset} if offset else {}
        resp = session.get(AJAX_URL, params=params, timeout=30)
        resp.raise_for_status()
        html = resp.text

        found = re.findall(
            r'href="(https?://[^"]*pp(\d+)\.zip)"',
            html
        )
        if not found:
            break

        for url, period_str in found:
            urls[int(period_str)] = url

        # Check if there are more pages
        hits_match  = re.search(r'data-hits="(\d+)"', html)
        limit_match = re.search(r'data-limit="(\d+)"', html)
        if hits_match and limit_match:
            total = int(hits_match.group(1))
            limit = int(limit_match.group(1))
            offset += limit
            if offset >= total:
                break
        else:
            break

        time.sleep(DELAY_S)

    return urls


def download_zip(session: requests.Session, url: str, dest: Path) -> None:
    """Stream-download a ZIP file with a progress bar."""
    resp = session.get(url, stream=True, timeout=120)
    resp.raise_for_status()
    total = int(resp.headers.get('content-length', 0))

    with open(dest, 'wb') as f, tqdm(
        total=total, unit='B', unit_scale=True,
        desc=dest.name, leave=False
    ) as bar:
        for chunk in resp.iter_content(chunk_size=65536):
            f.write(chunk)
            bar.update(len(chunk))


def extract_zip(zip_path: Path, out_dir: Path) -> int:
    """Extract all XML files from a ZIP into out_dir. Returns file count."""
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            if member.lower().endswith('.xml'):
                zf.extract(member, out_dir)
                # Flatten: move files out of any subdirectory
                extracted = out_dir / member
                if extracted.parent != out_dir:
                    target = out_dir / extracted.name
                    extracted.replace(target)
                    try:
                        extracted.parent.rmdir()
                    except OSError:
                        pass
                count += 1
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--periods', type=int, nargs='+', default=DEFAULT_PERIODS,
                        help='Wahlperioden to download (default: 12 13 14 16 18)')
    parser.add_argument('--dry_run', action='store_true',
                        help='Show what would be downloaded without downloading')
    args = parser.parse_args()

    session = requests.Session()
    session.headers['User-Agent'] = USER_AGENT

    # ── Discover URLs ─────────────────────────────────────────────────────────
    print('[1/3] Discovering download URLs from bundestag.de …')
    all_urls = discover_urls(session)
    print(f'      Found {len(all_urls)} periods: {sorted(all_urls.keys())}')

    # ── Filter to requested periods ───────────────────────────────────────────
    to_download = []
    for p in sorted(args.periods):
        out_dir = RAW_DIR / f'pp{p:02d}'
        if out_dir.exists() and any(out_dir.glob('*.xml')):
            print(f'      pp{p:02d}: already present ({len(list(out_dir.glob("*.xml")))} files) — skipping')
            continue
        if p not in all_urls:
            print(f'      pp{p:02d}: no URL found — skipping')
            continue
        to_download.append((p, all_urls[p]))

    if not to_download:
        print('\nNothing to download.')
        return

    print(f'\n[2/3] Periods to download: {[p for p, _ in to_download]}')
    for p, url in to_download:
        print(f'      pp{p:02d}: {url}')

    if args.dry_run:
        print('\n[dry run] Exiting without downloading.')
        return

    # ── Download and extract ──────────────────────────────────────────────────
    print('\n[3/3] Downloading and extracting …\n')
    tmp_dir = RAW_DIR / '_tmp'
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for p, url in to_download:
        print(f'  ── Period {p} ──────────────────────────────')
        zip_path = tmp_dir / f'pp{p:02d}.zip'
        out_dir  = RAW_DIR / f'pp{p:02d}'

        print(f'  Downloading {url} …')
        download_zip(session, url, zip_path)
        print(f'  Downloaded: {zip_path.stat().st_size / 1e6:.1f} MB')

        print(f'  Extracting to {out_dir} …')
        n = extract_zip(zip_path, out_dir)
        print(f'  Extracted: {n} XML files')

        zip_path.unlink()
        time.sleep(DELAY_S)

    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    print('\nDone. Run 03_bundestag_scraper_remaining.py to process the files.')


if __name__ == '__main__':
    main()
