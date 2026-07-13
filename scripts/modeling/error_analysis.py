"""
Error analysis: compare binary classifier vs char n-gram OC-SVM on the test set.

Loads saved models and val-tuned thresholds, runs both on the test split, then
finds concrete examples in four diagnostic categories:

  A  Human  — OC-SVM wrong (false positive), Binary correct
  B  AI     — OC-SVM misses,                 Binary catches
  C  Human  — Binary false positive (flagged as AI)
  D  AI     — Binary false negative (missed as human)

Usage:
    python scripts/modeling/error_analysis.py [--n_examples 3]
"""

import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parents[2]

HUMAN_FILE  = ROOT / 'data/processed/human/combined_sentences.jsonl'
AI_FILE     = ROOT / 'data/processed/ai/ai_sentences_all.jsonl'

BINARY_DIR  = ROOT / 'models/binary'
CHARGRAM_DIR = ROOT / 'models/chargram'

# ── Stylometric feature extraction (mirrors train_binary.py) ──────────────────

FUNCTION_WORDS = {
    'der', 'die', 'das', 'ein', 'eine', 'einer', 'einem', 'einen', 'eines',
    'und', 'oder', 'aber', 'wenn', 'weil', 'dass', 'ob', 'damit', 'obwohl',
    'in', 'an', 'auf', 'für', 'von', 'zu', 'mit', 'bei', 'nach', 'über',
    'unter', 'vor', 'hinter', 'neben', 'zwischen', 'durch', 'gegen', 'ohne',
    'ich', 'du', 'er', 'sie', 'es', 'wir', 'ihr',
    'mich', 'dich', 'ihn', 'uns', 'euch', 'ihnen', 'sich',
    'ist', 'sind', 'war', 'waren', 'hat', 'haben', 'hatte', 'hatten',
    'wird', 'werden', 'wurde', 'wurden',
    'dem', 'den', 'des', 'diesem', 'dieser', 'dieses', 'diesen',
    'als', 'wie', 'da', 'hier', 'dort', 'nun', 'dann', 'denn',
    'auch', 'noch', 'schon', 'nur', 'doch', 'ja', 'so', 'mehr', 'man',
}
SUBJUNCTIVE = {
    'würde', 'würden', 'wäre', 'wären', 'hätte', 'hätten',
    'könnte', 'könnten', 'sollte', 'sollten', 'müsste', 'müssten',
    'dürfte', 'dürften', 'möchte', 'möchten',
}
PASSIVE    = {'werden', 'wird', 'wurde', 'wurden', 'worden', 'werde'}
NEGATION   = {'nicht', 'kein', 'keine', 'keiner', 'keinem', 'keinen', 'keines',
               'niemals', 'nie', 'niemand'}
DISCOURSE  = {
    'jedoch', 'allerdings', 'deshalb', 'daher', 'dennoch', 'trotzdem',
    'außerdem', 'zunächst', 'schließlich', 'insbesondere', 'gleichzeitig',
    'vielmehr', 'zwar', 'nämlich', 'also', 'übrigens', 'immerhin',
    'einerseits', 'andererseits', 'letztlich', 'grundsätzlich',
}
HEDGING    = {
    'vielleicht', 'möglicherweise', 'wahrscheinlich', 'eventuell',
    'gewissermaßen', 'weitgehend', 'durchaus', 'teilweise', 'tendenziell',
}
_VOWELS = re.compile(r'[aeiouäöüAEIOUÄÖÜ]+')


def extract_features(text: str) -> np.ndarray:
    words_raw = text.split()
    n         = len(words_raw) or 1
    tokens    = [re.sub(r'[^\wäöüÄÖÜß]', '', w).lower() for w in words_raw]
    tokens    = [t for t in tokens if t]
    n_tok     = len(tokens) or 1
    all_chars = re.sub(r'\s', '', text)
    n_chars   = len(all_chars) or 1

    def ratio(ws): return sum(1 for t in tokens if t in ws) / n_tok

    syllable_counts = [max(1, len(_VOWELS.findall(t))) for t in tokens if t]
    clause_markers  = {'dass', 'weil', 'obwohl', 'wenn', 'falls', 'da', 'damit',
                       'während', 'nachdem', 'bevor', 'sobald', 'sofern', 'indem', 'als', 'ob'}

    return np.array([
        n,
        float(np.mean([len(t) for t in tokens])) if tokens else 0.0,
        sum(1 for t in tokens if len(t) > 10) / n_tok,
        len(set(tokens)) / n_tok,
        sum(1 for t in tokens if re.search(r'[äöüÄÖÜß]', t)) / n_tok,
        sum(1 for w in words_raw[1:] if w[0].isupper() and len(w) > 12) / n if len(words_raw) > 1 else 0,
        sum(1 for c in text[1:] if c.isupper()) / n_chars,
        text.count(',') / n, text.count(';') / n, text.count(':') / n,
        text.count('–') / n,
        sum(c.isdigit() for c in text) / n_chars,
        float(text.rstrip().endswith('?')),
        float(text.rstrip().endswith('!')),
        ratio(FUNCTION_WORDS), ratio(SUBJUNCTIVE), ratio(PASSIVE),
        ratio(NEGATION), ratio(DISCOURSE), ratio(HEDGING),
        float(np.mean(syllable_counts)) if syllable_counts else 1.0,
        ratio(clause_markers),
    ], dtype=np.float64)


def extract_batch(texts: list[str], desc: str = '') -> np.ndarray:
    return np.vstack([extract_features(t)
                      for t in tqdm(texts, desc=desc, unit='sent', leave=False)])


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_examples', type=int, default=3,
                        help='Examples to show per category (default: 3)')
    args = parser.parse_args()

    # ── Load test data ────────────────────────────────────────────────────────
    print('[1/4] Loading test data …')
    human_texts = [json.loads(l)['text']
                   for l in HUMAN_FILE.read_text(encoding='utf-8').splitlines()
                   if l.strip() and json.loads(l).get('split') == 'test']
    ai_texts    = [json.loads(l)['text']
                   for l in AI_FILE.read_text(encoding='utf-8').splitlines()
                   if l.strip() and json.loads(l).get('split') == 'test']

    all_texts  = human_texts + ai_texts
    all_labels = np.array([0] * len(human_texts) + [1] * len(ai_texts))
    print(f'      Human test: {len(human_texts):,}   AI test: {len(ai_texts):,}')

    # ── Load thresholds ───────────────────────────────────────────────────────
    bin_thr  = json.loads((BINARY_DIR  / 'threshold.json').read_text())['threshold']
    cgram_thr = json.loads((CHARGRAM_DIR / 'threshold.json').read_text())['threshold']
    print(f'      Binary threshold : {bin_thr:.6f}')
    print(f'      Chargram threshold: {cgram_thr:.6f}')

    # ── Binary model features ─────────────────────────────────────────────────
    print('\n[2/4] Building binary features …')
    tfidf  = joblib.load(BINARY_DIR / 'tfidf.joblib')
    svd    = joblib.load(BINARY_DIR / 'svd.joblib')
    scaler = joblib.load(BINARY_DIR / 'scaler.joblib')
    clf    = joblib.load(BINARY_DIR / 'best_model.joblib')

    X_sty   = extract_batch(all_texts, 'stylometric')
    X_tfidf = svd.transform(tfidf.transform(all_texts))
    X_bin   = scaler.transform(np.hstack([X_sty, X_tfidf]))

    bin_probs = clf.predict_proba(X_bin)[:, 1]
    bin_preds = (bin_probs >= bin_thr).astype(int)

    # ── Char n-gram OC-SVM features ───────────────────────────────────────────
    print('\n[3/4] Building chargram OC-SVM features …')
    cg_vec    = joblib.load(CHARGRAM_DIR / 'tfidf_vectorizer.joblib')
    cg_svd    = joblib.load(CHARGRAM_DIR / 'svd_transformer.joblib')
    cg_scaler = joblib.load(CHARGRAM_DIR / 'scaler.joblib')
    cg_ocsvm  = joblib.load(CHARGRAM_DIR / 'ocsvm_model.joblib')

    X_cg      = cg_scaler.transform(cg_svd.transform(cg_vec.transform(all_texts)))
    cg_scores = cg_ocsvm.decision_function(X_cg)
    cg_preds  = (cg_scores <= cgram_thr).astype(int)   # 1 = AI

    # ── Error analysis ────────────────────────────────────────────────────────
    print('\n[4/4] Categorising errors …')
    records = []
    for text, label, bp, op, bprob, oscore in zip(
            all_texts, all_labels, bin_preds, cg_preds, bin_probs, cg_scores):
        records.append({
            'text':        text,
            'label':       int(label),
            'bin_pred':    int(bp),
            'cg_pred':     int(op),
            'bin_prob':    float(bprob),
            'cg_score':    float(oscore),
        })

    # A: Human — OC-SVM false positive, Binary correct (human)
    cat_A = [r for r in records if r['label'] == 0 and r['cg_pred'] == 1 and r['bin_pred'] == 0]
    cat_A.sort(key=lambda r: r['cg_score'])            # most wrongly flagged by OC-SVM

    # B: AI — OC-SVM misses (says human), Binary catches (says AI)
    cat_B = [r for r in records if r['label'] == 1 and r['cg_pred'] == 0 and r['bin_pred'] == 1]
    cat_B.sort(key=lambda r: -r['bin_prob'])           # most confidently caught by binary

    # C: Human — Binary false positive (says AI)
    cat_C = [r for r in records if r['label'] == 0 and r['bin_pred'] == 1]
    cat_C.sort(key=lambda r: -r['bin_prob'])           # most confidently wrong

    # D: AI — Binary false negative (says human)
    cat_D = [r for r in records if r['label'] == 1 and r['bin_pred'] == 0]
    cat_D.sort(key=lambda r: r['bin_prob'])            # most confidently missed

    categories = [
        ('A', 'Human — OC-SVM false positive, Binary correct', cat_A),
        ('B', 'AI   — OC-SVM miss, Binary catches',            cat_B),
        ('C', 'Human — Binary false positive (→ AI)',          cat_C),
        ('D', 'AI   — Binary false negative (→ Human)',        cat_D),
    ]

    # Summary counts
    print()
    print(f'  {"Category":<50} {"Count":>7}')
    print(f'  {"-"*58}')
    for letter, desc, cat in categories:
        print(f'  {letter}: {desc:<46} {len(cat):>7,}')

    # Overall metrics
    print()
    bin_fpr = float((bin_preds[all_labels == 0] == 1).mean())
    bin_tpr = float((bin_preds[all_labels == 1] == 1).mean())
    cg_fpr  = float((cg_preds[all_labels == 0] == 1).mean())
    cg_tpr  = float((cg_preds[all_labels == 1] == 1).mean())
    print(f'  Binary     FPR={bin_fpr:.2%}  TPR={bin_tpr:.2%}  (threshold={bin_thr:.4f})')
    print(f'  Chargram   FPR={cg_fpr:.2%}  TPR={cg_tpr:.2%}  (threshold={cgram_thr:.4f})')

    # Print examples
    n = args.n_examples
    for letter, desc, cat in categories:
        print(f'\n{"="*72}')
        print(f'Category {letter}: {desc}  [{len(cat):,} total]')
        print(f'{"="*72}')
        if not cat:
            print('  (no examples)')
            continue
        for i, ex in enumerate(cat[:n]):
            print(f'\n  Example {i+1}:')
            print(f'  Label       : {"Human" if ex["label"] == 0 else "AI"}')
            print(f'  Binary      : prob={ex["bin_prob"]:.4f}  → {"AI" if ex["bin_pred"] else "Human"}')
            print(f'  Chargram    : score={ex["cg_score"]:.4f}  → {"AI" if ex["cg_pred"] else "Human"}')
            print(f'  Text        : {ex["text"][:300]}{"…" if len(ex["text"]) > 300 else ""}')


if __name__ == '__main__':
    main()
