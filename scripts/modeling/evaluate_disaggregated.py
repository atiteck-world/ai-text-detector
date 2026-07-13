"""
Domain- and source-disaggregated evaluation of the saved binary classifier.

Loads the trained LinearSVC pipeline from models/binary/ and evaluates on the
held-out test split broken down by:
  - Domain      : political vs. historical
  - Human source: bundestag_p15 / p17 / p19 / wikipedia_de_history  (FPR per source)
  - AI source   : per model slug                                      (TPR per model)

Writes:
  models/binary/disaggregated_results.json
  models/binary/disaggregated_roc.png

Usage:
    python scripts/modeling/evaluate_disaggregated.py
"""

import json
import re
from collections import defaultdict
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT       = Path(__file__).resolve().parents[2]
HUMAN_FILE = ROOT / 'data/processed/embeddings/human_meta.jsonl'
AI_FILE    = ROOT / 'data/processed/ai/ai_sentences_all.jsonl'
MODEL_DIR  = ROOT / 'models/binary'

# ── Domain mapping ────────────────────────────────────────────────────────────

POLITICAL_SOURCES  = {'bundestag_p15', 'bundestag_p17', 'bundestag_p19'}
HISTORICAL_SOURCES = {'wikipedia_de_history'}


def source_to_domain(source: str) -> str:
    if source in POLITICAL_SOURCES:
        return 'political'
    if source in HISTORICAL_SOURCES:
        return 'historical'
    return 'unknown'


# ── Feature extraction (mirrors train_binary.py) ──────────────────────────────

_VOWELS = re.compile(r'[aeiouäöüAEIOUÄÖÜ]+')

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


def extract_features(text: str) -> np.ndarray:
    words_raw = text.split()
    n         = len(words_raw) or 1
    tokens    = [re.sub(r'[^\wäöüÄÖÜß]', '', w).lower() for w in words_raw]
    tokens    = [t for t in tokens if t]
    n_tok     = len(tokens) or 1

    avg_word_len     = float(np.mean([len(t) for t in tokens])) if tokens else 0.0
    long_word_ratio  = sum(1 for t in tokens if len(t) > 10) / n_tok
    type_token_ratio = len(set(tokens)) / n_tok
    umlaut_ratio     = sum(1 for t in tokens if re.search(r'[äöüÄÖÜß]', t)) / n_tok
    mid_words        = words_raw[1:]
    compound_ratio   = sum(1 for w in mid_words if w[0].isupper() and len(w) > 12) / n if mid_words else 0
    all_chars        = re.sub(r'\s', '', text)
    n_chars          = len(all_chars) or 1
    uppercase_mid    = sum(1 for c in text[1:] if c.isupper())
    syllable_counts  = [max(1, len(_VOWELS.findall(t))) for t in tokens if t]
    avg_syl          = float(np.mean(syllable_counts)) if syllable_counts else 1.0
    clause_markers   = {'dass', 'weil', 'obwohl', 'wenn', 'falls', 'da', 'damit',
                        'während', 'nachdem', 'bevor', 'sobald', 'sofern', 'indem', 'als', 'ob'}

    def ratio(ws): return sum(1 for t in tokens if t in ws) / n_tok

    return np.array([
        n, avg_word_len, long_word_ratio, type_token_ratio,
        umlaut_ratio, compound_ratio, uppercase_mid / n_chars,
        text.count(',') / n, text.count(';') / n, text.count(':') / n,
        text.count('–') / n, sum(c.isdigit() for c in text) / n_chars,
        float(text.rstrip().endswith('?')), float(text.rstrip().endswith('!')),
        ratio(FUNCTION_WORDS), ratio(SUBJUNCTIVE), ratio(PASSIVE),
        ratio(NEGATION), ratio(DISCOURSE), ratio(HEDGING),
        avg_syl, ratio(clause_markers),
    ], dtype=np.float64)


def extract_batch(texts: list[str], desc: str = '') -> np.ndarray:
    return np.vstack([extract_features(t) for t in tqdm(texts, desc=desc, unit='sent', leave=False)])


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # ── Load pipeline ─────────────────────────────────────────────────────────
    print('Loading saved pipeline …')
    model  = joblib.load(MODEL_DIR / 'best_model.joblib')
    scaler = joblib.load(MODEL_DIR / 'scaler.joblib')
    tfidf  = joblib.load(MODEL_DIR / 'tfidf.joblib')
    svd    = joblib.load(MODEL_DIR / 'svd.joblib')

    def transform(texts: list[str]) -> np.ndarray:
        X_sty   = extract_batch(texts)
        X_tfidf = svd.transform(tfidf.transform(texts))
        X       = np.hstack([X_sty, X_tfidf])
        return scaler.transform(X)

    # ── Load test records ─────────────────────────────────────────────────────
    print('Loading human test sentences …')
    human_recs = [
        json.loads(l) for l in HUMAN_FILE.read_text(encoding='utf-8').splitlines()
        if l.strip() and json.loads(l).get('split') == 'test'
    ]
    print(f'  {len(human_recs):,} human test sentences')

    print('Loading AI test sentences …')
    ai_recs = [
        json.loads(l) for l in AI_FILE.read_text(encoding='utf-8').splitlines()
        if l.strip() and json.loads(l).get('split') == 'test'
    ]
    print(f'  {len(ai_recs):,} AI test sentences')

    # ── Feature extraction ────────────────────────────────────────────────────
    print('\nExtracting features …')
    human_texts = [r['text'] for r in human_recs]
    ai_texts    = [r['text'] for r in ai_recs]

    X_human = transform(human_texts)
    X_ai    = transform(ai_texts)

    scores_human = model.decision_function(X_human)
    scores_ai    = model.decision_function(X_ai)
    preds_human  = model.predict(X_human)
    preds_ai     = model.predict(X_ai)

    # ── Overall metrics ───────────────────────────────────────────────────────
    y_true  = np.concatenate([np.zeros(len(scores_human)), np.ones(len(scores_ai))])
    y_score = np.concatenate([scores_human, scores_ai])
    overall_auc = roc_auc_score(y_true, y_score)
    overall_fpr = float((preds_human == 1).mean())
    overall_tpr = float((preds_ai == 1).mean())

    print(f'\n{"─"*55}')
    print(f'  Overall   AUC={overall_auc:.4f}  FPR={overall_fpr:.2%}  TPR={overall_tpr:.2%}')
    print(f'{"─"*55}')

    # ── Human FPR by source ───────────────────────────────────────────────────
    by_source: dict[str, list] = defaultdict(list)
    for rec, pred in zip(human_recs, preds_human):
        by_source[rec['source']].append(int(pred))

    print(f'\n  Human FPR by source:')
    print(f'  {"Source":<28} {"N":>7}  {"FPR":>7}')
    print(f'  {"─"*46}')
    source_results = {}
    for source in sorted(by_source):
        preds_s = by_source[source]
        fpr_s   = sum(preds_s) / len(preds_s)
        domain  = source_to_domain(source)
        print(f'  {source:<28} {len(preds_s):>7,}  {fpr_s:>7.2%}  [{domain}]')
        source_results[source] = {'n': len(preds_s), 'fpr': round(fpr_s, 4), 'domain': domain}

    # ── AI TPR by source model ────────────────────────────────────────────────
    by_ai_source: dict[str, list] = defaultdict(list)
    for rec, pred in zip(ai_recs, preds_ai):
        by_ai_source[rec['source']].append(int(pred))

    print(f'\n  AI TPR by model:')
    print(f'  {"Model":<35} {"N":>6}  {"TPR":>7}')
    print(f'  {"─"*52}')
    model_results = {}
    for src in sorted(by_ai_source):
        preds_s = by_ai_source[src]
        tpr_s   = sum(preds_s) / len(preds_s)
        domain  = next((r['domain'] for r in ai_recs if r['source'] == src), 'unknown')
        print(f'  {src:<35} {len(preds_s):>6,}  {tpr_s:>7.2%}  [{domain}]')
        model_results[src] = {'n': len(preds_s), 'tpr': round(tpr_s, 4), 'domain': domain}

    # ── By domain ─────────────────────────────────────────────────────────────
    domain_results = {}
    for domain in ('political', 'historical'):
        h_mask   = np.array([source_to_domain(r['source']) == domain for r in human_recs])
        a_mask   = np.array([r.get('domain') == domain for r in ai_recs])

        if h_mask.sum() == 0 or a_mask.sum() == 0:
            continue

        sh = scores_human[h_mask]
        sa = scores_ai[a_mask]
        ph = preds_human[h_mask]
        pa = preds_ai[a_mask]

        yt  = np.concatenate([np.zeros(len(sh)), np.ones(len(sa))])
        ys  = np.concatenate([sh, sa])
        auc = roc_auc_score(yt, ys)
        fpr = float((ph == 1).mean())
        tpr = float((pa == 1).mean())

        domain_results[domain] = {
            'auc': round(auc, 4), 'fpr': round(fpr, 4), 'tpr': round(tpr, 4),
            'n_human': int(h_mask.sum()), 'n_ai': int(a_mask.sum()),
        }

    print(f'\n  By domain:')
    print(f'  {"Domain":<14} {"N human":>9}  {"N AI":>7}  {"AUC":>7}  {"FPR":>7}  {"TPR":>7}')
    print(f'  {"─"*60}')
    for domain, dr in domain_results.items():
        print(f'  {domain:<14} {dr["n_human"]:>9,}  {dr["n_ai"]:>7,}  '
              f'{dr["auc"]:>7.4f}  {dr["fpr"]:>7.2%}  {dr["tpr"]:>7.2%}')

    # ── ROC curves by domain ──────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 6))
    colors  = {'political': 'steelblue', 'historical': 'darkorange', 'overall': 'black'}

    fpr_all, tpr_all, _ = roc_curve(y_true, y_score)
    ax.plot(fpr_all, tpr_all, color=colors['overall'], linewidth=2,
            label=f'Overall (AUC={overall_auc:.3f})')

    for domain, dr in domain_results.items():
        h_mask = np.array([source_to_domain(r['source']) == domain for r in human_recs])
        a_mask = np.array([r.get('domain') == domain for r in ai_recs])
        yt     = np.concatenate([np.zeros(h_mask.sum()), np.ones(a_mask.sum())])
        ys     = np.concatenate([scores_human[h_mask], scores_ai[a_mask]])
        fpr_d, tpr_d, _ = roc_curve(yt, ys)
        ax.plot(fpr_d, tpr_d, color=colors[domain], linewidth=1.8, linestyle='--',
                label=f'{domain.capitalize()} (AUC={dr["auc"]:.3f})')

    ax.plot([0, 1], [0, 1], 'k:', linewidth=1, alpha=0.5)
    ax.set_xlabel('False Positive Rate (human flagged as AI)')
    ax.set_ylabel('True Positive Rate (AI detected)')
    ax.set_title('Binary Classifier ROC — by domain')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path = MODEL_DIR / 'disaggregated_roc.png'
    plt.savefig(str(plot_path), dpi=150, bbox_inches='tight')
    plt.close()

    # ── Save JSON ─────────────────────────────────────────────────────────────
    out = {
        'overall':        {'auc': round(overall_auc, 4), 'fpr': round(overall_fpr, 4), 'tpr': round(overall_tpr, 4)},
        'by_domain':      domain_results,
        'by_human_source': source_results,
        'by_ai_model':    model_results,
    }
    (MODEL_DIR / 'disaggregated_results.json').write_text(json.dumps(out, indent=2), encoding='utf-8')

    print(f'\n  Results : {MODEL_DIR}/disaggregated_results.json')
    print(f'  ROC plot: {plot_path}')


if __name__ == '__main__':
    main()
