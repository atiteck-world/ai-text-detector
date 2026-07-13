"""
Binary classifier for AI-generated text detection.

Combines two feature sets:
  1. Stylometric features (22 hand-crafted features)
  2. Character n-gram TF-IDF + TruncatedSVD (100 dims)

Classifiers evaluated:
  - Logistic Regression (L2, class_weight='balanced')
  - Linear SVC        (class_weight='balanced')
  - Random Forest

Training data:
  Human: 5,000 random sentences from training split (label 0)
  AI:    800 sentences from ai_sentences_all.jsonl (label 1)

Test data:
  Human: full human test split (54,970 sentences) — measures FPR
  AI:    remaining 200 AI sentences               — measures TPR

Writes:
  models/binary/best_model.joblib
  models/binary/scaler.joblib
  models/binary/tfidf.joblib
  models/binary/svd.joblib
  models/binary/eval_results.json
  models/binary/eval_scores.png
  models/binary/feature_importance.png

Usage:
    python scripts/modeling/train_binary.py
    python scripts/modeling/train_binary.py --n_human 5000 --n_ai 800
"""

import argparse
import json
import re
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT      = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / 'models/binary'

RANDOM_SEED = 42

# ── German word lists (same as stylometric script) ────────────────────────────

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
_VOWELS    = re.compile(r'[aeiouäöüAEIOUÄÖÜ]+')

FEATURE_NAMES = [
    'word_count', 'avg_word_len', 'long_word_ratio', 'type_token_ratio',
    'umlaut_ratio', 'compound_ratio', 'uppercase_mid_ratio',
    'comma_per_word', 'semicolon_per_word', 'colon_per_word',
    'dash_per_word', 'digit_ratio', 'ends_question', 'ends_exclamation',
    'function_word_ratio', 'subjunctive_ratio', 'passive_ratio',
    'negation_ratio', 'discourse_marker_ratio', 'hedging_ratio',
    'avg_syllables_per_word', 'clause_density',
]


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


def extract_batch(texts, desc=''):
    return np.vstack([extract_features(t) for t in tqdm(texts, desc=desc, unit='sent', leave=False)])


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_human',    type=int, default=None,
                        help='Human training sentences (default: all)')
    parser.add_argument('--n_ai',       type=int, default=None,
                        help='AI training sentences (default: all)')
    parser.add_argument('--human_file', default=str(ROOT / 'data/processed/human/combined_sentences.jsonl'))
    parser.add_argument('--ai_file',    default=str(ROOT / 'data/processed/ai/ai_sentences_all.jsonl'))
    args = parser.parse_args()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_SEED)

    # ── Load all records ──────────────────────────────────────────────────────
    print('[1/6] Loading data …')
    records = [json.loads(l) for l in Path(args.human_file).read_text(encoding='utf-8').splitlines() if l.strip()]
    by_split = {'train': [], 'val': [], 'test': []}
    for r in records:
        by_split[r['split']].append(r['text'])

    ai_by_split: dict[str, list[str]] = {'train': [], 'val': [], 'test': []}
    for line in Path(args.ai_file).read_text(encoding='utf-8').splitlines():
        if line.strip():
            rec = json.loads(line)
            ai_by_split[rec['split']].append(rec['text'])

    # Subsample AI training sentences (cap at --n_ai, shuffle for reproducibility)
    rng.shuffle(ai_by_split['train'])
    ai_train = ai_by_split['train'] if args.n_ai is None else ai_by_split['train'][:args.n_ai]
    ai_val   = ai_by_split['val']
    ai_test  = ai_by_split['test']

    # Subsample human training data
    human_train_all = by_split['train']
    if args.n_human is None or args.n_human >= len(human_train_all):
        human_train = human_train_all
    else:
        idx = rng.choice(len(human_train_all), size=args.n_human, replace=False)
        human_train = [human_train_all[i] for i in sorted(idx)]
    human_val  = by_split['val']
    human_test = by_split['test']

    print(f'      Human  train: {len(human_train):,}  |  AI train: {len(ai_train):,}')
    print(f'      Human  val  : {len(human_val):,}  |  AI val  : {len(ai_val):,}')
    print(f'      Human  test : {len(human_test):,}  |  AI test : {len(ai_test):,}')

    # ── Feature extraction ────────────────────────────────────────────────────
    print('\n[2/6] Extracting stylometric features …')
    X_sty_human_tr = extract_batch(human_train, 'stylo human train')
    X_sty_ai_tr    = extract_batch(ai_train,    'stylo AI train   ')
    X_sty_human_va = extract_batch(human_val,   'stylo human val  ')
    X_sty_ai_va    = extract_batch(ai_val,      'stylo AI val     ')
    X_sty_human_te = extract_batch(human_test,  'stylo human test ')
    X_sty_ai_te    = extract_batch(ai_test,     'stylo AI test    ')

    print('\n[3/6] Fitting TF-IDF + SVD on training texts …')
    tfidf = TfidfVectorizer(
        analyzer='char_wb', ngram_range=(2, 5),
        max_features=30_000, sublinear_tf=True
    )
    svd = TruncatedSVD(n_components=100, random_state=RANDOM_SEED)

    all_train_texts = human_train + ai_train
    tfidf.fit(all_train_texts)
    T_train_raw = tfidf.transform(all_train_texts)
    svd.fit(T_train_raw)

    X_tfidf_human_tr = svd.transform(tfidf.transform(human_train))
    X_tfidf_ai_tr    = svd.transform(tfidf.transform(ai_train))
    X_tfidf_human_va = svd.transform(tfidf.transform(human_val))
    X_tfidf_ai_va    = svd.transform(tfidf.transform(ai_val))
    X_tfidf_human_te = svd.transform(tfidf.transform(human_test))
    X_tfidf_ai_te    = svd.transform(tfidf.transform(ai_test))
    print(f'      TF-IDF+SVD shape: {X_tfidf_human_tr.shape[1]} dims')

    print('\n[4/6] Building feature matrices …')
    X_tr_human = np.hstack([X_sty_human_tr, X_tfidf_human_tr])
    X_tr_ai    = np.hstack([X_sty_ai_tr,    X_tfidf_ai_tr])
    X_va_human = np.hstack([X_sty_human_va, X_tfidf_human_va])
    X_va_ai    = np.hstack([X_sty_ai_va,    X_tfidf_ai_va])
    X_te_human = np.hstack([X_sty_human_te, X_tfidf_human_te])
    X_te_ai    = np.hstack([X_sty_ai_te,    X_tfidf_ai_te])

    X_train = np.vstack([X_tr_human, X_tr_ai])
    y_train = np.array([0]*len(X_tr_human) + [1]*len(X_tr_ai))
    X_val   = np.vstack([X_va_human, X_va_ai])
    y_val   = np.array([0]*len(X_va_human) + [1]*len(X_va_ai))
    X_test  = np.vstack([X_te_human, X_te_ai])
    y_test  = np.array([0]*len(X_te_human) + [1]*len(X_te_ai))

    print(f'      Train shape: {X_train.shape}  labels: {np.bincount(y_train)}')
    print(f'      Val   shape: {X_val.shape}   labels: {np.bincount(y_val)}')
    print(f'      Test  shape: {X_test.shape}   labels: {np.bincount(y_test)}')

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    # ── Train classifiers ─────────────────────────────────────────────────────
    print('\n[5/6] Training classifiers …')
    classifiers = {
        'LogisticRegression': LogisticRegression(C=1.0, max_iter=1000, class_weight='balanced', random_state=RANDOM_SEED),
        'LinearSVC':          LinearSVC(C=1.0, max_iter=2000, class_weight='balanced', random_state=RANDOM_SEED),
        'RandomForest':       RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED, n_jobs=-1),
    }

    results = {}
    best_val_auc = -1
    best_name    = None
    best_clf     = None

    for name, clf in classifiers.items():
        t0 = time.time()
        clf.fit(X_train, y_train)
        elapsed = time.time() - t0

        # Score on validation set for model selection
        if hasattr(clf, 'predict_proba'):
            val_scores = clf.predict_proba(X_val)[:, 1]
        elif hasattr(clf, 'decision_function'):
            val_scores = clf.decision_function(X_val)
        else:
            val_scores = clf.predict(X_val).astype(float)

        val_preds   = clf.predict(X_val)
        val_auc     = roc_auc_score(y_val, val_scores)
        val_fpr     = float((val_preds[y_val == 0] == 1).mean())
        val_tpr     = float((val_preds[y_val == 1] == 1).mean())

        print(f'      {name:<22} val AUC={val_auc:.4f}  FPR={val_fpr:.2%}  TPR={val_tpr:.2%}  ({elapsed:.1f}s)')
        results[name] = {
            'val_auc': round(val_auc, 4),
            'val_fpr': round(val_fpr, 4),
            'val_tpr': round(val_tpr, 4),
            'time_s':  round(elapsed, 1),
        }

        if val_auc > best_val_auc:
            best_val_auc    = val_auc
            best_name       = name
            best_clf        = clf
            best_val_scores = val_scores  # keep for threshold selection

    print(f'\n      Best classifier: {best_name}  (val AUC={best_val_auc:.4f})')

    # ── Threshold selection on val ────────────────────────────────────────────
    fpr_v, tpr_v, thr_v = roc_curve(y_val, best_val_scores)
    # Criterion: lowest FPR while keeping val TPR ≥ 80 %
    MIN_TPR = 0.80
    valid   = tpr_v >= MIN_TPR
    if valid.any():
        best_idx      = np.argmin(fpr_v[valid])
        opt_threshold = float(thr_v[valid][best_idx])
        val_fpr_opt   = float(fpr_v[valid][best_idx])
        val_tpr_opt   = float(tpr_v[valid][best_idx])
    else:
        opt_threshold = float(thr_v[np.argmax(tpr_v)])
        val_fpr_opt   = float(fpr_v[np.argmax(tpr_v)])
        val_tpr_opt   = float(tpr_v[np.argmax(tpr_v)])
    print(f'  Val threshold (TPR≥{MIN_TPR:.0%}): {opt_threshold:.4f}'
          f'  →  FPR={val_fpr_opt:.2%}  TPR={val_tpr_opt:.2%}')

    # Compute test scores for the chosen best model
    if hasattr(best_clf, 'predict_proba'):
        best_scores = best_clf.predict_proba(X_test)[:, 1]
    elif hasattr(best_clf, 'decision_function'):
        best_scores = best_clf.decision_function(X_test)
    else:
        best_scores = best_clf.predict(X_test).astype(float)

    # ── Detailed evaluation of best model ─────────────────────────────────────
    print(f'\n[6/6] Detailed evaluation on TEST set — {best_name} …')
    best_auc = roc_auc_score(y_test, best_scores)

    # Default threshold (0.5 for proba, 0 for decision_function)
    preds_default = best_clf.predict(X_test)
    fpr_default   = float((preds_default[y_test == 0] == 1).mean())
    tpr_default   = float((preds_default[y_test == 1] == 1).mean())

    # Val-tuned threshold
    preds_opt = (best_scores >= opt_threshold).astype(int)
    fpr_human = float((preds_opt[y_test == 0] == 1).mean())
    tpr_ai    = float((preds_opt[y_test == 1] == 1).mean())

    print(f'\n  Val  AUC (model selection) : {best_val_auc:.4f}')
    print(f'  Test AUC                   : {best_auc:.4f}')
    print(f'\n  Default threshold:')
    print(f'    FPR (human flagged as AI) : {fpr_default:.2%}')
    print(f'    TPR (AI correctly flagged): {tpr_default:.2%}')
    print(f'\n  Val-tuned threshold ({opt_threshold:.4f}):')
    print(f'    FPR (human flagged as AI) : {fpr_human:.2%}')
    print(f'    TPR (AI correctly flagged): {tpr_ai:.2%}')
    print()
    print(classification_report(
        y_test, preds_opt,
        target_names=['human', 'AI'],
        digits=4
    ))

    # Threshold sweep
    fpr_r, tpr_r, thresholds = roc_curve(y_test, best_scores)
    print('  Threshold analysis:')
    print(f'  {"TPR target":<12} {"FPR cost":<12} {"Threshold"}')
    for target_tpr in [0.70, 0.80, 0.90, 0.95]:
        idx = np.searchsorted(tpr_r, target_tpr)
        if idx < len(thresholds):
            print(f'  {target_tpr:.0%}          {fpr_r[idx]:.2%}        {thresholds[idx]:.4f}')

    # ── Save ──────────────────────────────────────────────────────────────────
    joblib.dump(best_clf, MODEL_DIR / 'best_model.joblib')
    joblib.dump(scaler,   MODEL_DIR / 'scaler.joblib')
    joblib.dump(tfidf,    MODEL_DIR / 'tfidf.joblib')
    joblib.dump(svd,      MODEL_DIR / 'svd.joblib')

    (MODEL_DIR / 'eval_results.json').write_text(json.dumps({
        'best_classifier':       best_name,
        'val_auc':               round(best_val_auc, 4),
        'test_auc':              round(best_auc, 4),
        'opt_threshold':         round(opt_threshold, 6),
        'val_fpr_at_threshold':  round(val_fpr_opt, 4),
        'val_tpr_at_threshold':  round(val_tpr_opt, 4),
        'test_fpr_default':      round(fpr_default, 4),
        'test_tpr_default':      round(tpr_default, 4),
        'test_fpr_tuned':        round(fpr_human, 4),
        'test_tpr_tuned':        round(tpr_ai, 4),
        'n_human_train':         len(human_train),
        'n_ai_train':            len(ai_train),
        'n_human_val':           len(human_val),
        'n_ai_val':              len(ai_val),
        'n_human_test':          int((y_test == 0).sum()),
        'n_ai_test':             int((y_test == 1).sum()),
        'all_classifiers':       results,
    }, indent=2), encoding='utf-8')

    # Save threshold so inference scripts can load it
    import json as _json
    (MODEL_DIR / 'threshold.json').write_text(
        _json.dumps({'threshold': round(opt_threshold, 6), 'criterion': 'min_fpr_tpr>=0.80_val'},
                    indent=2), encoding='utf-8'
    )

    # ── Plots ──────────────────────────────────────────────────────────────────
    scores_human = best_scores[y_test == 0]
    scores_ai    = best_scores[y_test == 1]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    lo = min(scores_human.min(), scores_ai.min())
    hi = max(scores_human.max(), scores_ai.max())
    bins = np.linspace(lo, hi, 80)
    axes[0].hist(scores_human, bins=bins, density=True, alpha=0.6,
                 color='steelblue', label=f'Human (n={len(scores_human):,})')
    axes[0].hist(scores_ai,    bins=bins, density=True, alpha=0.6,
                 color='tomato',    label=f'AI (n={len(scores_ai):,})')
    axes[0].set_xlabel('Classifier score')
    axes[0].set_ylabel('Density')
    axes[0].set_title(f'Score distributions — {best_name}\nFPR={fpr_human:.1%}  TPR={tpr_ai:.1%}')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(fpr_r, tpr_r, color='steelblue', linewidth=2,
                 label=f'{best_name}  (AUC={best_auc:.3f})')
    axes[1].plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    axes[1].scatter([fpr_default], [tpr_default], color='grey', s=80, zorder=5,
                    label=f'Default ({fpr_default:.1%} FPR, {tpr_default:.1%} TPR)')
    axes[1].scatter([fpr_human], [tpr_ai], color='red', s=80, zorder=5,
                    label=f'Val-tuned ({fpr_human:.1%} FPR, {tpr_ai:.1%} TPR)')
    axes[1].set_xlabel('FPR (human flagged as AI)')
    axes[1].set_ylabel('TPR (AI detected)')
    axes[1].set_title('ROC Curve')
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    plt.suptitle(f'Binary classifier — Stylometric + TF-IDF features', fontsize=11)
    plt.tight_layout()
    plt.savefig(str(MODEL_DIR / 'eval_scores.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # Feature importance (Logistic Regression coefficients or RF importance)
    if best_name == 'LogisticRegression':
        importance = np.abs(best_clf.coef_[0])
        feat_labels = FEATURE_NAMES + [f'tfidf_{i}' for i in range(X_tfidf_human_tr.shape[1])]
        # Show top 20 stylometric features only
        sty_imp = importance[:len(FEATURE_NAMES)]
        order   = np.argsort(sty_imp)[::-1]
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh([FEATURE_NAMES[i] for i in order[::-1]],
                sty_imp[order[::-1]], color='steelblue', alpha=0.8)
        ax.set_xlabel('|Coefficient|')
        ax.set_title(f'Logistic Regression — stylometric feature importance')
        ax.grid(True, alpha=0.3, axis='x')
        plt.tight_layout()
        plt.savefig(str(MODEL_DIR / 'feature_importance.png'), dpi=150, bbox_inches='tight')
        plt.close()
    elif best_name == 'RandomForest':
        importance = best_clf.feature_importances_[:len(FEATURE_NAMES)]
        order = np.argsort(importance)[::-1]
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh([FEATURE_NAMES[i] for i in order[::-1]],
                importance[order[::-1]], color='steelblue', alpha=0.8)
        ax.set_xlabel('Feature importance')
        ax.set_title('Random Forest — stylometric feature importance')
        ax.grid(True, alpha=0.3, axis='x')
        plt.tight_layout()
        plt.savefig(str(MODEL_DIR / 'feature_importance.png'), dpi=150, bbox_inches='tight')
        plt.close()

    print(f'\n  Models : {MODEL_DIR}/')
    print(f'  Results: {MODEL_DIR}/eval_results.json')
    print(f'  Plots  : {MODEL_DIR}/eval_scores.png')


if __name__ == '__main__':
    main()