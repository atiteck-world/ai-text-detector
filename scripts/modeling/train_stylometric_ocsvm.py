"""
One-Class SVM on stylometric features.

All features are computed deterministically from raw text — no embeddings,
no external models, no AI data required for training.

Features (22 total):
  Length      : word_count, avg_word_len, long_word_ratio, type_token_ratio
  German-ness : umlaut_ratio, compound_ratio, uppercase_mid_ratio
  Punctuation : comma_per_word, semicolon_per_word, colon_per_word,
                dash_per_word, digit_ratio, ends_question, ends_exclamation
  Grammar     : function_word_ratio, subjunctive_ratio, passive_ratio,
                negation_ratio, discourse_marker_ratio, hedging_ratio
  Structure   : avg_syllables_per_word, clause_density

Writes:
  models/stylometric/scaler.joblib
  models/stylometric/ocsvm_model.joblib
  models/stylometric/eval_results.json
  models/stylometric/feature_separation.png
  models/stylometric/eval_scores.png
"""

import argparse
import json
import re
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT      = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / 'models/stylometric'

RANDOM_SEED = 42

# ── German word lists ─────────────────────────────────────────────────────────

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
    'auch', 'noch', 'schon', 'nur', 'doch', 'ja', 'so', 'mehr',
    'man', 'sich',
}

SUBJUNCTIVE = {
    'würde', 'würden', 'wäre', 'wären', 'hätte', 'hätten',
    'könnte', 'könnten', 'sollte', 'sollten', 'müsste', 'müssten',
    'dürfte', 'dürften', 'möchte', 'möchten', 'ließe', 'ließen',
}

PASSIVE = {
    'werden', 'wird', 'wurde', 'wurden', 'worden', 'werde', 'werdet',
}

NEGATION = {
    'nicht', 'kein', 'keine', 'keiner', 'keinem', 'keinen', 'keines',
    'niemals', 'nie', 'niemand', 'nirgends', 'nirgendwo', 'weder',
}

DISCOURSE = {
    'jedoch', 'allerdings', 'deshalb', 'daher', 'dennoch', 'trotzdem',
    'außerdem', 'zunächst', 'schließlich', 'insbesondere', 'gleichzeitig',
    'darüber', 'daraus', 'dabei', 'dazu', 'dafür', 'dagegen', 'vielmehr',
    'zwar', 'nämlich', 'also', 'übrigens', 'immerhin', 'ohnehin',
    'einerseits', 'andererseits', 'entsprechend', 'letztlich', 'grundsätzlich',
}

HEDGING = {
    'vielleicht', 'möglicherweise', 'wahrscheinlich', 'eventuell',
    'gewissermaßen', 'weitgehend', 'durchaus', 'teilweise', 'tendenziell',
    'überwiegend', 'mehrheitlich', 'weitestgehend', 'im wesentlichen',
}

# Approximation: count vowel clusters as syllables
_VOWELS = re.compile(r'[aeiouäöüAEIOUÄÖÜ]+')

FEATURE_NAMES = [
    'word_count', 'avg_word_len', 'long_word_ratio', 'type_token_ratio',
    'umlaut_ratio', 'compound_ratio', 'uppercase_mid_ratio',
    'comma_per_word', 'semicolon_per_word', 'colon_per_word',
    'dash_per_word', 'digit_ratio', 'ends_question', 'ends_exclamation',
    'function_word_ratio', 'subjunctive_ratio', 'passive_ratio',
    'negation_ratio', 'discourse_marker_ratio', 'hedging_ratio',
    'avg_syllables_per_word', 'clause_density',
]


# ── Feature extraction ────────────────────────────────────────────────────────

def extract_features(text: str) -> np.ndarray:
    words_raw = text.split()
    n = len(words_raw) or 1                         # avoid /0

    # Clean tokens (strip punctuation for word-level analysis)
    tokens = [re.sub(r'[^\wäöüÄÖÜß]', '', w).lower() for w in words_raw]
    tokens = [t for t in tokens if t]
    n_tok = len(tokens) or 1

    # ── Length ────────────────────────────────────────────────────────────────
    word_count       = n
    avg_word_len     = np.mean([len(t) for t in tokens]) if tokens else 0
    long_word_ratio  = sum(1 for t in tokens if len(t) > 10) / n_tok
    type_token_ratio = len(set(tokens)) / n_tok

    # ── German-ness ───────────────────────────────────────────────────────────
    umlaut_ratio    = sum(1 for t in tokens if re.search(r'[äöüÄÖÜß]', t)) / n_tok
    # Compound nouns: capitalised tokens longer than 12 chars (mid-sentence)
    mid_words        = words_raw[1:]  # skip sentence-initial capital
    compound_ratio   = sum(1 for w in mid_words if w[0].isupper() and len(w) > 12) / n if mid_words else 0
    # Uppercase mid-sentence (proxy for proper-noun density)
    all_chars        = re.sub(r'\s', '', text)
    n_chars          = len(all_chars) or 1
    # count uppercase letters not at position 0 of the string
    uppercase_mid    = sum(1 for c in text[1:] if c.isupper())
    uppercase_mid_ratio = uppercase_mid / n_chars

    # ── Punctuation ───────────────────────────────────────────────────────────
    comma_per_word      = text.count(',')  / n
    semicolon_per_word  = text.count(';')  / n
    colon_per_word      = text.count(':')  / n
    dash_per_word       = text.count('–')  / n          # em-dash
    digit_ratio         = sum(c.isdigit() for c in text) / n_chars
    ends_question       = float(text.rstrip().endswith('?'))
    ends_exclamation    = float(text.rstrip().endswith('!'))

    # ── Grammar ───────────────────────────────────────────────────────────────
    def ratio(word_set):
        return sum(1 for t in tokens if t in word_set) / n_tok

    function_word_ratio   = ratio(FUNCTION_WORDS)
    subjunctive_ratio     = ratio(SUBJUNCTIVE)
    passive_ratio         = ratio(PASSIVE)
    negation_ratio        = ratio(NEGATION)
    discourse_marker_ratio = ratio(DISCOURSE)
    hedging_ratio         = ratio(HEDGING)

    # ── Structure ─────────────────────────────────────────────────────────────
    syllable_counts       = [max(1, len(_VOWELS.findall(t))) for t in tokens if t]
    avg_syllables_per_word = np.mean(syllable_counts) if syllable_counts else 1.0
    # Clause density: subordinating conjunctions per word
    clause_markers        = {'dass', 'weil', 'obwohl', 'wenn', 'falls', 'da',
                             'damit', 'während', 'nachdem', 'bevor', 'sobald',
                             'sofern', 'soweit', 'indem', 'um', 'als', 'ob'}
    clause_density        = sum(1 for t in tokens if t in clause_markers) / n_tok

    return np.array([
        word_count, avg_word_len, long_word_ratio, type_token_ratio,
        umlaut_ratio, compound_ratio, uppercase_mid_ratio,
        comma_per_word, semicolon_per_word, colon_per_word,
        dash_per_word, digit_ratio, ends_question, ends_exclamation,
        function_word_ratio, subjunctive_ratio, passive_ratio,
        negation_ratio, discourse_marker_ratio, hedging_ratio,
        avg_syllables_per_word, clause_density,
    ], dtype=np.float32)


def extract_batch(texts: list[str], desc: str = '') -> np.ndarray:
    return np.vstack([extract_features(t) for t in tqdm(texts, desc=desc, unit='sent')])


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--nu',        type=float, default=0.05)
    parser.add_argument('--subsample', type=int,   default=100_000)
    parser.add_argument('--human_file', default=str(ROOT / 'data/processed/embeddings/human_meta.jsonl'))
    parser.add_argument('--ai_file',    default=str(ROOT / 'data/processed/ai/ai_sentences_all.jsonl'))
    args = parser.parse_args()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f'Features: {len(FEATURE_NAMES)}  —  {FEATURE_NAMES}\n')

    # ── Load human texts ──────────────────────────────────────────────────────
    print('[1/6] Loading human texts …')
    records   = [json.loads(l) for l in Path(args.human_file).read_text(encoding='utf-8').splitlines() if l.strip()]
    by_split  = {'train': [], 'val': [], 'test': []}
    for r in records:
        by_split[r['split']].append(r['text'])
    print(f'      train={len(by_split["train"]):,}  val={len(by_split["val"]):,}  test={len(by_split["test"]):,}')

    rng = np.random.default_rng(RANDOM_SEED)
    train_texts = by_split['train']
    if len(train_texts) > args.subsample:
        idx = rng.choice(len(train_texts), size=args.subsample, replace=False)
        train_texts = [train_texts[i] for i in sorted(idx)]

    # ── Extract features ──────────────────────────────────────────────────────
    print('\n[2/6] Extracting stylometric features …')
    X_train = extract_batch(train_texts,     'train')
    X_val   = extract_batch(by_split['val'], 'val  ')
    X_test  = extract_batch(by_split['test'],'test ')

    print(f'      Feature matrix shape: {X_train.shape}')

    # ── Scale + fit OC-SVM ────────────────────────────────────────────────────
    print('\n[3/6] Fitting StandardScaler …')
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    print(f'\n[4/6] Fitting OneClassSVM  (nu={args.nu}) …')
    t0    = time.time()
    ocsvm = OneClassSVM(kernel='rbf', nu=args.nu, gamma='scale')
    ocsvm.fit(X_train)
    print(f'      Done in {time.time()-t0:.1f}s  —  support vectors: {ocsvm.support_vectors_.shape[0]:,}')

    # ── Human evaluation ──────────────────────────────────────────────────────
    print('\n[5/6] Evaluating on human val / test …')
    for name, X in [('train', X_train), ('val', X_val), ('test', X_test)]:
        fpr = (ocsvm.predict(X) == -1).mean()
        print(f'      {name:<8} FPR={fpr:.2%}  score_mean={ocsvm.decision_function(X).mean():.3f}')

    # ── AI evaluation ─────────────────────────────────────────────────────────
    print('\n[6/6] Evaluating on AI text + selecting threshold on val …')
    ai_recs       = [json.loads(l) for l in Path(args.ai_file).read_text(encoding='utf-8').splitlines() if l.strip()]
    ai_val_texts  = [r['text'] for r in ai_recs if r.get('split') == 'val']
    ai_test_texts = [r['text'] for r in ai_recs if r.get('split') == 'test']
    print(f'      AI val: {len(ai_val_texts):,}   AI test: {len(ai_test_texts):,}')

    X_ai_val  = scaler.transform(extract_batch(ai_val_texts,  'AI val '))
    X_ai_test = scaler.transform(extract_batch(ai_test_texts, 'AI test'))

    scores_val_human = ocsvm.decision_function(X_val)
    scores_val_ai    = ocsvm.decision_function(X_ai_val)
    scores_test      = ocsvm.decision_function(X_test)
    scores_ai        = ocsvm.decision_function(X_ai_test)

    # Val ROC — negate so higher score = more AI-like
    y_true_val  = np.concatenate([np.zeros(len(scores_val_human)), np.ones(len(scores_val_ai))])
    y_score_val = np.concatenate([-scores_val_human, -scores_val_ai])
    fpr_v, tpr_v, thr_v = roc_curve(y_true_val, y_score_val)

    # Criterion: lowest FPR while keeping val TPR >= 80%
    MIN_TPR = 0.80
    valid   = tpr_v >= MIN_TPR
    if valid.any():
        best_idx    = np.argmin(fpr_v[valid])
        opt_roc_thr = float(thr_v[valid][best_idx])
        val_fpr_opt = float(fpr_v[valid][best_idx])
        val_tpr_opt = float(tpr_v[valid][best_idx])
    else:
        best_idx    = int(np.argmax(tpr_v))
        opt_roc_thr = float(thr_v[best_idx])
        val_fpr_opt = float(fpr_v[best_idx])
        val_tpr_opt = float(tpr_v[best_idx])
    opt_dec_thr = -opt_roc_thr  # predict AI if decision_function <= this
    print(f'  Val threshold (TPR≥{MIN_TPR:.0%}): dec_fn≤{opt_dec_thr:.4f}'
          f'  →  FPR={val_fpr_opt:.2%}  TPR={val_tpr_opt:.2%}')

    # Test evaluation — default threshold (0)
    fpr_default = float((ocsvm.predict(X_test) == -1).mean())
    tpr_default = float((ocsvm.predict(X_ai_test) == -1).mean())

    # Test evaluation — val-tuned threshold
    preds_test_opt = (scores_test <= opt_dec_thr).astype(int)
    preds_ai_opt   = (scores_ai   <= opt_dec_thr).astype(int)
    fpr_human      = float(preds_test_opt.mean())
    tpr_ai         = float(preds_ai_opt.mean())

    y_true  = np.concatenate([np.zeros(len(scores_test)), np.ones(len(scores_ai))])
    y_score = np.concatenate([-scores_test, -scores_ai])
    auc     = roc_auc_score(y_true, y_score)
    fpr_roc, tpr_roc, _ = roc_curve(y_true, y_score)

    print(f'\n  AUC-ROC                    : {auc:.4f}')
    print(f'  Default threshold (0):')
    print(f'    FPR (human test)         : {fpr_default:.2%}')
    print(f'    TPR (AI detected)        : {tpr_default:.2%}')
    print(f'  Val-tuned threshold ({opt_dec_thr:.4f}):')
    print(f'    FPR (human test)         : {fpr_human:.2%}')
    print(f'    TPR (AI detected)        : {tpr_ai:.2%}')

    # Per-feature separation (mean difference normalised by pooled std)
    X_ai_raw   = extract_batch(ai_test_texts, '')
    X_test_raw = extract_batch(by_split['test'], '')
    separations = []
    for i, fname in enumerate(FEATURE_NAMES):
        h = X_test_raw[:, i]
        a = X_ai_raw[:, i]
        pooled_std = np.sqrt((h.std()**2 + a.std()**2) / 2) + 1e-9
        separations.append((fname, (h.mean() - a.mean()) / pooled_std,
                             h.mean(), a.mean()))

    separations.sort(key=lambda x: abs(x[1]), reverse=True)
    print('\n  Feature separation (Cohen\'s d, human − AI):')
    print(f'  {"Feature":<28} {"Cohen d":>8}  {"Human µ":>10}  {"AI µ":>10}')
    for fname, d, hm, am in separations:
        print(f'  {fname:<28} {d:>8.3f}  {hm:>10.4f}  {am:>10.4f}')

    # ── Save ──────────────────────────────────────────────────────────────────
    joblib.dump(scaler, MODEL_DIR / 'scaler.joblib')
    joblib.dump(ocsvm,  MODEL_DIR / 'ocsvm_model.joblib')
    (MODEL_DIR / 'eval_results.json').write_text(json.dumps({
        'auc_roc':              round(float(auc), 4),
        'opt_threshold':        round(float(opt_dec_thr), 6),
        'val_fpr_at_threshold': round(val_fpr_opt, 4),
        'val_tpr_at_threshold': round(val_tpr_opt, 4),
        'test_fpr_default':     round(float(fpr_default), 4),
        'test_tpr_default':     round(float(tpr_default), 4),
        'test_fpr_tuned':       round(float(fpr_human), 4),
        'test_tpr_tuned':       round(float(tpr_ai), 4),
        'n_human_test':         len(scores_test),
        'n_ai_val':             len(ai_val_texts),
        'n_ai_test':            len(ai_test_texts),
        'feature_names':  FEATURE_NAMES,
        'separations': [{'feature': f, 'cohen_d': round(float(d), 4),
                'human_mean': round(float(hm), 4), 'ai_mean': round(float(am), 4)}
               for f, d, hm, am in separations],
    }, indent=2), encoding='utf-8')
    (MODEL_DIR / 'threshold.json').write_text(
        json.dumps({'threshold': round(float(opt_dec_thr), 6),
                    'criterion': 'min_fpr_tpr>=0.80_val',
                    'convention': 'predict_ai_if_decision_function_le_threshold'}, indent=2),
        encoding='utf-8'
    )

    # ── Plots ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Score distributions + ROC
    lo, hi = min(scores_test.min(), scores_ai.min()), max(scores_test.max(), scores_ai.max())
    bins = np.linspace(lo, hi, 100)
    axes[0].hist(scores_test, bins=bins, density=True, alpha=0.6,
                 color='steelblue', label=f'Human test (n={len(scores_test):,})')
    axes[0].hist(scores_ai,   bins=bins, density=True, alpha=0.6,
                 color='tomato',    label=f'AI (n={len(scores_ai):,})')
    axes[0].axvline(0, color='grey',  linestyle='--', linewidth=1.0, label='default threshold = 0')
    axes[0].axvline(opt_dec_thr, color='red', linestyle='--', linewidth=1.2,
                    label=f'val-tuned = {opt_dec_thr:.3f}')
    axes[0].set_xlabel('Decision score')
    axes[0].set_ylabel('Density')
    axes[0].set_title(f'Score distributions\nFPR={fpr_human:.1%}  TPR={tpr_ai:.1%}  AUC={auc:.3f}')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(fpr_roc, tpr_roc, color='steelblue', linewidth=2,
                 label=f'Stylometric OC-SVM  (AUC={auc:.3f})')
    axes[1].plot([0, 1], [0, 1], color='grey', linestyle='--', linewidth=1)
    axes[1].scatter([fpr_default], [tpr_default], color='grey', s=80, zorder=5,
                    label=f'default  ({fpr_default:.1%} FPR, {tpr_default:.1%} TPR)')
    axes[1].scatter([fpr_human], [tpr_ai], color='red', s=80, zorder=6,
                    label=f'val-tuned  ({fpr_human:.1%} FPR, {tpr_ai:.1%} TPR)')
    axes[1].set_xlabel('FPR (human flagged as AI)')
    axes[1].set_ylabel('TPR (AI detected)')
    axes[1].set_title('ROC Curve')
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    plt.suptitle('OC-SVM · Stylometric features (22)', fontsize=11)
    plt.tight_layout()
    plt.savefig(str(MODEL_DIR / 'eval_scores.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # Feature separation bar chart
    names = [s[0] for s in separations]
    ds    = [s[1] for s in separations]
    colors = ['steelblue' if d > 0 else 'tomato' for d in ds]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(names[::-1], ds[::-1], color=colors[::-1], alpha=0.8)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel("Cohen's d  (positive = human scores higher)")
    ax.set_title('Per-feature separation: human test vs AI')
    ax.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    plt.savefig(str(MODEL_DIR / 'feature_separation.png'), dpi=150, bbox_inches='tight')
    plt.close()

    print(f'\n  Models : {MODEL_DIR}/')
    print(f'  Plot   : {MODEL_DIR}/eval_scores.png')
    print(f'  Separation chart: {MODEL_DIR}/feature_separation.png')


if __name__ == '__main__':
    main()
