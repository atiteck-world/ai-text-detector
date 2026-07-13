"""
One-Class SVM on character n-gram TF-IDF features.

Training pipeline (human text only — fully reproducible):
  raw text  →  TF-IDF char 2-5 grams  →  TruncatedSVD  →  StandardScaler  →  OneClassSVM

Evaluation uses the saved AI sentences (label=1, split=test).

Writes:
  models/chargram/tfidf_vectorizer.joblib
  models/chargram/svd_transformer.joblib
  models/chargram/scaler.joblib
  models/chargram/ocsvm_model.joblib
  models/chargram/train_results.json
  models/chargram/eval_results.json
  models/chargram/eval_scores.png

Usage:
    python scripts/modeling/train_chargram_ocsvm.py [--nu 0.05] [--svd_dims 300]
                                                    [--max_features 50000] [--subsample 100000]
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT      = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / 'models/chargram'

RANDOM_SEED = 42


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--nu',           type=float, default=0.05)
    parser.add_argument('--svd_dims',     type=int,   default=300)
    parser.add_argument('--max_features', type=int,   default=50_000)
    parser.add_argument('--subsample',    type=int,   default=100_000)
    parser.add_argument('--human_file',   default=str(ROOT / 'data/processed/embeddings/human_meta.jsonl'))
    parser.add_argument('--ai_file',      default=str(ROOT / 'data/processed/ai/ai_sentences_all.jsonl'))
    args = parser.parse_args()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load human texts ──────────────────────────────────────────────────────
    print('[1/7] Loading human texts …')
    records = [json.loads(l) for l in Path(args.human_file).read_text(encoding='utf-8').splitlines() if l.strip()]

    by_split: dict[str, list[str]] = {'train': [], 'val': [], 'test': []}
    for r in records:
        by_split[r['split']].append(r['text'])

    print(f'      train={len(by_split["train"]):,}  val={len(by_split["val"]):,}  test={len(by_split["test"]):,}')

    # ── Subsample train ───────────────────────────────────────────────────────
    rng = np.random.default_rng(RANDOM_SEED)
    train_texts = by_split['train']
    if len(train_texts) > args.subsample:
        idx = rng.choice(len(train_texts), size=args.subsample, replace=False)
        train_texts = [train_texts[i] for i in sorted(idx)]
        print(f'\n[2/7] Subsampled train: {len(train_texts):,}')
    else:
        print(f'\n[2/7] Using full train: {len(train_texts):,}')

    # ── Fit TF-IDF ────────────────────────────────────────────────────────────
    print(f'\n[3/7] Fitting TF-IDF  (char_wb n-grams 2-5, max_features={args.max_features:,}) …')
    t0 = time.time()
    vectorizer = TfidfVectorizer(
        analyzer='char_wb',       # word-boundary-padded char n-grams
        ngram_range=(2, 5),
        max_features=args.max_features,
        sublinear_tf=True,        # log(1+tf) — compresses high-frequency terms
        min_df=5,                 # ignore n-grams appearing in fewer than 5 docs
    )
    X_train_sparse = vectorizer.fit_transform(train_texts)
    print(f'      Done in {time.time()-t0:.1f}s  —  vocab size: {len(vectorizer.vocabulary_):,}')
    print(f'      Matrix shape: {X_train_sparse.shape}  nnz: {X_train_sparse.nnz:,}')

    # ── Fit TruncatedSVD ──────────────────────────────────────────────────────
    print(f'\n[4/7] Fitting TruncatedSVD  (n_components={args.svd_dims}) …')
    t0 = time.time()
    svd = TruncatedSVD(n_components=args.svd_dims, random_state=RANDOM_SEED)
    X_train_svd = svd.fit_transform(X_train_sparse)
    var_retained = svd.explained_variance_ratio_.sum()
    print(f'      Done in {time.time()-t0:.1f}s  —  variance retained: {var_retained:.1%}')

    # ── Fit StandardScaler ────────────────────────────────────────────────────
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_svd)

    # ── Fit OneClassSVM ───────────────────────────────────────────────────────
    print(f'\n[5/7] Fitting OneClassSVM  (nu={args.nu}, kernel=rbf, gamma=scale) …')
    t0 = time.time()
    ocsvm = OneClassSVM(kernel='rbf', nu=args.nu, gamma='scale')
    ocsvm.fit(X_train)
    print(f'      Done in {time.time()-t0:.1f}s  —  support vectors: {ocsvm.support_vectors_.shape[0]:,}')

    # ── Evaluate on human val/test ────────────────────────────────────────────
    print('\n[6/7] Evaluating on human val / test …')

    def transform(texts: list[str]) -> np.ndarray:
        return scaler.transform(svd.transform(vectorizer.transform(texts)))

    X_val  = transform(by_split['val'])
    X_test = transform(by_split['test'])

    def metrics(X: np.ndarray, name: str) -> dict:
        preds  = ocsvm.predict(X)
        scores = ocsvm.decision_function(X)
        fpr    = (preds == -1).mean()
        return {'split': name, 'n': len(X), 'fpr': round(float(fpr), 4),
                'score_mean': round(float(scores.mean()), 4),
                'score_std':  round(float(scores.std()),  4)}

    human_results = [metrics(X_train, 'train_subsample'),
                     metrics(X_val,   'val'),
                     metrics(X_test,  'test')]

    print(f'\n  {"Split":<20} {"N":>8}  {"FPR":>7}  {"Score mean":>12}')
    for r in human_results:
        print(f'  {r["split"]:<20} {r["n"]:>8,}  {r["fpr"]:>7.2%}  {r["score_mean"]:>12.4f}')

    # ── Evaluate on AI text + threshold selection ─────────────────────────────
    print('\n[7/7] Evaluating on AI text + selecting threshold on val …')
    ai_recs      = [json.loads(l) for l in Path(args.ai_file).read_text(encoding='utf-8').splitlines() if l.strip()]
    ai_val_texts  = [r['text'] for r in ai_recs if r.get('split') == 'val']
    ai_test_texts = [r['text'] for r in ai_recs if r.get('split') == 'test']
    print(f'      AI val: {len(ai_val_texts):,}   AI test: {len(ai_test_texts):,}')

    X_ai_val  = transform(ai_val_texts)
    X_ai_test = transform(ai_test_texts)

    scores_val_human = ocsvm.decision_function(X_val)
    scores_val_ai    = ocsvm.decision_function(X_ai_val)
    scores_test      = ocsvm.decision_function(X_test)
    scores_ai        = ocsvm.decision_function(X_ai_test)

    # ROC on val (negate so higher score = more AI-like)
    y_true_val  = np.concatenate([np.zeros(len(scores_val_human)), np.ones(len(scores_val_ai))])
    y_score_val = np.concatenate([-scores_val_human, -scores_val_ai])
    fpr_v, tpr_v, thr_v = roc_curve(y_true_val, y_score_val)

    # Criterion: lowest FPR while keeping val TPR >= 80%
    MIN_TPR = 0.80
    valid   = tpr_v >= MIN_TPR
    if valid.any():
        best_idx      = np.argmin(fpr_v[valid])
        opt_roc_thr   = float(thr_v[valid][best_idx])
        val_fpr_opt   = float(fpr_v[valid][best_idx])
        val_tpr_opt   = float(tpr_v[valid][best_idx])
    else:
        best_idx      = int(np.argmax(tpr_v))
        opt_roc_thr   = float(thr_v[best_idx])
        val_fpr_opt   = float(fpr_v[best_idx])
        val_tpr_opt   = float(tpr_v[best_idx])
    opt_dec_thr = -opt_roc_thr  # threshold on decision_function (predict AI if score <= this)
    print(f'  Val threshold (TPR≥{MIN_TPR:.0%}): dec_fn≤{opt_dec_thr:.4f}'
          f'  →  FPR={val_fpr_opt:.2%}  TPR={val_tpr_opt:.2%}')

    # Test evaluation — default threshold (0)
    preds_ai_default   = ocsvm.predict(X_ai_test)   # -1 = outlier = AI
    tpr_default        = float((preds_ai_default == -1).mean())
    fpr_default        = float((ocsvm.predict(X_test) == -1).mean())

    # Test evaluation — val-tuned threshold
    preds_test_opt = (scores_test <= opt_dec_thr).astype(int)   # 1 = AI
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
    print(f'\n  Score means  —  human test: {scores_test.mean():.3f}  AI: {scores_ai.mean():.3f}')

    # ── Save artifacts ────────────────────────────────────────────────────────
    joblib.dump(vectorizer, MODEL_DIR / 'tfidf_vectorizer.joblib')
    joblib.dump(svd,        MODEL_DIR / 'svd_transformer.joblib')
    joblib.dump(scaler,     MODEL_DIR / 'scaler.joblib')
    joblib.dump(ocsvm,      MODEL_DIR / 'ocsvm_model.joblib')

    eval_results = {
        'features': 'char_wb_tfidf',
        'ngram_range': [2, 5],
        'max_features': args.max_features,
        'svd_dims': args.svd_dims,
        'variance_retained': round(float(var_retained), 4),
        'nu': args.nu,
        'auc_roc': round(float(auc), 4),
        'opt_threshold': round(float(opt_dec_thr), 6),
        'val_fpr_at_threshold': round(val_fpr_opt, 4),
        'val_tpr_at_threshold': round(val_tpr_opt, 4),
        'test_fpr_default': round(float(fpr_default), 4),
        'test_tpr_default': round(float(tpr_default), 4),
        'test_fpr_tuned': round(float(fpr_human), 4),
        'test_tpr_tuned': round(float(tpr_ai), 4),
        'n_human_test': len(scores_test),
        'n_ai_val': len(ai_val_texts),
        'n_ai_test': len(ai_test_texts),
        'score_human': {'mean': round(float(scores_test.mean()), 4),
                        'std':  round(float(scores_test.std()),  4)},
        'score_ai':    {'mean': round(float(scores_ai.mean()),   4),
                        'std':  round(float(scores_ai.std()),    4)},
        'human_splits': human_results,
    }
    (MODEL_DIR / 'eval_results.json').write_text(json.dumps(eval_results, indent=2), encoding='utf-8')
    (MODEL_DIR / 'threshold.json').write_text(
        json.dumps({'threshold': round(float(opt_dec_thr), 6),
                    'criterion': 'min_fpr_tpr>=0.80_val',
                    'convention': 'predict_ai_if_decision_function_le_threshold'}, indent=2),
        encoding='utf-8'
    )

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    lo   = min(scores_test.min(), scores_ai.min())
    hi   = max(scores_test.max(), scores_ai.max())
    bins = np.linspace(lo, hi, 120)

    ax1.hist(scores_test, bins=bins, density=True, alpha=0.6,
             color='steelblue', label=f'Human test (n={len(scores_test):,})')
    ax1.hist(scores_ai,   bins=bins, density=True, alpha=0.6,
             color='tomato',    label=f'AI (n={len(scores_ai):,})')
    ax1.axvline(0, color='grey',  linestyle='--', linewidth=1.0, label='default threshold = 0')
    ax1.axvline(opt_dec_thr, color='red', linestyle='--', linewidth=1.2,
                label=f'val-tuned = {opt_dec_thr:.3f}')
    ax1.set_xlabel('Decision score  (higher = more human-like)')
    ax1.set_ylabel('Density')
    ax1.set_title(f'Score distributions\nFPR={fpr_human:.1%}  TPR={tpr_ai:.1%}  AUC={auc:.3f}')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(fpr_roc, tpr_roc, color='steelblue', linewidth=2,
             label=f'Char n-gram OC-SVM  (AUC = {auc:.3f})')
    ax2.plot([0, 1], [0, 1], color='grey', linestyle='--', linewidth=1)
    ax2.scatter([fpr_human], [tpr_ai], color='red', s=80, zorder=5,
                label=f'threshold=0  ({fpr_human:.1%} FPR, {tpr_ai:.1%} TPR)')
    ax2.set_xlabel('False positive rate (human flagged as AI)')
    ax2.set_ylabel('True positive rate (AI correctly detected)')
    ax2.set_title('ROC Curve — char n-gram features')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.suptitle(f'OC-SVM · char_wb TF-IDF (2-5) · SVD {args.svd_dims}d · nu={args.nu}',
                 fontsize=11)
    plt.tight_layout()
    plot_path = MODEL_DIR / 'eval_scores.png'
    plt.savefig(str(plot_path), dpi=150, bbox_inches='tight')
    plt.close()

    print(f'\n  Models : {MODEL_DIR}/')
    print(f'  Results: {MODEL_DIR / "eval_results.json"}')
    print(f'  Plot   : {plot_path}')


if __name__ == '__main__':
    main()
