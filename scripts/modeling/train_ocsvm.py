"""
Train a One-Class SVM on gbert-base + PCA embeddings of human Bundestag text.

Reads   data/processed/embeddings/human_embeddings_pca{n}.npy
        data/processed/embeddings/human_meta.jsonl
Writes  models/ocsvm_model.joblib   — fitted OneClassSVM
        models/scaler.joblib        — fitted StandardScaler
        models/ocsvm_results.json   — metrics summary
        models/ocsvm_scores.png     — decision-score distributions

Only the training split is used for fitting (subsample of 100K for speed).
Evaluation on val and test splits reports the false-positive rate (FPR):
the fraction of genuine human sentences the model incorrectly flags as AI.
AI-text evaluation is deferred until AI samples are generated.

Usage:
    python scripts/modeling/train_ocsvm.py [--pca 100] [--nu 0.05] [--subsample 100000]
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from transformers import BertModel, BertTokenizer

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT      = Path(__file__).resolve().parents[2]
EMB_DIR   = ROOT / 'data/processed/embeddings'
META_FILE = EMB_DIR / 'human_meta.jsonl'
MODEL_DIR = ROOT / 'models'

RANDOM_SEED = 42


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pca',       type=int,   default=100,    help='PCA dimension suffix')
    parser.add_argument('--nu',        type=float, default=0.05,   help='OC-SVM nu (outlier fraction upper bound)')
    parser.add_argument('--gamma',     type=str,   default='scale', help='RBF kernel gamma')
    parser.add_argument('--subsample', type=int,   default=100_000, help='Max training samples')
    parser.add_argument('--ai_file',   default=str(ROOT / 'data/processed/ai/ai_sentences_all.jsonl'),
                        help='AI sentences JSONL (test split used for evaluation)')
    args = parser.parse_args()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load ──────────────────────────────────────────────────────────────────
    emb_file = EMB_DIR / f'human_embeddings_pca{args.pca}.npy'
    print(f'[1/6] Loading {emb_file.name} …')
    X = np.load(str(emb_file))
    print(f'      Shape: {X.shape}')

    splits = np.array([
        json.loads(l)['split']
        for l in META_FILE.read_text(encoding='utf-8').splitlines()
        if l.strip()
    ])

    train_idx = np.where(splits == 'train')[0]
    val_idx   = np.where(splits == 'val')[0]
    test_idx  = np.where(splits == 'test')[0]
    print(f'      train={len(train_idx):,}  val={len(val_idx):,}  test={len(test_idx):,}')

    # ── Subsample training set ────────────────────────────────────────────────
    rng = np.random.default_rng(RANDOM_SEED)
    if len(train_idx) > args.subsample:
        train_idx = rng.choice(train_idx, size=args.subsample, replace=False)
        train_idx.sort()
        print(f'\n[2/6] Subsampled training set: {len(train_idx):,} sentences')
    else:
        print(f'\n[2/6] Using full training set: {len(train_idx):,} sentences')

    X_train = X[train_idx]
    X_val   = X[val_idx]
    X_test  = X[test_idx]

    # ── Scale ─────────────────────────────────────────────────────────────────
    print('\n[3/6] Fitting StandardScaler on training subsample …')
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    # ── Train OC-SVM ──────────────────────────────────────────────────────────
    print(f'\n[4/6] Training OneClassSVM  (nu={args.nu}, kernel=rbf, gamma={args.gamma}) …')
    t0    = time.time()
    model = OneClassSVM(kernel='rbf', nu=args.nu, gamma=args.gamma)
    model.fit(X_train)
    elapsed = time.time() - t0
    print(f'      Done in {elapsed:.1f}s')
    print(f'      Support vectors: {model.support_vectors_.shape[0]:,}')

    # ── Evaluate ──────────────────────────────────────────────────────────────
    print('\n[5/6] Evaluating …')

    def evaluate(X: np.ndarray, name: str) -> dict:
        preds  = model.predict(X)          # +1 = inlier (human), -1 = outlier (AI-like)
        scores = model.decision_function(X) # higher = more human-like
        fpr    = (preds == -1).mean()
        return {
            'split':         name,
            'n':             len(X),
            'fpr':           round(float(fpr), 4),
            'score_mean':    round(float(scores.mean()), 4),
            'score_std':     round(float(scores.std()),  4),
            'score_min':     round(float(scores.min()),  4),
            'score_max':     round(float(scores.max()),  4),
        }

    results = {
        'nu':           args.nu,
        'gamma':        args.gamma,
        'pca_dims':     args.pca,
        'subsample':    args.subsample,
        'train_time_s': round(elapsed, 1),
        'n_support':    int(model.support_vectors_.shape[0]),
        'splits':       [
            evaluate(X_train, 'train_subsample'),
            evaluate(X_val,   'val'),
            evaluate(X_test,  'test'),
        ],
    }

    print(f'\n  {"Split":<20} {"N":>8}  {"FPR":>7}  {"Score mean":>12}  {"Score std":>10}')
    print(f'  {"-"*65}')
    for s in results['splits']:
        print(f'  {s["split"]:<20} {s["n"]:>8,}  {s["fpr"]:>7.2%}  {s["score_mean"]:>12.4f}  {s["score_std"]:>10.4f}')

    # ── AI evaluation ─────────────────────────────────────────────────────────
    print('\n[6/6] Evaluating on AI text + selecting threshold on val …')
    ai_recs       = [json.loads(l) for l in Path(args.ai_file).read_text(encoding='utf-8').splitlines() if l.strip()]
    ai_val_texts  = [r['text'] for r in ai_recs if r.get('split') == 'val']
    ai_test_texts = [r['text'] for r in ai_recs if r.get('split') == 'test']
    print(f'      AI val: {len(ai_val_texts):,}   AI test: {len(ai_test_texts):,}  — computing gbert embeddings …')

    device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = BertTokenizer.from_pretrained('deepset/gbert-base')
    encoder   = BertModel.from_pretrained('deepset/gbert-base').to(device).eval()

    def mean_pool(token_emb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).expand(token_emb.size()).float()
        return torch.sum(token_emb * m, dim=1) / torch.clamp(m.sum(dim=1), min=1e-9)

    def embed_texts(texts: list[str]) -> np.ndarray:
        vecs = []
        with torch.no_grad():
            for i in range(0, len(texts), 32):
                batch = texts[i:i + 32]
                enc   = tokenizer(batch, padding=True, truncation=True,
                                  max_length=128, return_tensors='pt').to(device)
                out   = encoder(**enc)
                vecs.extend(mean_pool(out.last_hidden_state, enc['attention_mask']).cpu().float().numpy())
        return np.array(vecs, dtype=np.float32)

    pca_model = joblib.load(str(EMB_DIR / 'pca_model.joblib'))

    print('      Embedding AI val …')
    X_ai_val  = scaler.transform(pca_model.transform(embed_texts(ai_val_texts))[:, :args.pca])
    print('      Embedding AI test …')
    X_ai_test = scaler.transform(pca_model.transform(embed_texts(ai_test_texts))[:, :args.pca])

    scores_val_human = model.decision_function(X_val)
    scores_val_ai    = model.decision_function(X_ai_val)
    scores_test      = model.decision_function(X_test)
    scores_ai        = model.decision_function(X_ai_test)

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
    fpr_default = float((model.predict(X_test) == -1).mean())
    tpr_default = float((model.predict(X_ai_test) == -1).mean())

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

    results['auc_roc']              = round(float(auc), 4)
    results['opt_threshold']        = round(float(opt_dec_thr), 6)
    results['val_fpr_at_threshold'] = round(val_fpr_opt, 4)
    results['val_tpr_at_threshold'] = round(val_tpr_opt, 4)
    results['test_fpr_default']     = round(fpr_default, 4)
    results['test_tpr_default']     = round(tpr_default, 4)
    results['test_fpr_tuned']       = round(fpr_human, 4)
    results['test_tpr_tuned']       = round(tpr_ai, 4)
    results['n_ai_val']             = len(ai_val_texts)
    results['n_ai_test']            = len(ai_test_texts)

    # ── Save model and results ────────────────────────────────────────────────
    model_path   = MODEL_DIR / 'ocsvm_model.joblib'
    scaler_path  = MODEL_DIR / 'scaler.joblib'
    results_path = MODEL_DIR / 'ocsvm_results.json'

    joblib.dump(model,  str(model_path))
    joblib.dump(scaler, str(scaler_path))
    results_path.write_text(json.dumps(results, indent=2), encoding='utf-8')
    (MODEL_DIR / 'threshold.json').write_text(
        json.dumps({'threshold': round(float(opt_dec_thr), 6),
                    'criterion': 'min_fpr_tpr>=0.80_val',
                    'convention': 'predict_ai_if_decision_function_le_threshold'}, indent=2),
        encoding='utf-8'
    )

    print(f'\n  Model   : {model_path}')
    print(f'  Scaler  : {scaler_path}')
    print(f'  Results : {results_path}')

    # ── Plots ─────────────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    lo   = min(scores_test.min(), scores_ai.min())
    hi   = max(scores_test.max(), scores_ai.max())
    bins = np.linspace(lo, hi, 100)
    ax1.hist(scores_test, bins=bins, density=True, alpha=0.6,
             color='steelblue', label=f'Human test (n={len(scores_test):,})')
    ax1.hist(scores_ai,   bins=bins, density=True, alpha=0.6,
             color='tomato',    label=f'AI test (n={len(scores_ai):,})')
    ax1.axvline(0, color='grey',  linestyle='--', linewidth=1.0, label='default threshold = 0')
    ax1.axvline(opt_dec_thr, color='red', linestyle='--', linewidth=1.2,
                label=f'val-tuned = {opt_dec_thr:.3f}')
    ax1.set_xlabel('Decision score  (> 0 = classified as human)')
    ax1.set_ylabel('Density')
    ax1.set_title(f'Score distributions\nFPR={fpr_human:.1%}  TPR={tpr_ai:.1%}  AUC={auc:.3f}')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(fpr_roc, tpr_roc, color='steelblue', linewidth=2,
             label=f'Embedding OC-SVM  (AUC={auc:.3f})')
    ax2.plot([0, 1], [0, 1], color='grey', linestyle='--', linewidth=1)
    ax2.scatter([fpr_default], [tpr_default], color='grey', s=80, zorder=5,
                label=f'default  ({fpr_default:.1%} FPR, {tpr_default:.1%} TPR)')
    ax2.scatter([fpr_human], [tpr_ai], color='red', s=80, zorder=6,
                label=f'val-tuned  ({fpr_human:.1%} FPR, {tpr_ai:.1%} TPR)')
    ax2.set_xlabel('False positive rate (human flagged as AI)')
    ax2.set_ylabel('True positive rate (AI correctly detected)')
    ax2.set_title('ROC Curve')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.suptitle(f'OC-SVM · gbert embeddings · PCA {args.pca}d · nu={args.nu}', fontsize=11)
    plt.tight_layout()

    plot_path = MODEL_DIR / 'ocsvm_scores.png'
    plt.savefig(str(plot_path), dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Plot    : {plot_path}')


if __name__ == '__main__':
    main()
