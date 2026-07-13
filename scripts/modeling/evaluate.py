"""
Evaluate the OC-SVM detector against AI-generated text.

Pipeline for AI text:
  raw sentences  →  gbert-base embeddings  →  PCA (saved)  →  Scaler (saved)  →  OC-SVM

Human test split is loaded from the pre-computed embeddings for comparison.

Outputs:
  models/eval_results.json   — TPR, FPR, AUC, threshold analysis
  models/eval_scores.png     — score distributions + ROC curve

Usage:
    python scripts/modeling/evaluate.py [--pca 100] [--batch_size 32]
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
from transformers import BertModel, BertTokenizer
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT      = Path(__file__).resolve().parents[2]
EMB_DIR   = ROOT / 'data/processed/embeddings'
AI_FILE   = ROOT / 'data/processed/ai/ai_sentences.jsonl'
MODEL_DIR = ROOT / 'models'

MODEL_NAME = 'deepset/gbert-base'


# ── Embedding ─────────────────────────────────────────────────────────────────

def embed(texts: list[str], tokenizer, model, device, batch_size: int, max_length: int = 128) -> np.ndarray:
    all_vecs = []
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc='Embedding', unit='batch'):
            batch = texts[i:i + batch_size]
            enc   = tokenizer(batch, padding=True, truncation=True,
                              max_length=max_length, return_tensors='pt').to(device)
            out   = model(**enc)
            mask  = enc['attention_mask'].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
            vecs  = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            all_vecs.append(vecs.cpu().float().numpy())
    return np.vstack(all_vecs)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pca',        type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=32)
    args = parser.parse_args()

    # ── Load AI sentences ─────────────────────────────────────────────────────
    print('[1/6] Loading AI sentences …')
    ai_records = [json.loads(l) for l in AI_FILE.read_text(encoding='utf-8').splitlines() if l.strip()]
    ai_texts   = [r['text'] for r in ai_records]
    print(f'      {len(ai_texts):,} AI sentences')

    # ── Embed AI text ─────────────────────────────────────────────────────────
    print(f'\n[2/6] Embedding with {MODEL_NAME} …')
    device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'      Device: {device}')
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    model     = BertModel.from_pretrained(MODEL_NAME).to(device).eval()

    t0 = time.time()
    X_ai_raw = embed(ai_texts, tokenizer, model, device, args.batch_size)
    print(f'      Done in {time.time()-t0:.1f}s  shape={X_ai_raw.shape}')

    # ── Apply saved PCA ───────────────────────────────────────────────────────
    print('\n[3/6] Applying PCA …')
    pca    = joblib.load(MODEL_DIR / 'pca_model.joblib'  if (MODEL_DIR / 'pca_model.joblib').exists()
                         else EMB_DIR / 'pca_model.joblib')
    X_ai_pca = pca.transform(X_ai_raw)
    print(f'      {X_ai_raw.shape[1]}  →  {X_ai_pca.shape[1]} dims')

    # ── Apply saved scaler ────────────────────────────────────────────────────
    print('\n[4/6] Applying StandardScaler …')
    scaler   = joblib.load(MODEL_DIR / 'scaler.joblib')
    X_ai     = scaler.transform(X_ai_pca)

    # ── Load human test embeddings ────────────────────────────────────────────
    print('\n[5/6] Loading human test embeddings …')
    emb_file   = EMB_DIR / f'human_embeddings_pca{args.pca}.npy'
    X_all      = np.load(str(emb_file))
    meta_splits = np.array([
        json.loads(l)['split']
        for l in (EMB_DIR / 'human_meta.jsonl').read_text(encoding='utf-8').splitlines()
        if l.strip()
    ])
    test_mask  = meta_splits == 'test'
    X_human_test = scaler.transform(X_all[test_mask])
    print(f'      Human test: {X_human_test.shape[0]:,}')

    # ── OC-SVM inference ──────────────────────────────────────────────────────
    print('\n[6/6] Running OC-SVM …')
    ocsvm = joblib.load(MODEL_DIR / 'ocsvm_model.joblib')

    scores_human = ocsvm.decision_function(X_human_test)
    scores_ai    = ocsvm.decision_function(X_ai)

    preds_human  = ocsvm.predict(X_human_test)   # +1 = human, -1 = AI-like
    preds_ai     = ocsvm.predict(X_ai)

    fpr_human = (preds_human == -1).mean()        # human wrongly flagged
    tpr_ai    = (preds_ai    == -1).mean()        # AI correctly flagged

    # ROC — label 1 = AI (positive class), scores negated so higher = more AI
    y_true  = np.concatenate([np.zeros(len(scores_human)), np.ones(len(scores_ai))])
    y_score = np.concatenate([-scores_human, -scores_ai])   # negate: higher → more AI
    auc     = roc_auc_score(y_true, y_score)
    fpr_roc, tpr_roc, thresholds_roc = roc_curve(y_true, y_score)

    print(f'\n  {"Metric":<30} {"Value":>10}')
    print(f'  {"-"*42}')
    print(f'  {"FPR (human test flagged as AI)":<30} {fpr_human:>10.2%}')
    print(f'  {"TPR (AI correctly flagged)":<30} {tpr_ai:>10.2%}')
    print(f'  {"AUC-ROC":<30} {auc:>10.4f}')
    print(f'\n  Score distributions (decision_function):')
    print(f'  {"":>4} {"mean":>8}  {"std":>8}  {"min":>8}  {"max":>8}')
    print(f'  {"Human test":>12} {scores_human.mean():>8.2f}  {scores_human.std():>8.2f}  {scores_human.min():>8.2f}  {scores_human.max():>8.2f}')
    print(f'  {"AI":>12} {scores_ai.mean():>8.2f}  {scores_ai.std():>8.2f}  {scores_ai.min():>8.2f}  {scores_ai.max():>8.2f}')

    # Threshold analysis — at what threshold does TPR reach 80/90/95%?
    print('\n  Threshold analysis (AI-detection trade-off):')
    print(f'  {"TPR target":<12} {"FPR cost":<12} {"threshold"}')
    for tpr_target in (0.70, 0.80, 0.90, 0.95):
        idx = np.searchsorted(tpr_roc, tpr_target)
        if idx < len(tpr_roc):
            print(f'  {tpr_target:<12.0%} {fpr_roc[idx]:<12.2%} {-thresholds_roc[idx]:.4f}')

    # ── Save results ──────────────────────────────────────────────────────────
    results = {
        'fpr_human_test':  round(float(fpr_human), 4),
        'tpr_ai':          round(float(tpr_ai), 4),
        'auc_roc':         round(float(auc), 4),
        'n_human_test':    int(X_human_test.shape[0]),
        'n_ai':            len(ai_texts),
        'score_human':     {'mean': round(float(scores_human.mean()), 4),
                            'std':  round(float(scores_human.std()),  4)},
        'score_ai':        {'mean': round(float(scores_ai.mean()),    4),
                            'std':  round(float(scores_ai.std()),     4)},
    }
    (MODEL_DIR / 'eval_results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')

    # ── Plots ──────────────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Score distributions
    lo = min(scores_human.min(), scores_ai.min())
    hi = max(scores_human.max(), scores_ai.max())
    bins = np.linspace(lo, hi, 120)

    ax1.hist(scores_human, bins=bins, density=True, alpha=0.6,
             color='steelblue', label=f'Human test (n={len(scores_human):,})')
    ax1.hist(scores_ai,    bins=bins, density=True, alpha=0.6,
             color='tomato',    label=f'AI (n={len(scores_ai):,})')
    ax1.axvline(0, color='black', linestyle='--', linewidth=1.2, label='threshold = 0')
    ax1.set_xlabel('Decision score  (higher = more human-like)')
    ax1.set_ylabel('Density')
    ax1.set_title(f'Score distributions\nFPR={fpr_human:.1%}  TPR={tpr_ai:.1%}  AUC={auc:.3f}')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # ROC curve
    ax2.plot(fpr_roc, tpr_roc, color='steelblue', linewidth=2,
             label=f'OC-SVM  (AUC = {auc:.3f})')
    ax2.plot([0, 1], [0, 1], color='grey', linestyle='--', linewidth=1)
    ax2.scatter([fpr_human], [tpr_ai], color='red', s=80, zorder=5,
                label=f'threshold=0  ({fpr_human:.1%} FPR, {tpr_ai:.1%} TPR)')
    ax2.set_xlabel('False positive rate (human flagged as AI)')
    ax2.set_ylabel('True positive rate (AI correctly detected)')
    ax2.set_title('ROC Curve')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.suptitle('OC-SVM AI text detector — evaluation', fontsize=12)
    plt.tight_layout()
    plot_path = MODEL_DIR / 'eval_scores.png'
    plt.savefig(str(plot_path), dpi=150, bbox_inches='tight')
    plt.close()

    print(f'\n  Results : {MODEL_DIR / "eval_results.json"}')
    print(f'  Plot    : {plot_path}')


if __name__ == '__main__':
    main()
