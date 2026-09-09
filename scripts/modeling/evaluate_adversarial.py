"""
Adversarial-robustness evaluation of the frozen binary classifier.

Loads the already-trained models/binary/ pipeline (tfidf.joblib, svd.joblib,
scaler.joblib, best_model.joblib, threshold.json) with NO re-training, and
re-scores it against an adversarial AI set: reduced-temperature generations
(--temp 0.3) or prompt-based style-adapted generations (--adversarial), both
produced by scripts/data_sourcing/generate_ai_text_final.py. Reports AUC,
TPR, and FPR at both the default (0.5) and val-tuned thresholds, so results
are directly comparable to Table~threshold in the report.

The human side of the comparison reuses the frozen model's own test split
(data/processed/human/combined_sentences.jsonl, split=='test') so FPR is
directly comparable to the confirmed/expanded-corpus results.

Results accumulate in models/binary/adversarial_results.json, keyed by
--label, so multiple adversarial sets can be evaluated and compared without
overwriting each other.

Usage:
    python scripts/modeling/evaluate_adversarial.py \
        --ai_file data/processed/ai/ai_sentences_gemma3_political_lowtemp.jsonl \
        --label "reduced-temperature (tau=0.3)"

    python scripts/modeling/evaluate_adversarial.py \
        --ai_file data/processed/ai/ai_sentences_gemma3_political_adv.jsonl \
        --label "style-adapted prompt"
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

from train_binary import extract_batch  # reuse the exact stylometric feature extractor

ROOT       = Path(__file__).resolve().parents[2]
MODEL_DIR  = ROOT / 'models/binary'
HUMAN_FILE = ROOT / 'data/processed/human/combined_sentences.jsonl'


def load_jsonl_texts(path: Path, split: str | None = None) -> list[str]:
    texts = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if split is None or rec.get('split') == split:
            texts.append(rec['text'])
    return texts


def score(texts: list[str], tfidf, svd, scaler, model) -> np.ndarray:
    X_sty   = extract_batch(texts, desc='stylo')
    X_tfidf = svd.transform(tfidf.transform(texts))
    X       = np.hstack([X_sty, X_tfidf])
    X       = scaler.transform(X)
    return model.predict_proba(X)[:, 1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ai_file', required=True, help='Adversarial AI JSONL to evaluate')
    parser.add_argument('--label',   default=None, help='Human-readable label for this run')
    parser.add_argument('--ai_split', default=None,
                        help='Restrict --ai_file to this split (default: use every record in the file, '
                             'since adversarial sets are typically small standalone batches, not '
                             'pre-split train/val/test files)')
    parser.add_argument('--n_human', type=int, default=None,
                        help='Cap on human test sentences (default: use the full test split)')
    args = parser.parse_args()

    label = args.label or Path(args.ai_file).stem

    print(f'[1/4] Loading frozen classifier from {MODEL_DIR} …')
    tfidf     = joblib.load(MODEL_DIR / 'tfidf.joblib')
    svd       = joblib.load(MODEL_DIR / 'svd.joblib')
    scaler    = joblib.load(MODEL_DIR / 'scaler.joblib')
    model     = joblib.load(MODEL_DIR / 'best_model.joblib')
    threshold = json.loads((MODEL_DIR / 'threshold.json').read_text())['threshold']
    print(f'      Val-tuned threshold: {threshold:.4f}')

    print(f'[2/4] Loading human test split from {HUMAN_FILE.name} …')
    human_texts = load_jsonl_texts(HUMAN_FILE, split='test')
    if args.n_human is not None:
        human_texts = human_texts[:args.n_human]
    print(f'      {len(human_texts):,} human test sentences')

    print(f'[3/4] Loading adversarial AI set: {args.ai_file} …')
    ai_texts = load_jsonl_texts(Path(args.ai_file), split=args.ai_split)
    print(f'      {len(ai_texts):,} AI sentences ({label})')

    print('[4/4] Scoring …')
    p_human = score(human_texts, tfidf, svd, scaler, model)
    p_ai    = score(ai_texts,    tfidf, svd, scaler, model)

    y_true = np.concatenate([np.zeros(len(p_human)), np.ones(len(p_ai))])
    p_all  = np.concatenate([p_human, p_ai])
    auc    = float(roc_auc_score(y_true, p_all))

    def fpr_tpr(thresh: float) -> tuple[float, float]:
        fpr = float((p_human >= thresh).mean())
        tpr = float((p_ai    >= thresh).mean())
        return fpr, tpr

    fpr_def, tpr_def = fpr_tpr(0.5)
    fpr_val, tpr_val = fpr_tpr(threshold)

    print(f'\n  Adversarial set          : {label}')
    print(f'  AUC-ROC                  : {auc:.4f}')
    print(f'  Default threshold (0.5)  : FPR={fpr_def:.2%}  TPR={tpr_def:.2%}')
    print(f'  Val-tuned threshold ({threshold:.4f}): FPR={fpr_val:.2%}  TPR={tpr_val:.2%}')

    out_path = MODEL_DIR / 'adversarial_results.json'
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    results[label] = {
        'ai_file':   str(args.ai_file),
        'n_human':   len(human_texts),
        'n_ai':      len(ai_texts),
        'auc':       auc,
        'default':   {'threshold': 0.5, 'fpr': fpr_def, 'tpr': tpr_def},
        'val_tuned': {'threshold': threshold, 'fpr': fpr_val, 'tpr': tpr_val},
    }
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f'\n  Results (all labels so far) written to {out_path}')


if __name__ == '__main__':
    main()
