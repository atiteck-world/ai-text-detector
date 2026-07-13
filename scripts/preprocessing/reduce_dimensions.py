"""
PCA dimensionality reduction on gbert-base embeddings.

Reads   data/processed/embeddings/human_embeddings.npy
        data/processed/embeddings/human_meta.jsonl
Writes  data/processed/embeddings/human_embeddings_pca{n}.npy  — reduced array
        data/processed/embeddings/pca_model.joblib              — fitted PCA
        data/processed/embeddings/pca_variance.png              — explained variance plot

PCA is fit ONLY on the training split to prevent data leakage.

Usage:
    python scripts/preprocessing/reduce_dimensions.py [--n_components 128]
    python scripts/preprocessing/reduce_dimensions.py --n_components 0.95  # variance threshold
"""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT      = Path(__file__).resolve().parents[2]
EMB_DIR   = ROOT / 'data/processed/embeddings'
EMB_FILE  = EMB_DIR / 'human_embeddings.npy'
META_FILE = EMB_DIR / 'human_meta.jsonl'


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--n_components', default=128,
        help='Number of PCA components (int) or explained variance threshold (float 0–1). Default: 128'
    )
    args = parser.parse_args()

    n_components = args.n_components
    try:
        n_components = int(n_components)
    except ValueError:
        n_components = float(n_components)

    # ── Load ──────────────────────────────────────────────────────────────────
    print(f'Loading embeddings from {EMB_FILE} …')
    embeddings = np.load(str(EMB_FILE))
    print(f'  Shape: {embeddings.shape}')

    splits = [json.loads(l)['split'] for l in META_FILE.read_text(encoding='utf-8').splitlines() if l.strip()]
    splits = np.array(splits)

    train_mask = splits == 'train'
    val_mask   = splits == 'val'
    test_mask  = splits == 'test'

    print(f'  train={train_mask.sum():,}  val={val_mask.sum():,}  test={test_mask.sum():,}')

    # ── Fit PCA on train only ─────────────────────────────────────────────────
    print(f'\nFitting PCA (n_components={n_components}) on training split …')
    pca = PCA(n_components=n_components, random_state=42)
    pca.fit(embeddings[train_mask])

    n_final = pca.n_components_
    var_explained = pca.explained_variance_ratio_.sum()
    print(f'  Components kept  : {n_final}')
    print(f'  Variance retained: {var_explained:.3%}')

    # ── Transform all splits ──────────────────────────────────────────────────
    print('\nTransforming all splits …')
    reduced = pca.transform(embeddings)
    print(f'  Reduced shape: {reduced.shape}')

    # ── Save outputs ──────────────────────────────────────────────────────────
    out_emb   = EMB_DIR / f'human_embeddings_pca{n_final}.npy'
    out_model = EMB_DIR / 'pca_model.joblib'
    out_plot  = EMB_DIR / 'pca_variance.png'

    np.save(str(out_emb), reduced.astype(np.float32))
    joblib.dump(pca, str(out_model))
    print(f'\n  Reduced embeddings : {out_emb}')
    print(f'  PCA model          : {out_model}')

    # ── Explained variance plot ───────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    cumvar = np.cumsum(pca.explained_variance_ratio_)
    axes[0].plot(np.arange(1, n_final + 1), cumvar, linewidth=1.5)
    axes[0].axhline(0.90, color='grey', linestyle='--', linewidth=0.8, label='90%')
    axes[0].axhline(0.95, color='grey', linestyle=':',  linewidth=0.8, label='95%')
    axes[0].axvline(n_final, color='steelblue', linestyle='--', linewidth=0.8,
                    label=f'{n_final} components ({var_explained:.1%})')
    axes[0].set_xlabel('Number of components')
    axes[0].set_ylabel('Cumulative explained variance')
    axes[0].set_title('Cumulative explained variance')
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].bar(np.arange(1, min(n_final, 50) + 1),
                pca.explained_variance_ratio_[:50],
                width=0.8, color='steelblue', alpha=0.7)
    axes[1].set_xlabel('Component')
    axes[1].set_ylabel('Explained variance ratio')
    axes[1].set_title('Per-component variance (first 50)')
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.suptitle(f'PCA on deepset/gbert-base embeddings  —  {n_final} components, {var_explained:.1%} variance',
                 fontsize=11)
    plt.tight_layout()
    plt.savefig(str(out_plot), dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Variance plot      : {out_plot}')

    # ── Summary ───────────────────────────────────────────────────────────────
    orig_mb    = embeddings.nbytes / 1e6
    reduced_mb = reduced.nbytes   / 1e6
    print(f'\nSize: {orig_mb:.0f} MB  →  {reduced_mb:.0f} MB  ({reduced_mb/orig_mb:.1%})')

    thresholds = {t: int(np.searchsorted(cumvar, t)) + 1 for t in (0.80, 0.90, 0.95, 0.99)}
    print('\nComponents needed for each variance threshold:')
    for t, k in thresholds.items():
        print(f'  {t:.0%}  →  {k} components')


if __name__ == '__main__':
    main()
