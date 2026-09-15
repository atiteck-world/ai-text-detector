# German AI Text Detector — Politics & History Domain

M.Sc. project (Prof. Ralf C. Staudemeyer). Detects AI-generated German text in the political and historical domains using stylometric and character n-gram features, with both supervised (binary) and one-class (OC-SVM) approaches.

---

## Results

| Model | AUC-ROC | Default FPR / TPR | Val-tuned FPR / TPR |
|---|---|---|---|
| Binary — Logistic Regression | **0.9639** | 8.40% / 89.02% | 2.97% / 80.07% |
| Char n-gram OC-SVM | 0.509 (100k) / 0.509 (300k) | see `models/chargram/eval_results.json` | — |
| Stylometric OC-SVM | 0.414 (100k) / 0.412 (300k) | see `models/stylometric/eval_results.json` | — |
| Embedding OC-SVM (gbert) | 0.483 (100k) / 0.481 (300k) | see `models/ocsvm_results.json` | — |

All three OC-SVM variants fail at or below chance level, and stay there across a 3× increase in training scale (100k→300k) — confirming the failure is structural (a consequence of few-shot, human-grounded AI generation), not a data-scarcity artifact. The binary classifier is the only system that works, and it plateaus rather than improves with more data (was 0.9655 at 320k:320k, essentially flat at 0.9639 at 500k:500k) — the 122-dim feature representation, not corpus size, is now the binding constraint.

**Adversarial robustness** (binary classifier, frozen, vs. Qwen2.5-generated political text): reduced-temperature generation (τ=0.3) is not an effective attack (AUC 0.807 vs. an 0.816 baseline — statistically indistinguishable). A single added prompt instruction directing the model toward shorter words, fewer compounds, and a simpler register collapses AUC to **0.521** and cuts val-tuned TPR from 34.67% to **8.53%** — a severe, essentially free evasion strategy. See `models/binary/adversarial_results.json` and `scripts/modeling/evaluate_adversarial.py`.

Threshold selection criterion: **minimise FPR subject to val TPR ≥ 80%**, applied to the validation set only. Test set evaluated once after thresholds are fixed.

---

## Data

| Source | Domain | Sentences |
|---|---|---|
| Bundestag plenary protocols (pp14–pp19) | Politics | 3,123,613 |
| German Wikipedia — history categories | History | 2,500,006 |
| AI-generated — gemma3:4b (eTeach Thuringia) | Both | 599,999 |
| AI-generated — qwen2.5:7b (Ollama) | Both | 23,999 |
| AI-generated — mistral:7b-instruct (Ollama) | Both | 5,045 |
| AI-generated — llama3.1:8b (Ollama) | Both | 16,999 |

**Human pool: 5,623,619. AI pool: 646,042. Combined: 6,269,661** — exceeds the project's 5M-sentence target.

AI text uses four LLMs to avoid single-model artefacts biasing the detector: gemma3:4b is the dominant generator (93% of the AI pool), with qwen2.5, mistral, and llama3.1 as smaller supplementary batches. A per-generator evaluation (`evaluate_disaggregated.py`) shows this imbalance matters: the binary classifier catches gemma3-generated text at 91.0% TPR but the three supplementary generators at only 35.1–69.3% — it is currently closer to a gemma3-specific detector than a fully generator-agnostic one.

Training draws from this pool rather than using it directly: the binary classifier trains on 500,000:500,000 (human:AI), and each OC-SVM variant subsamples to 100,000 (primary config) or 300,000 (scale ablation) human sentences, always evaluated against the full available validation/test splits. Two earlier corpus snapshots are preserved on disk for reproducibility rather than overwritten:
- `data/processed/human/combined_sentences_800k_confirmed.jsonl` — the original 400K human sample (3 of 6 Bundestag periods)
- `data/processed/ai/ai_sentences_all_400k_confirmed.jsonl` — the original 400K AI sample

Data files are not tracked in git (~5.5 GB total). The scraping and generation scripts reproduce them; see [Run sequence](#run-sequence) below, or run the whole pipeline in one shot with `scripts/run_pipeline.sh`.

---

## Project structure

```
scripts/
  run_pipeline.sh                 # end-to-end reproducibility script (all stages below, in order)
  data_sourcing/
    bundestag_scraper.py          # canonical Bundestag XML scraper
    scrape_wikipedia_history.py   # BFS Wikipedia history scraper
    generate_ai_text_final.py     # AI text generation (eTeach / Ollama)
                                   #   --temp, --adversarial (style-countering prompt clause)
  preprocessing/
    combine_human_sources.py      # stratified human sample (all 6 Bundestag periods + Wikipedia)
    combine_ai_sources.py         # merges per-model AI files, re-splits 80/10/10, cross-corpus dedup
    assign_splits_combined.py     # 80/10/10 split assignment for the combined human sample
    assign_splits_wikipedia.py    # split assignment for the raw Wikipedia file
    extract_embeddings.py         # gbert-base mean-pool embeddings (--train_sample to subsample)
    reduce_dimensions.py          # PCA on embeddings
  modeling/
    train_binary.py               # stylometric + char n-gram → LR/SVC/RF (--n_human/--n_ai caps)
    train_chargram_ocsvm.py       # char n-gram TF-IDF + SVD → OC-SVM (--subsample)
    train_stylometric_ocsvm.py    # 22 stylometric features → OC-SVM (--subsample)
    train_ocsvm.py                # gbert + PCA embeddings → OC-SVM (--subsample, --pca)
    evaluate_disaggregated.py     # per-domain and per-generator breakdown
    evaluate_adversarial.py       # scores the frozen binary classifier on an adversarial AI file
    error_analysis.py             # binary vs OC-SVM disagreement examples
    evaluate.py                   # general evaluation utilities

models/
  binary/         # best_model.joblib, tfidf.joblib, svd.joblib, scaler.joblib, threshold.json,
                  # eval_results.json, disaggregated_results.json, adversarial_results.json
  chargram/       # tfidf_vectorizer.joblib, svd_transformer.joblib, scaler.joblib,
                  # ocsvm_model.joblib, threshold.json, eval_results.json
  stylometric/    # scaler.joblib, ocsvm_model.joblib, threshold.json, eval_results.json
  ocsvm_model.joblib / scaler.joblib   # gbert embedding OC-SVM (models/ root)

data/             # not tracked — see scripts/data_sourcing/ and scripts/preprocessing/ to reproduce
requirements.txt
```

---

## Run sequence

The full sequence below is codified in **`scripts/run_pipeline.sh`** — run it directly for an end-to-end reproduction (every stage is resumable/idempotent, so re-running after an interruption is always safe), or follow the individual commands to run stages by hand.

```bash
./scripts/run_pipeline.sh                 # primary pipeline
./scripts/run_pipeline.sh --full-ablation  # + reruns the OC-SVMs at 300k (scale ablation)
```

### 1 — Scrape human text

```bash
# Bundestag (requires downloaded XML files in data/raw/bundestag/)
python scripts/data_sourcing/bundestag_scraper.py --periods 14 15 16 17 18 19

# German Wikipedia — history categories
python scripts/data_sourcing/scrape_wikipedia_history.py --target 2500006 --depth 5
```

### 2 — Generate AI text

Four models: gemma3:4b as the primary generator (via eTeach), plus qwen2.5, mistral, and llama3.1 as smaller supplementary batches (via local Ollama).

```bash
python scripts/data_sourcing/generate_ai_text_final.py \
    --backend eteach --model gemma3:4b --domain political --target 300000 \
    --output ai_sentences_gemma3_political.jsonl
python scripts/data_sourcing/generate_ai_text_final.py \
    --backend eteach --model gemma3:4b --domain historical --target 300000 \
    --output ai_sentences_gemma3_historical.jsonl

python scripts/data_sourcing/generate_ai_text_final.py \
    --backend ollama --model qwen2.5:7b --domain political --target 12000 \
    --output ai_sentences_qwen2.5.jsonl
python scripts/data_sourcing/generate_ai_text_final.py \
    --backend ollama --model qwen2.5:7b --domain historical --target 12000 \
    --output ai_sentences_qwen_historical.jsonl
python scripts/data_sourcing/generate_ai_text_final.py \
    --backend ollama --model mistral:7b-instruct --domain political --target 5045 \
    --output ai_sentences_mistral.jsonl
python scripts/data_sourcing/generate_ai_text_final.py \
    --backend ollama --model llama3.1:8b --domain political --target 10000 \
    --output ai_sentences_llama3.1.jsonl
python scripts/data_sourcing/generate_ai_text_final.py \
    --backend ollama --model llama3.1:8b --domain historical --target 7000 \
    --output ai_sentences_llama3.1_historical.jsonl
```

Add `--temp 0.3` for reduced-temperature generation, or `--adversarial` for a style-countering prompt clause (both used for the adversarial-robustness evaluation, not the main training corpus).

On CPU, expect ~870 sentences/hour for local Ollama generation (benchmarked, not a rough guess) — plan accordingly, or use eTeach/a hosted backend where available.

### 3 — Combine and preprocess

```bash
python scripts/preprocessing/combine_human_sources.py --target 1000000
python scripts/preprocessing/assign_splits_combined.py
python scripts/preprocessing/combine_ai_sources.py
python scripts/preprocessing/extract_embeddings.py --train_sample 300000   # ~3-4h on CPU
python scripts/preprocessing/reduce_dimensions.py --n_components 100
```

`extract_embeddings.py` needs `combined_sentences.jsonl` to already have splits assigned — run `assign_splits_combined.py` first. `reduce_dimensions.py` defaults to 128 components, **not** 100 — pass `--n_components 100` explicitly to match `train_ocsvm.py`'s default `--pca 100`, or the two will silently mismatch.

### 4 — Train models

```bash
python scripts/modeling/train_ocsvm.py --subsample 100000
python scripts/modeling/train_chargram_ocsvm.py --subsample 100000
python scripts/modeling/train_stylometric_ocsvm.py --subsample 100000
python scripts/modeling/train_binary.py --n_human 500000 --n_ai 500000
```

`train_binary.py`'s joint TF-IDF+SVD fit is memory-heavy — the full available pool (≈1.3M combined training documents) OOM-killed at 12.7GB RSS on a 14GB-RAM machine. Cap `--n_human`/`--n_ai` if you hit the same wall; 500k:500k is the tested-safe configuration used for the reported results. OC-SVM training is O(n²)–O(n³) in `--subsample` — 100k is the practical default; 300k (the scale-ablation config) takes roughly an order of magnitude longer for the char n-gram variant specifically.

### 5 — Evaluate

```bash
python scripts/modeling/evaluate_disaggregated.py
python scripts/modeling/error_analysis.py --n_examples 3
```

---

## Features

**Stylometric (22 features):** word count, avg word length, long-word ratio, type-token ratio, umlaut ratio, compound ratio, uppercase-mid ratio, punctuation rates (comma, semicolon, colon, dash), digit ratio, question/exclamation endings, function-word ratio, subjunctive ratio, passive ratio, negation ratio, discourse-marker ratio, hedging ratio, avg syllables per word, clause density.

**Char n-gram:** character-level TF-IDF (2–5 grams, 50 K features for OC-SVM / 30 K for the binary classifier) + TruncatedSVD (300 dims for OC-SVM / 100 dims for the binary classifier).

**Embeddings:** deepset/gbert-base mean-pool (768 dim) → PCA (100 dim).

Binary classifier combines stylometric + char n-gram → 122-dim feature vector → Logistic Regression (best of LR/SVC/RF, selected on validation AUC).

---

## Installation

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Requires Python 3.10+. GPU optional but strongly recommended for `extract_embeddings.py` and `train_ocsvm.py` — all reported results in this project were produced on CPU only, and CPU timing is documented throughout this README and in `scripts/run_pipeline.sh` where it materially affects planning.
