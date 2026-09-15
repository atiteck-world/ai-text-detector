
#
# End-to-end reproducibility pipeline for the German AI text detector project.
#
# Reproduces the exact corpus and model state reported in final_report.tex:
#   - Human pool: 3,123,613 Bundestag (pp14-19) + 2,500,006 Wikipedia = 5,623,619
#   - AI pool: 646,042 (Gemma-3 4B dominant + Qwen2.5/Mistral/LLaMA3.1 supplementary)
#   - Training: 500,000:500,000 (binary), 100,000 (OC-SVM variants, primary config)
#
#
# Usage:
#   ./scripts/run_pipeline.sh                 # primary pipeline (100k OC-SVM config)
#   ./scripts/run_pipeline.sh --full-ablation  # also reruns OC-SVMs at 300k
#    
#

set -euo pipefail
cd "$(dirname "$0")/.."

FULL_ABLATION=false
if [[ "${1:-}" == "--full-ablation" ]]; then
    FULL_ABLATION=true
fi

LOG="pipeline_run_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

stage() {
    echo ""
    echo "══════════════════════════════════════════════════════════════════"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1"
    echo "══════════════════════════════════════════════════════════════════"
}

stage "1/16 — Scrape Bundestag (periods 14-19)"
python scripts/data_sourcing/bundestag_scraper.py --periods 14 15 16 17 18 19

stage "2/16 — Scrape Wikipedia history (target 2,500,006, depth 5)"
python scripts/data_sourcing/scrape_wikipedia_history.py --target 2500006 --depth 5

stage "3/16 — Generate AI text: Gemma-3 4B (political, target 300,000)"
python scripts/data_sourcing/generate_ai_text_final.py \
    --backend eteach --model gemma3:4b --domain political \
    --target 300000 --output ai_sentences_gemma3_political.jsonl

stage "4/16 — Generate AI text: Gemma-3 4B (historical, target 300,000)"
python scripts/data_sourcing/generate_ai_text_final.py \
    --backend eteach --model gemma3:4b --domain historical \
    --target 300000 --output ai_sentences_gemma3_historical.jsonl

stage "5/16 — Generate AI text: Qwen2.5-7B (political, target 12,000)"
python scripts/data_sourcing/generate_ai_text_final.py \
    --backend ollama --model qwen2.5:7b --domain political \
    --target 12000 --output ai_sentences_qwen2.5.jsonl

stage "6/16 — Generate AI text: Qwen2.5-7B (historical, target 12,000)"
python scripts/data_sourcing/generate_ai_text_final.py \
    --backend ollama --model qwen2.5:7b --domain historical \
    --target 12000 --output ai_sentences_qwen_historical.jsonl

stage "7/16 — Generate AI text: Mistral 7B (political, target 5,045)"
python scripts/data_sourcing/generate_ai_text_final.py \
    --backend ollama --model mistral:7b-instruct --domain political \
    --target 5045 --output ai_sentences_mistral.jsonl

stage "8/16 — Generate AI text: LLaMA 3.1 8B (political, target 10,000)"
python scripts/data_sourcing/generate_ai_text_final.py \
    --backend ollama --model llama3.1:8b --domain political \
    --target 10000 --output ai_sentences_llama3.1.jsonl

stage "9/16 — Generate AI text: LLaMA 3.1 8B (historical, target 7,000)"
python scripts/data_sourcing/generate_ai_text_final.py \
    --backend ollama --model llama3.1:8b --domain historical \
    --target 7000 --output ai_sentences_llama3.1_historical.jsonl

stage "10/16 — Combine human sources (target 1,000,000, stratified across all 6 periods)"
python scripts/preprocessing/combine_human_sources.py --target 1000000

stage "11/16 — Assign 80/10/10 splits to combined human corpus"
python scripts/preprocessing/assign_splits_combined.py

stage "12/16 — Combine AI sources (re-split 80/10/10, cross-corpus dedup)"
python scripts/preprocessing/combine_ai_sources.py

stage "13/16 — Extract gbert embeddings (train_sample 300,000)"
python scripts/preprocessing/extract_embeddings.py --train_sample 300000

stage "14/16 — PCA reduction (100 components, matches the paper's final config)"
python scripts/preprocessing/reduce_dimensions.py --n_components 100

stage "15/16 — Train all four classifiers"
python scripts/modeling/train_ocsvm.py --subsample 100000
python scripts/modeling/train_chargram_ocsvm.py --subsample 100000
python scripts/modeling/train_stylometric_ocsvm.py --subsample 100000
python scripts/modeling/train_binary.py --n_human 500000 --n_ai 500000

if [[ "$FULL_ABLATION" == "true" ]]; then
    stage "15b/16 — Scale ablation: OC-SVMs at 300,000 (Section 4.5)"
    python scripts/modeling/train_ocsvm.py --subsample 300000
    python scripts/modeling/train_chargram_ocsvm.py --subsample 300000
    python scripts/modeling/train_stylometric_ocsvm.py --subsample 300000
    python scripts/modeling/train_ocsvm.py --subsample 100000
    python scripts/modeling/train_chargram_ocsvm.py --subsample 100000
    python scripts/modeling/train_stylometric_ocsvm.py --subsample 100000
fi

stage "16/16 — Evaluation: domain/generator breakdown + adversarial robustness"
python scripts/modeling/evaluate_disaggregated.py

# Adversarial baseline: held-out Qwen2.5 political test sentences already in
# ai_sentences_all.jsonl (never seen during training) — no generation needed.
python3 -c "
import json
recs = []
with open('data/processed/ai/ai_sentences_all.jsonl') as f:
    for line in f:
        r = json.loads(line)
        if r.get('domain')=='political' and r.get('source')=='ollama_qwen2_5_7b' and r.get('split')=='test':
            recs.append(r)
with open('data/processed/ai/ai_sentences_qwen_political_baseline.jsonl', 'w') as f:
    for r in recs:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
print(f'{len(recs)} baseline sentences written')
"
python scripts/modeling/evaluate_adversarial.py \
    --ai_file data/processed/ai/ai_sentences_qwen_political_baseline.jsonl \
    --label "baseline (tau=0.7), Qwen2.5"

python scripts/data_sourcing/generate_ai_text_final.py \
    --backend ollama --model qwen2.5:7b --domain political --temp 0.3 \
    --target 1500 --output ai_sentences_qwen_political_lowtemp.jsonl
python scripts/modeling/evaluate_adversarial.py \
    --ai_file data/processed/ai/ai_sentences_qwen_political_lowtemp.jsonl \
    --label "reduced-temperature (tau=0.3), Qwen2.5"

python scripts/data_sourcing/generate_ai_text_final.py \
    --backend ollama --model qwen2.5:7b --domain political --adversarial \
    --target 1500 --output ai_sentences_qwen_political_adv.jsonl
python scripts/modeling/evaluate_adversarial.py \
    --ai_file data/processed/ai/ai_sentences_qwen_political_adv.jsonl \
    --label "style-adapted prompt, Qwen2.5"

stage "Done. Log: $LOG"
