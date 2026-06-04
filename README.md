# Low-Resource MT: Portuguese ↔ Old Tupi (NLLB)

Repository for experiments in Portuguese/Old Tupi translation with a methodologically symmetric protocol.

## Scope
- Model family implemented: `NLLB-200` (`facebook/nllb-200-distilled-600M`)
- Directions supported:
1. `pt_to_tupi`
2. `tupi_to_pt`
- Comparison protocol:
1. Zero-shot and fine-tuned are always compared within the same direction.
2. Reports and plots never mix opposite directions.

## Project Structure
- `main.py`: pipeline orchestrator.
- `src/`
- `src/train.py`: fine-tuning.
- `src/zero_shot.py`: zero-shot evaluation with explicit direction.
- `src/predict.py`: fine-tuned inference/evaluation by direction and seed(s).
- `src/modernize_pt_corpus.py`: technical normalization + auditable modernization of the Portuguese side of the corpus.
- `src/plots.py`: final comparison plots (with 95% CI).
- `src/plots.ipynb`: notebook entrypoint that calls `src/plots.py`.
- `src/eval_stats.py`: aggregation across seeds (mean, std, bootstrap CI95).
- `src/update_pt_corpus_legacy.ipynb`: old notebook kept only as legacy reference.
- `data/processed`: train/val/test splits.
- `results/`
- `results/models/finetuned/{direction}/{train_dataset}/seed{seed}/final`
- `results/predictions/zeroshot`
- `results/predictions/finetuned`
- `results/metrics/zeroshot`
- `results/metrics/finetuned`
- `results/plots`

## Installation
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Corpus Modernization
The Portuguese side of the original corpus can be modernized with:
- separate technical normalization of the input text
- LLM-based modernization
- model-provided change taxonomy for each sentence
- raw prompt/response logging by batch
- fallback to the normalized original only for technical failures such as missing or empty model output

Input:
- `data/tupi_portugues_original_limpo.csv`

Outputs:
- `data/raw/tupiantigo_portugues_normalizado.csv`
- `data/raw/tupiantigo_portugues_normalizado_auditoria.csv`
- `data/raw/tupiantigo_portugues_moderno.csv`
- `data/raw/tupiantigo_portugues_moderno_auditoria.csv`
- `data/raw/tupiantigo_portugues_moderno_raw_batches.jsonl`

The normalized output is the source for the archaic splits (`data/processed/*_archaic.csv`). The full modernization output is the source for the modern splits (`data/processed/*_modern.csv`). After regenerating either corpus, rerun data preparation.

Normalize only, without API calls:
```bash
./venv/bin/python -m src.modernize_pt_corpus --mode normalize
```

Sample review without writing final CSVs:
```bash
export OPENAI_API_KEY="your_api_key_here"
./venv/bin/python -m src.modernize_pt_corpus --mode sample --sample-size 20
```

Full modernization:
```bash
export OPENAI_API_KEY="your_api_key_here"
./venv/bin/python -m src.modernize_pt_corpus --mode full
```

Useful optional parameters:
```bash
./venv/bin/python -m src.modernize_pt_corpus \
  --mode full \
  --batch-size 25 \
  --model gpt-5-mini
```

Modernization CLI arguments:
- `--mode {normalize,sample,full}`: `normalize` only writes the technically normalized corpus, `sample` runs modernization on a small sample without writing final CSVs, and `full` writes all modernization outputs.
- `--sample-size <int>`: number of rows used by `sample` mode.
- `--input-csv <path>`: source parallel corpus. Defaults to `data/tupi_portugues_original_limpo.csv`.
- `--normalized-csv <path>`: normalized corpus output. Defaults to `data/raw/tupiantigo_portugues_normalizado.csv`.
- `--normalization-audit-csv <path>`: technical normalization audit output. Defaults to `data/raw/tupiantigo_portugues_normalizado_auditoria.csv`.
- `--output-csv <path>`: final modernized corpus output. Defaults to `data/raw/tupiantigo_portugues_moderno.csv`.
- `--audit-csv <path>`: modernization audit output. Defaults to `data/raw/tupiantigo_portugues_moderno_auditoria.csv`.
- `--raw-batches-jsonl <path>`: raw prompt/response batch log. Defaults to `data/raw/tupiantigo_portugues_moderno_raw_batches.jsonl`.
- `--model <model>`: OpenAI model used for modernization. Defaults to `gpt-5-mini`.
- `--batch-size <int>`: number of corpus rows sent per model call. Defaults to `25`.
- `--temperature <float>`: model sampling temperature. Defaults to `0.0`.
- `--max-retries <int>`: retry limit for model calls and JSON parsing. Defaults to `6`.
- `--sleep-between-batches <float>`: pause between batches in seconds. Defaults to `0.2`.
- `--max-length-ratio <float>`: audit flag threshold for overly long outputs. Defaults to `1.8`.
- `--min-length-ratio <float>`: audit flag threshold for overly short outputs. Defaults to `0.55`.
- `--max-novel-token-ratio <float>`: audit flag threshold for high lexical novelty. Defaults to `0.65`.

## CLI Arguments (main.py)
- `--prepare-data`
- `--zero-shot`
- `--train`
- `--predict`
- `--allow-downloads`
- `--data-version {modern,archaic}`
- `--eval-dataset {all,modern,archaic}`
- `--direction {pt_to_tupi,tupi_to_pt}`
- `--seed <int>`
- `--seeds <int int ...>`
- `--bootstrap-samples <int>`
- `--force`

## Runbook

### 1) Data preparation
```bash
./venv/bin/python main.py --prepare-data --seed 42 --force
```

### 2) Fine-tuning PT -> Tupi
```bash
./venv/bin/python main.py --train --allow-downloads --data-version modern --direction pt_to_tupi --seed 42
```

### 3) Fine-tuning Tupi -> PT
```bash
./venv/bin/python main.py --train --allow-downloads --data-version modern --direction tupi_to_pt --seed 42
```

### 4) Zero-shot PT -> Tupi
```bash
./venv/bin/python main.py --zero-shot --allow-downloads --direction pt_to_tupi --eval-dataset all --seed 42
```

### 5) Zero-shot Tupi -> PT
```bash
./venv/bin/python main.py --zero-shot --allow-downloads --direction tupi_to_pt --eval-dataset all --seed 42
```

### 6) Fine-tuned inference/evaluation (single seed)
```bash
./venv/bin/python main.py --predict --allow-downloads --data-version modern --direction pt_to_tupi --eval-dataset all --seed 42
```

### 7) Evaluation with multiple seeds

Zero-shot:
```bash
./venv/bin/python main.py --zero-shot --allow-downloads --direction pt_to_tupi --eval-dataset all --seeds 42 123 456 789 999
```

Fine-tuned prediction:
```bash
./venv/bin/python main.py --predict --allow-downloads --data-version modern --direction pt_to_tupi --eval-dataset all --seeds 42 123 456 789 999
```

Training multiple seeds:
```bash
./venv/bin/python main.py --train --allow-downloads --data-version modern --direction pt_to_tupi --seeds 42 123 456 789 999
```

### 8) Plot generation
```bash
./venv/bin/python -m src.plots
```
Or run `src/plots.ipynb`.

## Output Convention
Predictions use explicit names with model type, direction, dataset, seed:
- `zeroshot_{direction}_{dataset}_seed{seed}.csv`
- `finetuned_{direction}_{dataset}_seed{seed}_train_{model_version}.csv`

Metrics are split into:
1. run-level files (`*_runs.csv`) with one row per seed/dataset.
2. aggregate files (`*_aggregate.csv`) with:
- mean
- std
- bootstrap CI95 (`CI95_Low`, `CI95_High`)

Reported MT metrics:
- `BLEU`
- `TER`
- `chrF1`
- `chrF3`

## Methodological Notes
- Zero-shot uses NLLB with `grn_Latn` as proxy target/source code for Tupi.
- Fine-tuned models are stored per `(direction, train_dataset, seed)`.
- For valid comparisons, always compare zero-shot vs fine-tuned under the same `direction` and `dataset`.
- `TER` is reported alongside BLEU and chrF. Lower TER is better.
- Archaic train/validation/test splits use the technically normalized Portuguese side, not the raw spreadsheet text.
- Modernization audit rows include `change_types`, `change_summary`, `preservation_notes`, model version, prompt hashes, and deterministic change metrics.
- Raw modernization prompts and raw model responses are logged by batch in JSONL for reproducibility.
