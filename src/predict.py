from __future__ import annotations

import argparse
from pathlib import Path

import evaluate
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .eval_stats import aggregate_seed_metrics
from .utils import (
    ProjectPaths,
    clear_memory,
    compute_mt_metrics,
    detect_parallel_columns,
    get_device,
    has_model_weights,
    read_tabular,
)

DEVICE = get_device()
LANG_PT = "por_Latn"
LANG_TUPI_PROXY = "grn_Latn"
DIRECTION_CHOICES = ["pt_to_tupi", "tupi_to_pt"]


def normalize_direction(direction: str) -> str:
    value = direction.strip().lower().replace("-", "_")
    if value not in DIRECTION_CHOICES:
        raise ValueError(f"Unsupported direction: {direction}")
    return value


def model_run_dir(paths: ProjectPaths, *, dataset: str, direction: str, seed: int) -> Path:
    return (
        paths.results_dir
        / "models"
        / "finetuned"
        / direction
        / dataset
        / f"seed{seed}"
    )


def _seed_list(seed: int, seeds: list[int] | None) -> list[int]:
    if seeds:
        unique = []
        seen = set()
        for s in seeds:
            if s not in seen:
                seen.add(s)
                unique.append(s)
        return unique
    return [seed]


def _dataset_paths(paths: ProjectPaths, eval_dataset: str) -> dict[str, Path]:
    all_paths = {
        "archaic": paths.data_processed / "test_archaic.csv",
        "modern": paths.data_processed / "test_modern.csv",
    }
    if eval_dataset == "all":
        return all_paths
    return {eval_dataset: all_paths[eval_dataset]}


def _prediction_file(
    out_dir: Path,
    *,
    direction: str,
    dataset: str,
    model_version: str,
    seed: int,
) -> Path:
    return out_dir / f"finetuned_{direction}_{dataset}_seed{seed}_train_{model_version}.csv"


def translate_list(
    texts: list[str],
    *,
    src_lang: str,
    tgt_lang: str,
    model: AutoModelForSeq2SeqLM,
    tokenizer: AutoTokenizer,
    batch_size: int,
    max_length: int,
) -> list[str]:
    model.eval()
    tokenizer.src_lang = src_lang
    predictions: list[str] = []

    for i in tqdm(range(0, len(texts), batch_size), desc=f"Fine-tuned {src_lang}->{tgt_lang}"):
        batch = texts[i : i + batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(DEVICE)

        bos_id = tokenizer.convert_tokens_to_ids(tgt_lang)
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                forced_bos_token_id=bos_id,
                max_length=max_length,
            )

        predictions.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))

    return predictions


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned NLLB models by direction and seed.")
    parser.add_argument("--model-version", choices=["modern", "archaic"], default="modern")
    parser.add_argument("--direction", choices=DIRECTION_CHOICES, default="pt_to_tupi")
    parser.add_argument("--eval-dataset", choices=["all", "modern", "archaic"], default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    return parser.parse_args(argv)


def main(
    model_version: str = "modern",
    direction: str = "pt_to_tupi",
    eval_dataset: str = "all",
    seed: int = 42,
    seeds: list[int] | None = None,
    batch_size: int = 16,
    max_length: int = 128,
    bootstrap_samples: int = 2000,
):
    direction = normalize_direction(direction)
    run_seeds = _seed_list(seed, seeds)

    paths = ProjectPaths.from_file(__file__)
    out_predictions = paths.results_dir / "predictions" / "finetuned"
    out_metrics = paths.results_dir / "metrics" / "finetuned"
    out_predictions.mkdir(parents=True, exist_ok=True)
    out_metrics.mkdir(parents=True, exist_ok=True)

    if direction == "pt_to_tupi":
        src_lang, tgt_lang = LANG_PT, LANG_TUPI_PROXY
    else:
        src_lang, tgt_lang = LANG_TUPI_PROXY, LANG_PT

    bleu = evaluate.load("sacrebleu")
    chrf = evaluate.load("chrf")
    ter = evaluate.load("ter")
    dataset_paths = _dataset_paths(paths, eval_dataset)
    run_rows: list[dict[str, object]] = []

    for current_seed in run_seeds:
        model_final_dir = model_run_dir(
            paths,
            dataset=model_version,
            direction=direction,
            seed=current_seed,
        ) / "final"

        if not has_model_weights(model_final_dir):
            raise FileNotFoundError(
                "Missing fine-tuned model weights for "
                f"direction={direction}, train_dataset={model_version}, seed={current_seed}: {model_final_dir}"
            )

        tokenizer = AutoTokenizer.from_pretrained(model_final_dir)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_final_dir).to(DEVICE)

        for dataset_name, dataset_path in dataset_paths.items():
            if not dataset_path.exists():
                print(f"Skipping missing dataset: {dataset_path}")
                continue

            df = read_tabular(dataset_path)
            col_pt, col_tupi = detect_parallel_columns(df)
            if direction == "pt_to_tupi":
                source_col, target_col = col_pt, col_tupi
            else:
                source_col, target_col = col_tupi, col_pt

            predictions = translate_list(
                df[source_col].tolist(),
                src_lang=src_lang,
                tgt_lang=tgt_lang,
                model=model,
                tokenizer=tokenizer,
                batch_size=batch_size,
                max_length=max_length,
            )

            metrics = compute_mt_metrics(
                predictions,
                df[target_col].tolist(),
                bleu_metric=bleu,
                chrf_metric=chrf,
                ter_metric=ter,
            )

            pred_file = _prediction_file(
                out_predictions,
                direction=direction,
                dataset=dataset_name,
                model_version=model_version,
                seed=current_seed,
            )
            pd.DataFrame(
                {
                    "source": df[source_col],
                    "target": df[target_col],
                    "prediction": predictions,
                }
            ).to_csv(pred_file, index=False)

            run_rows.append(
                {
                    "ModelType": "finetuned",
                    "TrainDataset": model_version,
                    "Direction": direction,
                    "Dataset": dataset_name,
                    "Seed": current_seed,
                    "PredictionFile": str(pred_file),
                    **metrics,
                }
            )
            print(f"Saved predictions: {pred_file}")

        del model, tokenizer
        clear_memory(verbose=False)

    if not run_rows:
        print("No fine-tuned predictions generated.")
        return

    runs_df = pd.DataFrame(run_rows).sort_values(
        ["TrainDataset", "Direction", "Dataset", "Seed"]
    )
    run_file = out_metrics / f"finetuned_{direction}_train_{model_version}_runs.csv"
    runs_df.to_csv(run_file, index=False)

    aggregate_df = aggregate_seed_metrics(
        runs_df,
        group_cols=["ModelType", "TrainDataset", "Direction", "Dataset"],
        metric_cols=["BLEU", "TER", "chrF1", "chrF3"],
        bootstrap_samples=bootstrap_samples,
        ci=95.0,
        rng_seed=42,
    )
    aggregate_file = out_metrics / f"finetuned_{direction}_train_{model_version}_aggregate.csv"
    aggregate_df.to_csv(aggregate_file, index=False)

    print(f"Saved run metrics: {run_file}")
    print(f"Saved aggregate metrics: {aggregate_file}")
    clear_memory()


if __name__ == "__main__":
    cli_args = _parse_args()
    main(
        model_version=cli_args.model_version,
        direction=cli_args.direction,
        eval_dataset=cli_args.eval_dataset,
        seed=cli_args.seed,
        seeds=cli_args.seeds,
        batch_size=cli_args.batch_size,
        max_length=cli_args.max_length,
        bootstrap_samples=cli_args.bootstrap_samples,
    )
