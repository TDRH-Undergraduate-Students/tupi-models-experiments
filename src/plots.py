from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRICS = ["BLEU", "TER", "chrF1", "chrF3"]


def _project_root() -> Path:
    here = Path(__file__).resolve()
    return here.parent.parent


def load_aggregate_metrics(root: Path) -> pd.DataFrame:
    metrics_root = root / "results" / "metrics"
    files = sorted(metrics_root.glob("**/*_aggregate.csv"))

    rows: list[pd.DataFrame] = []
    for path in files:
        df = pd.read_csv(path)
        if df.empty:
            continue

        if "ModelType" not in df.columns:
            continue
        if "Direction" not in df.columns or "Dataset" not in df.columns:
            continue

        if "TrainDataset" not in df.columns:
            df["TrainDataset"] = "-"

        df["SourceFile"] = str(path)
        rows.append(df)

    if not rows:
        return pd.DataFrame()

    out = pd.concat(rows, ignore_index=True)

    out["Direction"] = out["Direction"].astype(str).str.lower().str.replace("-", "_", regex=False)
    out["Dataset"] = out["Dataset"].astype(str).str.lower()
    out["Metric"] = out["Metric"].astype(str)

    out = out[out["Metric"].isin(METRICS)].copy()

    def label_model(row: pd.Series) -> str:
        if row["ModelType"] == "zeroshot":
            return "Zero-shot"
        return f"Fine-tuned ({row['TrainDataset']})"

    out["ModelLabel"] = out.apply(label_model, axis=1)
    return out


def save_comparison_plots(df: pd.DataFrame, root: Path) -> list[Path]:
    plots_dir = root / "results" / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []

    directions = sorted(df["Direction"].dropna().unique().tolist())
    for direction in directions:
        df_dir = df[df["Direction"] == direction].copy()
        if df_dir.empty:
            continue

        for metric in METRICS:
            df_metric = df_dir[df_dir["Metric"] == metric].copy()
            if df_metric.empty:
                continue

            datasets = sorted(df_metric["Dataset"].unique().tolist())
            model_labels = sorted(df_metric["ModelLabel"].unique().tolist())

            x = np.arange(len(datasets))
            width = 0.8 / max(len(model_labels), 1)

            fig, ax = plt.subplots(figsize=(10, 5.5))
            for idx, model_label in enumerate(model_labels):
                model_subset = df_metric[df_metric["ModelLabel"] == model_label]

                means = []
                err_low = []
                err_high = []
                for ds in datasets:
                    row = model_subset[model_subset["Dataset"] == ds]
                    if row.empty:
                        means.append(np.nan)
                        err_low.append(0.0)
                        err_high.append(0.0)
                        continue
                    mean = float(row.iloc[0]["Mean"])
                    low = float(row.iloc[0]["CI95_Low"])
                    high = float(row.iloc[0]["CI95_High"])
                    means.append(mean)
                    err_low.append(max(mean - low, 0.0))
                    err_high.append(max(high - mean, 0.0))

                pos = x + (idx - (len(model_labels) - 1) / 2) * width
                bars = ax.bar(pos, means, width=width, label=model_label)
                ax.errorbar(
                    pos,
                    means,
                    yerr=[err_low, err_high],
                    fmt="none",
                    ecolor="black",
                    elinewidth=1,
                    capsize=4,
                )
                for bar, value in zip(bars, means):
                    if np.isfinite(value):
                        ax.text(
                            bar.get_x() + bar.get_width() / 2,
                            bar.get_height(),
                            f"{value:.2f}",
                            ha="center",
                            va="bottom",
                            fontsize=9,
                        )

            ax.set_title(f"{metric} | direction={direction}")
            ylabel = f"{metric} (lower is better)" if metric == "TER" else metric
            ax.set_ylabel(ylabel)
            ax.set_xlabel("Dataset")
            ax.set_xticks(x)
            ax.set_xticklabels(datasets)
            ax.legend(title="Model")
            ax.grid(axis="y", alpha=0.2)

            fig.tight_layout()
            out_file = plots_dir / f"comparison_{direction}_{metric.lower()}.png"
            fig.savefig(out_file, dpi=300, bbox_inches="tight")
            plt.close(fig)
            saved.append(out_file)

    return saved


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate comparison plots from aggregate metrics.")
    parser.add_argument("--project-root", type=Path, default=None)
    return parser.parse_args(argv)


def main(project_root: Path | None = None) -> None:
    root = project_root.resolve() if project_root else _project_root()

    df = load_aggregate_metrics(root)
    if df.empty:
        raise FileNotFoundError(
            "No aggregate metrics found. Run zero-shot/predict first to generate *_aggregate.csv files."
        )

    metrics_out = root / "results" / "metrics" / "comparison_aggregate.csv"
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(metrics_out, index=False)

    saved = save_comparison_plots(df, root)
    print(f"Saved combined aggregate table: {metrics_out}")
    for path in saved:
        print(f"Saved plot: {path}")


if __name__ == "__main__":
    args = _parse_args()
    main(project_root=args.project_root)
