from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, Any

import gc
import re
import unicodedata

import pandas as pd

# Torch is optional so that I/O utilities can run without GPU/torch installed.
try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore


_RX_SPACES = re.compile(r"\s+")


# Defines the project structure and folders
@dataclass(frozen=True)
class ProjectPaths:
    """Basic project paths derived from a script file."""
    script_dir: Path
    project_root: Path
    data_raw: Path
    data_processed: Path
    results_dir: Path

    @staticmethod
    def from_file(file: str | Path) -> "ProjectPaths":
        script_dir = Path(file).resolve().parent
        if (script_dir / "data").exists() and (script_dir / "src").exists():
            project_root = script_dir
        else:
            project_root = script_dir.parent
        return ProjectPaths(
            script_dir=script_dir,
            project_root=project_root,
            data_raw=project_root / "data" / "raw",
            data_processed=project_root / "data" / "processed",
            results_dir=project_root / "results",
        )


def ensure_dir(*paths: str | Path) -> None:
    """Create directories if they do not exist."""
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def get_device() -> str:
    """Return 'cuda', 'mps', or 'cpu' depending on available hardware."""
    if torch is None:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def clean_text(
    text: Any,
    *,
    normalize_form: str = "NFKC",
    remove_brackets: bool = False,
    remove_quotes_symbols: bool = False,
) -> str:
    """
    Normalize and clean text strings.

    Parameters
    ----------
    normalize_form : Unicode normalization form (NFKC is a good default)
    remove_brackets : remove text inside brackets like [comments]
    remove_quotes_symbols : remove decorative quote symbols often found in corpora
    """
    if not isinstance(text, str):
        return ""

    s = unicodedata.normalize(normalize_form, text)

    if remove_brackets:
        s = re.sub(r"\[.*?\]", "", s)

    if remove_quotes_symbols:
        s = re.sub(r'[«»""“”…*_]', "", s)

    s = _RX_SPACES.sub(" ", s).strip()

    return s


def clear_memory(verbose: bool = True) -> None:
    """Free Python memory and torch caches when available."""
    gc.collect()

    if torch is not None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            torch.mps.empty_cache()

    if verbose:
        print("Memory cleared.")


def compute_mt_metrics(
    preds: Sequence[str],
    refs: Sequence[str],
    *,
    bleu_metric: Any,
    chrf_metric: Any,
    ter_metric: Any,
    beta1: int = 1,
    beta3: int = 3,
) -> dict[str, float]:

    preds_clean = [str(x) if pd.notna(x) else "" for x in preds]
    refs_clean = [[str(x) if pd.notna(x) else ""] for x in refs]

    return {
        "BLEU": round(
            bleu_metric.compute(
                predictions=preds_clean,
                references=refs_clean
            )["score"],
            2,
        ),
        "TER": round(
            ter_metric.compute(
                predictions=preds_clean,
                references=refs_clean,
            )["score"],
            2,
        ),
        "chrF1": round(
            chrf_metric.compute(
                predictions=preds_clean,
                references=refs_clean,
                beta=beta1,
            )["score"],
            2,
        ),
        "chrF3": round(
            chrf_metric.compute(
                predictions=preds_clean,
                references=refs_clean,
                beta=beta3,
            )["score"],
            2,
        ),
    }


def detect_parallel_columns(df: pd.DataFrame) -> tuple[str, str]:
    """Return the Portuguese and Tupi columns used by the project datasets."""
    col_pt = (
        "pt_moderno_clean" if "pt_moderno_clean" in df.columns
        else "modern_source_text" if "modern_source_text" in df.columns
        else "source_text" if "source_text" in df.columns
        else df.columns[0]
    )

    col_tupi = (
        "tupi_clean" if "tupi_clean" in df.columns
        else "target_text" if "target_text" in df.columns
        else df.columns[1]
    )

    return col_pt, col_tupi


def has_model_weights(model_dir: str | Path) -> bool:
    """Check whether a Hugging Face seq2seq model directory has weight files."""
    p = Path(model_dir)
    return any(
        (p / filename).exists()
        for filename in (
            "model.safetensors",
            "pytorch_model.bin",
            "tf_model.h5",
            "flax_model.msgpack",
        )
    )


def read_tabular(path: str | Path, *, encoding: str = "utf-8") -> pd.DataFrame:
    """
    Read CSV or Excel files with simple fallback.

    - CSV: tries ',' first and then ';'
    - Excel: supports .xls / .xlsx
    """

    p = Path(path)

    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")

    ext = p.suffix.lower()

    if ext in {".xls", ".xlsx"}:
        return pd.read_excel(p)

    if ext == ".csv":
        try:
            return pd.read_csv(p, sep=None, engine="python", encoding=encoding)
        except Exception:
            try:
                return pd.read_csv(p, sep=";", encoding=encoding)
            except Exception:
                return pd.read_csv(p, encoding=encoding)

    raise ValueError(f"Unsupported file format: {ext} ({p})")


def _parallel_key(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.normalize("NFKC")
        .str.replace(_RX_SPACES, " ", regex=True)
        .str.strip()
        .str.casefold()
    )


def normalize_parallel_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Keep a clean two-column parallel corpus with duplicate pairs removed."""
    if df.shape[1] < 2:
        raise ValueError("Parallel corpus must have at least two columns.")

    df = df.copy()
    df = df.rename(columns={df.columns[0]: "source_text", df.columns[1]: "target_text"})
    df = df[["source_text", "target_text"]].dropna(subset=["source_text", "target_text"])

    df["source_text"] = df["source_text"].apply(
        lambda x: clean_text(x, remove_brackets=True, remove_quotes_symbols=True)
    )
    df["target_text"] = df["target_text"].apply(
        lambda x: clean_text(x, remove_brackets=True, remove_quotes_symbols=True)
    )

    df = df[(df["source_text"].str.len() > 0) & (df["target_text"].str.len() > 0)]
    df["_source_key"] = _parallel_key(df["source_text"])
    df["_target_key"] = _parallel_key(df["target_text"])
    df = df.drop_duplicates(subset=["_source_key", "_target_key"], keep="first")
    df = df.drop(columns=["_source_key", "_target_key"]).reset_index(drop=True)

    return df


def normalize_technical_parallel_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply only technical text normalization to the Portuguese side."""
    if df.shape[1] < 2:
        raise ValueError("Parallel corpus must have at least two columns.")

    df = df.copy()
    df = df.rename(columns={df.columns[0]: "source_text", df.columns[1]: "target_text"})
    df = df[["source_text", "target_text"]].dropna(subset=["source_text", "target_text"])

    df["source_text"] = df["source_text"].apply(lambda x: clean_text(x, normalize_form="NFKC"))
    df["target_text"] = df["target_text"].apply(lambda x: clean_text(x, normalize_form="NFKC"))
    df = df[(df["source_text"].str.len() > 0) & (df["target_text"].str.len() > 0)]
    df["_source_key"] = _parallel_key(df["source_text"])
    df["_target_key"] = _parallel_key(df["target_text"])
    df = df.drop_duplicates(subset=["_source_key", "_target_key"], keep="first")
    df = df.drop(columns=["_source_key", "_target_key"]).reset_index(drop=True)

    return df


def split_parallel_dataframe(
    df: pd.DataFrame,
    *,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> dict[str, pd.DataFrame]:
    """Create deterministic train/validation/test splits from one dataframe."""
    if not 0 < train_ratio < 1 or not 0 < val_ratio < 1:
        raise ValueError("train_ratio and val_ratio must be between 0 and 1.")
    if train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio + val_ratio must leave room for test data.")

    shuffled = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    n = len(shuffled)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    return {
        "train": shuffled.iloc[:train_end].reset_index(drop=True),
        "val": shuffled.iloc[train_end:val_end].reset_index(drop=True),
        "test": shuffled.iloc[val_end:].reset_index(drop=True),
    }


def prepare_normalized_archaic_corpus(paths: ProjectPaths, *, force: bool = False) -> Path:
    """Create the normalized archaic corpus used by train/validation/test splits."""
    output_path = paths.data_raw / "tupiantigo_portugues_normalizado.csv"
    if output_path.exists() and not force:
        return output_path

    candidates = [
        paths.project_root / "data" / "tupi_portugues_original_limpo.csv",
        paths.data_raw / "Cópia de portugues-guarani-tupi antigo.xlsx",
    ]
    input_path = next((p for p in candidates if p.exists()), candidates[0])
    raw_df = read_tabular(input_path)
    normalized_df = normalize_technical_parallel_dataframe(raw_df)
    ensure_dir(output_path.parent)
    normalized_df.to_csv(output_path, index=False, encoding="utf-8")

    return output_path


def _select_largest_existing_tabular(candidates: Sequence[Path]) -> Path:
    existing = [path for path in candidates if path.exists()]
    if not existing:
        return candidates[0]

    best_path = existing[0]
    best_rows = -1
    for path in existing:
        try:
            rows = len(read_tabular(path))
        except Exception:
            rows = -1
        if rows > best_rows:
            best_rows = rows
            best_path = path
    return best_path


def prepare_parallel_splits(
    paths: ProjectPaths,
    *,
    seed: int = 42,
    force: bool = False,
) -> dict[str, dict[str, int]]:
    """
    Build processed modern/archaic splits from canonical raw files.

    All splits are produced in one pass per corpus after deduplication, avoiding
    train/validation/test overlap.
    """
    modern_file = _select_largest_existing_tabular(
        [
            paths.data_raw / "tupiantigo_portugues_moderno.csv",
            paths.project_root / "data" / "tupi_portugues_moderno_limpo.csv",
            paths.project_root / "data" / "tupiantigo_portugues_moderno.csv",
        ]
    )
    archaic_file = prepare_normalized_archaic_corpus(paths, force=force)

    corpus_files = {
        "modern": modern_file,
        "archaic": archaic_file,
    }

    required_outputs = [
        paths.data_processed / f"{split}_{corpus}.csv"
        for corpus in corpus_files
        for split in ("train", "val", "test")
    ]

    if not force and all(path.exists() for path in required_outputs):
        return {
            corpus: {
                split: int(len(read_tabular(paths.data_processed / f"{split}_{corpus}.csv")))
                for split in ("train", "val", "test")
            }
            for corpus in corpus_files
        }

    ensure_dir(paths.data_processed)

    summary: dict[str, dict[str, int]] = {}
    for corpus, input_path in corpus_files.items():
        raw_df = read_tabular(input_path)
        clean_df = normalize_parallel_dataframe(raw_df)
        splits = split_parallel_dataframe(clean_df, seed=seed)

        summary[corpus] = {}
        for split, split_df in splits.items():
            out_path = paths.data_processed / f"{split}_{corpus}.csv"
            split_df.to_csv(out_path, index=False, encoding="utf-8")
            summary[corpus][split] = int(len(split_df))

    return summary
