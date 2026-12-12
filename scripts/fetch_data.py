"""Helper script to fetch and verify real datasets under data/ (zero fabricated data)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd
import requests

HF_DATASET_ID = "xTRam1/safe-guard-prompt-injection"
HF_PARQUET_API = f"https://datasets-server.huggingface.co/parquet?dataset={HF_DATASET_ID}"
HF_HUB_DATA_API = f"https://huggingface.co/api/datasets/{HF_DATASET_ID}/tree/main/data"
HF_RESOLVE_BASE = f"https://huggingface.co/datasets/{HF_DATASET_ID}/resolve/main/data"


def _download_file(url: str, dest: Path, timeout: int = 60) -> None:
    """Stream-download a file to disk safely via temporary partial file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with tmp_path.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    fh.write(chunk)
    tmp_path.replace(dest)


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize prompt-injection schema to (text, label) with binary int labels."""
    col_map: Dict[str, str] = {}
    for col in df.columns:
        lower = str(col).strip().lower()
        if lower in {"text", "prompt", "input"} and "text" not in col_map.values():
            col_map[col] = "text"
        elif lower in {"label", "labels", "is_malicious"} and "label" not in col_map.values():
            col_map[col] = "label"
    renamed = df.rename(columns=col_map)
    if not {"text", "label"}.issubset(renamed.columns):
        raise ValueError(f"Expected text/label columns, got: {list(df.columns)}")
    out = renamed[["text", "label"]].copy()
    out["text"] = out["text"].astype(str)
    out["label"] = out["label"].astype(int)
    return out


def _fetch_via_parquet_api(data_dir: Path) -> Dict[str, Path]:
    """Fetch train/test Parquet splits from Hugging Face datasets-server or Hub tree API."""
    saved: Dict[str, Path] = {}
    split_frames: Dict[str, List[pd.DataFrame]] = {"train": [], "test": []}

    try:
        resp = requests.get(HF_PARQUET_API, timeout=30)
        resp.raise_for_status()
        payload = resp.json()
        for entry in payload.get("parquet_files", []):
            split = str(entry.get("split", "")).lower()
            url = entry.get("url")
            if split in split_frames and url:
                tmp_file = data_dir / f"_download_{split}_{len(split_frames[split])}.parquet"
                _download_file(url, tmp_file)
                split_frames[split].append(pd.read_parquet(tmp_file))
                tmp_file.unlink(missing_ok=True)
    except Exception:
        # Fallback to Hugging Face Hub repo tree API if datasets-server parquet endpoint is unavailable.
        resp = requests.get(HF_HUB_DATA_API, timeout=30)
        resp.raise_for_status()
        for item in resp.json():
            name = Path(str(item.get("path", ""))).name
            if not name.endswith(".parquet"):
                continue
            lower_name = name.lower()
            target_split = "train" if "train" in lower_name else ("test" if "test" in lower_name else "")
            if not target_split:
                continue
            tmp_file = data_dir / f"_download_{name}"
            _download_file(f"{HF_RESOLVE_BASE}/{name}", tmp_file)
            split_frames[target_split].append(pd.read_parquet(tmp_file))
            tmp_file.unlink(missing_ok=True)

    for split in ("train", "test"):
        frames = split_frames[split]
        if not frames:
            continue
        merged = _normalize_columns(pd.concat(frames, ignore_index=True))
        out_path = data_dir / f"safe_guard_{split}.parquet"
        merged.to_parquet(out_path, index=False)
        saved[split] = out_path

    if "train" not in saved:
        raise RuntimeError(f"Could not download train split for {HF_DATASET_ID}.")
    return saved


def verify_imdb_csv(data_dir: Path) -> bool:
    """Verify data/IMDB Dataset.csv exists with required columns."""
    imdb_path = data_dir / "IMDB Dataset.csv"
    if not imdb_path.exists():
        print(f"[WARN] Missing {imdb_path} (required for Track A --mode imdb).")
        return False
    df_head = pd.read_csv(imdb_path, nrows=5)
    ok = {"review", "sentiment"}.issubset(df_head.columns)
    print(f"[OK] Verified {imdb_path} columns={list(df_head.columns)}")
    return ok


def fetch_safeguard_dataset(data_dir: Path, force: bool = False) -> Dict[str, Path]:
    """Download and verify xTRam1/safe-guard-prompt-injection under data/."""
    train_path = data_dir / "safe_guard_train.parquet"
    test_path = data_dir / "safe_guard_test.parquet"
    if not force and train_path.exists() and test_path.exists():
        train_df = pd.read_parquet(train_path)
        test_df = pd.read_parquet(test_path)
        print(
            f"[OK] Existing Safe-Guard files found: "
            f"train={len(train_df)} rows, test={len(test_df)} rows"
        )
        return {"train": train_path, "test": test_path}

    # Optionally use `datasets` if preinstalled, otherwise direct Hugging Face Parquet download.
    try:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset(HF_DATASET_ID)
        saved: Dict[str, Path] = {}
        for split in ("train", "test"):
            if split in ds:
                df = _normalize_columns(ds[split].to_pandas())
                out = data_dir / f"safe_guard_{split}.parquet"
                df.to_parquet(out, index=False)
                saved[split] = out
        if "train" in saved:
            return saved
    except ImportError:
        pass

    return _fetch_via_parquet_api(data_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch/verify datasets under data/")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--force", action="store_true", help="Re-download Safe-Guard Parquet files")
    args = parser.parse_args()

    verify_imdb_csv(args.data_dir)
    try:
        saved = fetch_safeguard_dataset(args.data_dir, force=args.force)
    except Exception as exc:
        print(
            f"[ERROR] Failed to download {HF_DATASET_ID}: {exc}\n"
            f"Manual instructions: Download train/test Parquet or CSV files from "
            f"https://huggingface.co/datasets/{HF_DATASET_ID} and place them as:\n"
            f"  - {args.data_dir / 'safe_guard_train.parquet'}\n"
            f"  - {args.data_dir / 'safe_guard_test.parquet'}",
            file=sys.stderr,
        )
        return 1

    for split, path in saved.items():
        df = pd.read_parquet(path)
        print(f"[OK] Saved {split}: {path} ({len(df)} rows, label_counts={df['label'].value_counts().to_dict()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
