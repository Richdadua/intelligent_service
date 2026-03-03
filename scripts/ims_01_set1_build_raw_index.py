"""Build an index for IMS Set 1 raw txt files (paths, timestamps, shapes)."""

# %% Imports ----

from pathlib import Path
import pandas as pd
import numpy as np

# %% IDE params ----

pd.set_option("display.width", 200)           # ширина в символах
pd.set_option("display.max_columns", None)    # показувати всі колонки
pd.set_option("display.max_colwidth", 200)

# %% Config & paths ----

def _project_root() -> Path:
    return Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()

PROJECT_ROOT = _project_root()
DATA_RAW_DIR = PROJECT_ROOT / "00_data_raw"
DATA_HANDBOOKS_DIR = PROJECT_ROOT / "01_data_handbooks"
IMS_SET1_DIR = Path(DATA_RAW_DIR, "IMS", "ims_set1_raw")
FILE_INDEX_PATH = DATA_HANDBOOKS_DIR / "ims_set1_file_index.parquet"

# %% Build file index
def _load_shape(file_path: Path) -> tuple[int, int]:
    arr = np.loadtxt(file_path)
    if arr.ndim == 0:
        return 1, 1
    if arr.ndim == 1:
        return int(arr.shape[0]), 1
    return int(arr.shape[0]), int(arr.shape[1])


def build_index() -> pd.DataFrame:
    txt_files = sorted(p for p in IMS_SET1_DIR.iterdir() if p.is_file())
    if not txt_files:
        raise RuntimeError(f"No data files found in {IMS_SET1_DIR}")

    shapes = [_load_shape(path) for path in txt_files]
    shape_df = pd.DataFrame(shapes, columns=["n_rows", "n_cols"])

    files_df = (
        pd.DataFrame({"file_path": txt_files})
        .assign(
            file_path=lambda d: d["file_path"].map(str),              # <- ключове: рядки замість Path
            file_name=lambda d: d["file_path"].map(lambda p: Path(p).name),
            timestamp=lambda d: pd.to_datetime(
                d["file_name"].str.extract(
                    r"([0-9]{4}\.[0-9]{2}\.[0-9]{2}\.[0-9]{2}\.[0-9]{2}\.[0-9]{2})"
                )[0],
                format="%Y.%m.%d.%H.%M.%S",
                errors="coerce",
            ),
        )
        .join(shape_df)
        .sort_values(["timestamp", "file_name"])
        .reset_index(drop=True)
    )

    files_df.to_parquet(FILE_INDEX_PATH, index=False, engine="pyarrow")
    return files_df

# %% Quick sanity checks (optional manual run)
if __name__ == "__main__":
    build_index()
    reloaded_df = pd.read_parquet(FILE_INDEX_PATH)
    print(f"Total files: {len(reloaded_df)}")
    print("Unique (n_rows, n_cols) combinations:")
    print(reloaded_df[["n_rows", "n_cols"]].drop_duplicates().to_string(index=False))
    print("First few rows:")
    print(reloaded_df.head().to_string(index=False))

# %%