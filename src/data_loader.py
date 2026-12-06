"""Load raw NASA C-MAPSS FD001 files."""
import pandas as pd

from . import config as C


def _read(path):
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. See data/README.md for where to get the C-MAPSS FD001 files."
        )
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.dropna(axis=1, how="all")  # some copies have trailing whitespace columns
    df.columns = C.RAW_COLUMNS
    return df


def load_train() -> pd.DataFrame:
    """Run-to-failure training engines (100 engines)."""
    return _read(C.TRAIN_RAW)


def load_test() -> pd.DataFrame:
    """Test engines: histories truncated before failure."""
    return _read(C.TEST_RAW)


def load_test_rul() -> pd.Series:
    """True RUL at the last observed cycle of each test engine, indexed by unit id (1..100)."""
    s = pd.read_csv(C.RUL_RAW, sep=r"\s+", header=None).iloc[:, 0]
    s.index = range(1, len(s) + 1)
    s.name = "final_rul"
    return s
