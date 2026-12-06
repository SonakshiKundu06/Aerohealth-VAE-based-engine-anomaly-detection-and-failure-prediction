import numpy as np
import pandas as pd

from src import config as C
from src import preprocessing as P


def _toy():
    rows = []
    for u, n in [(1, 5), (2, 7), (3, 4), (4, 6), (5, 8)]:
        for c in range(1, n + 1):
            rows.append({"unit": u, "cycle": c, "s_const": 1.0, "s_two": float(c % 2),
                         "s_good": c + u * 0.1, "s_neg": -c * 2.0 + (c % 3)})
    return pd.DataFrame(rows)


def test_rul_target_is_cycles_to_failure():
    df = P.add_rul(_toy())
    assert (df[df["cycle"] == df.groupby("unit")["cycle"].transform("max")]["RUL"] == 0).all()
    e = df[df["unit"] == 2]
    assert e["RUL"].tolist() == [6, 5, 4, 3, 2, 1, 0]


def test_test_rul_adds_final_rul():
    test = _toy()
    final = pd.Series({1: 10, 2: 20, 3: 30, 4: 40, 5: 50})
    out = P.add_test_rul(test, final)
    last = out.groupby("unit").tail(1)
    assert last.set_index("unit")["RUL"].to_dict() == final.to_dict()
    assert out[out["unit"] == 1]["RUL"].tolist() == [14, 13, 12, 11, 10]


def test_clean_sorts_and_drops_duplicates():
    df = pd.concat([_toy(), _toy().iloc[:3]]).sample(frac=1, random_state=0)
    out = P.clean(df)
    assert out.duplicated().sum() == 0
    assert out.equals(out.sort_values(["unit", "cycle"]).reset_index(drop=True))


def test_engine_split_has_no_overlap_and_is_reproducible():
    units = list(range(1, 101))
    tr, va = P.split_engines(units)
    assert not set(tr) & set(va)
    assert sorted(tr + va) == units
    assert len(va) == round(len(units) * C.VAL_FRACTION)
    assert P.split_engines(units) == (tr, va)


def test_select_sensors_drops_constant_and_near_constant(monkeypatch):
    monkeypatch.setattr(C, "ALL_SENSORS", ["s_const", "s_two", "s_good", "s_neg"])
    df = P.add_rul(_toy())
    selected, dropped, _ = P.select_sensors(df, k=2)
    assert "s_const" in dropped and "s_two" in dropped
    assert set(selected) == {"s_good", "s_neg"}
