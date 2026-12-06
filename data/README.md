# Data

NASA C-MAPSS turbofan engine degradation dataset, subset **FD001** (one operating condition, one fault mode).

| File | Content |
|---|---|
| `raw/train_FD001.txt` | 100 engines run to failure (20,631 cycles) |
| `raw/test_FD001.txt` | 100 engines, histories cut off before failure (13,096 cycles) |
| `raw/RUL_FD001.txt` | true remaining life at the last observed cycle of each test engine |

Each row: engine id, cycle, 3 operational settings, 21 sensors (space separated, no header).

## Getting the files
Official source: NASA Prognostics Center of Excellence data repository ("Turbofan Engine Degradation
Simulation Data Set"). The three FD001 files were fetched from a public GitHub mirror
(`edwardzjl/CMAPSSData`). Put them in `data/raw/` with the names above.

## Processed files (`python -m src.preprocessing`)
- `processed/train_processed.csv` - training engines with the 12 selected sensors (raw units), `RUL`
  and a `split` column (`train` / `val`, split **by engine**).
- `processed/test_processed.csv` - test engines with selected sensors and per-cycle true `RUL`
  (final RUL from `RUL_FD001.txt` + cycles remaining in the truncated history).

Raw files are git-ignored; processed files and trained models are committed so the app runs without retraining.
