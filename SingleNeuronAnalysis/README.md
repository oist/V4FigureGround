# SingleNeuronAnalysis

Single-unit variability and figure-ground responses, from per-session spike HDF5 files.

## Requirements

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
```

`requirements.txt` pins NumPy, SciPy, matplotlib, h5py, joblib, and scikit-learn.

## Data

Spike files are not in this repository. `SetParam` in `F_Variability_s_single.py` sets `data_path` and `output_path`. Point `data_path` at `Data/RecordingData/Spikes/`. The script loads every `Sps_*.h5` in that directory, in numeric order.

## Running

From this folder, with the virtual environment active:

```bash
python F_Variability_s_single.py
```

`SetParam` chooses which figures to draw (`P['Figs']`).
## Figures

| `P['Figs']` | What it plots | File |
|---|---|---|
| `Fig_CohensD` | Absolute Cohen's *d* of figure versus ground spike counts, low versus high | `s_single_Fig_CohensD.pdf` |
| `Fig_NCPC` | Neural consistency (linear SVM accuracy) for low versus high stimuli | `s_single_Fig_NCPC.pdf` |
| `Fig_FF` | Fano factor, low versus high | `s_single_Fig_FF.png` |

Files are written under `output_path`.
