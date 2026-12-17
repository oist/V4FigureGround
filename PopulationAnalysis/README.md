# PopulationAnalysis

svGPFA fits of V4 population activity, and the figures made from those fits.
The estimator is the PyTorch svGPFA package at commit `d3fb75a`.  Device placement for this analysis is in this folder.


## Requirements

Create a virtual environment on the machine you are using. 

The reported fits used Python 3.12, PyTorch 2.14 (CUDA 12.6), NumPy 2.5, and pandas 3.1. Install a PyTorch build that matches your CUDA first, so the later `svGPFA` install does not replace it. Wheel URLs are on [pytorch.org](https://pytorch.org/get-started/locally/).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
python -m pip install "git+https://github.com/joacorapela/svGPFA.git@d3fb75ad0c76f50f9c0d60900a3196ef95132853" \
  numpy scipy joblib h5py pandas matplotlib scikit-learn plotly
python -c "import torch, svGPFA.stats.svEM as e; print(torch.__version__, torch.cuda.is_available(), hasattr(e, 'SVEM_PyTorch'))"
```

When CUDA is available, `F_GPFA_run.py` sets `P['device']` to CUDA. The figure scripts use `'cuda'` under the same condition.


## Data

Data files are not in this repository. Every script sets `prefix` at the top of `SetParam`. Paths below are relative to that prefix. Change `prefix` for your machine.

| File | Role | Reader |
|---|---|---|
| `Data/RecordingData/Spikes/Sps_*.h5`| Spike times  | `F_GPFA_run.py`|
| `Data/GPFA_out/joblibs/` | Saved GPFA fits  | `F_GPFA_save_llf.py`, `F_GPFA_show_timecourse.py`, `F_GPFA_show_MI.py` |
| `Data/GPFA_out/llf/` | log-likelihood of GPFA models | `F_GPFA_show_likelihood.py`, `F_GPFA_show_MI.py` |
| `Data/RecordingData/ListOfStimuliAndPC.h5`<br>`Data/RecordingData/ListOfStimuliAndPC_curve.h5`<br>`Data/RecordingData/ListOfStimuli_Gabor.h5` | Stimulus information | `F_GPFA_run.py`<br>`F_GPFA_show_MI.py`|


## Scripts

| File | Role |
|---|---|
| `F_GPFA_run.py` | Fit. Writes `{output_name}_joblib_sess_All.joblib` (`output_name` defaults to `out`) |
| `F_GPFA_save_llf.py` | In-sample CIF log likelihood. Writes one HDF5 of session means |
| `F_GPFA_show_timecourse.py` | Orthogonalized latent time courses |
| `F_GPFA_show_likelihood.py` | Session-mean log-likelihood gain across latent dimensionalities |
| `F_GPFA_show_MI.py` | Mutual information between stimulus features and latents, across time (`Fig_tc`) and as a matrix (`Fig_mat`) |
| `LoadV4Data.py` | Stimulus and session HDF5 readers |
| `Variability_GPFA_func.py` | Curvature and orientation features for `F_GPFA_show_MI.py` |
| `svGPFA_initutils.py`, `svGPFA_miscutils.py` | Local helpers used by the fit |


## Running

From this folder, with the virtual environment active:

```bash
python F_GPFA_run.py
python F_GPFA_save_llf.py
python F_GPFA_show_timecourse.py
python F_GPFA_show_likelihood.py
python F_GPFA_show_MI.py
```

Set `prefix` and the path keys in each `SetParam` before running. 

## Output files

| Script | File under `prefix` |
|---|---|
| `F_GPFA_run.py` | `TestOut/out_joblib_sess_All.joblib` |
| `F_GPFA_save_llf.py` | `TestOut/lat5_ll.h5` |
| `F_GPFA_show_timecourse.py` | `TestOut/Fig_latent_tc.png` |
| `F_GPFA_show_likelihood.py` | `TestOut/Fig_llf_gain.pdf` |
| `F_GPFA_show_MI.py` | `TestOut/Fig_tc.pdf`, `TestOut/Fig_mat.pdf` |

