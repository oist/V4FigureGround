# V4 analysis code

Code for the V4 single-neuron and population and: single-unit variability, svGPFA fits, two-stage kernel CCA between stimulus-feature kernels and GPFA latents.

## Paper

Citation will be added.

## Layout

| Path | Role | Details |
|---|---|---|
| [`SingleNeuronAnalysis/`](SingleNeuronAnalysis/README.md) | Single-unit variability (Python) | [README](SingleNeuronAnalysis/README.md) |
| [`PopulationAnalysis/`](PopulationAnalysis/README.md) | svGPFA fit and figures (Python) | [README](PopulationAnalysis/README.md) |
| [`PopulationKCCA/`](PopulationKCCA/README.md) | Two-stage KCCA and figures (MATLAB) | [README](PopulationKCCA/README.md) |


## Not included

Recording data, derived data files, generated figures, and virtual environments (`.venv`) are not in this repository.

## Data

Keep data and figures outside this repository. One arrangement is:

```text
Analysis/
  Code/    this repository
  Data/    
  Figs/
```

Each driver sets its own input and output paths near the top (`SetParam` in the Python scripts, the header of each MATLAB driver). Point those variables at your copies of the files. The scripts do not download data.

## Requirements
- `SingleNeuronAnalysis`: the packages in [`requirements.txt`](SingleNeuronAnalysis/requirements.txt).
- `PopulationAnalysis`: Python, PyTorch, and [svGPFA](https://github.com/joacorapela/svGPFA) at commit `d3fb75a`. Install steps are in that folder's README.
- `PopulationKCCA`: MATLAB, with the Statistics and Machine Learning Toolbox, [TSKCCA](https://github.com/kosyoshida/TSKCCA).

## Figures

| Pipeline | Script | Output |
|---|---|---|
| Single neuron | `SingleNeuronAnalysis/F_Variability_s_single.py` | `s_single_Fig_CohensD.pdf`, `s_single_Fig_NCPC.pdf`, `s_single_Fig_FF.png` |
| Population | `PopulationAnalysis/F_GPFA_run.py` | `{output_name}_joblib_sess_All.joblib` |
| Population | `PopulationAnalysis/F_GPFA_save_llf.py` | session log-likelihood HDF5 (`mean_gain_nat_per_spike`) |
| Population | `PopulationAnalysis/F_GPFA_show_timecourse.py` | `Fig_latent_tc.png` |
| Population | `PopulationAnalysis/F_GPFA_show_likelihood.py` | `Fig_llf_gain.pdf` |
| Population | `PopulationAnalysis/F_GPFA_show_MI.py` | `Fig_tc.pdf`, `Fig_mat.pdf` |
| KCCA | `PopulationKCCA/F_myTSKCCA_show.m` | `*_Fig_CC_fisherz_excess.pdf`, `*_Fig_projected_llw.pdf`, `*_Fig_hsic.pdf`, `*_Fig_mirrdist_llsum.pdf`, `*_Fig_mirrordistscatter_llw.pdf` |

Options and path keys are in the folder READMEs.

## Third-party code

- TSKCCA solver: [kosyoshida/TSKCCA](https://github.com/kosyoshida/TSKCCA) (Yoshida et al., BMC Bioinformatics 2017). Local changes are listed in [`NOTICE.txt`](PopulationKCCA/third_party/TSKCCA/NOTICE.txt).
- svGPFA: [joacorapela/svGPFA](https://github.com/joacorapela/svGPFA) (Duncker and Sahani 2018) at `d3fb75ad0c76f50f9c0d60900a3196ef95132853`. Install it into the environment. 

These are not copied into this repository.

## License



