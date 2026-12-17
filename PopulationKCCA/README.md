# PopulationKCCA

Two-step KCCA for the V4 population analysis (feature kernels and GPFA latents).

 `PopulationKCCA` needs MATLAB, with the Statistics and Machine Learning Toolbox and [TSKCCA](https://github.com/kosyoshida/TSKCCA).


## Layout

| Path | Role |
|---|---|
| `F_myTSKCCA_Batch.m` | Run drivers calls F_myTSKCCA.m and F_myTSKCCA2.m|
| `F_myTSKCCA.m` | TSKCCA for Scalar features (`closure`, `normalized_symmetry`). Z-score across stimuli, then a Euclidean RBF |
| `F_myTSKCCA2.m` | TSKCCA for Histogram features. `all_curvature` is a 1D histogram, L1-normalized, then an RBF. `all_orientation` is circularly smoothed on the orientation axis with `[1 2 1]`, L1-normalized, then an RBF |
| `F_myTSKCCA_show.m` | Show figures. |
| `F_myTSKCCA_perm_Batch.m | Permutation test.  |
| `setup_population_kcca_path.m` | Adds this folder and the solver to the MATLAB path |
| `third_party/TSKCCA/` |  |

The RBF width is the median of the squared Euclidean distances. `P.kernel_sigma` must be present at the call, but its value is not used.

## Requirements

MATLAB, with the Statistics and Machine Learning Toolbox (`pdist2` and related functions).

## Running

In MATLAB, add the downloaded TSKCCA folder to the path.

Set the input and output paths at the top of each driver for the machine you are using. The data files themselves are not in this repository.

```matlab
F_myTSKCCA_Batch
F_myTSKCCA_perm_Batch
F_myTSKCCA_show
```

Output Figures are written as PDFs whose names start with `P.outputfilename` and end as follows. When `No_Cmb` is 1, no `_cmb` suffix is added.

| Function | File |
|---|---|
| `ShowFig_CC` | `_Fig_CC_fisherz_excess.pdf` |
| `ShowFig_projected` | `_Fig_projected_llw.pdf` |
| `ShowFig_hsic` | `_Fig_hsic.pdf` |
| `ShowFig_mirrdist` | `_Fig_mirrdist_llsum.pdf` |


