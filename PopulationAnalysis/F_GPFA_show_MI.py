#!/usr/bin/env python
# -*- coding: utf-8 -*-
# modified from F_Variability_GPFA_show2_across_lat.py
#
# show the results of svGPFA (output of Variability_GPFA2.py) of multiple fit.

# general
import numpy as np
import matplotlib.pyplot as plt
import joblib
import torch
import svGPFA.utils.miscUtils

import F_GPFA_run as myVarGPFA
import sys
import os
from sklearn.feature_selection import mutual_info_regression
# my funcs
import Variability_GPFA_func


sys.path.append(os.path.join(os.path.dirname(__file__), '../general'))
import LoadV4Data

def SetParam():
    prefix = '/home/Analysis/'
    P = {'': ''}
        

    P['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'

    # ----------------------------------------------------------------------
    # info about original data              ------------------------------
    # ----------------------------------------------------------------------
    P['stim_data_folder'] = prefix + '/Data/RecordingData/'
    P['data_path'] = prefix +'/Data/GPFA_out/joblibs/'
    P['joblibnames'] = []  # if [], every .joblib in data_path; otherwise those stems
    P['Fig_ll_h5'] = prefix + '/Data/GPFA_out/llf/lat5_ll.h5'
    P['output_path'] = prefix + '/TestOut/'

    # ----------------------------------------------------------------------
    # selection of session            ------------------------------
    # ----------------------------------------------------------------------
    # Fig_tc: mutual information between stim and latent --- across time
    # Fig_mat:  mutual information between stim and latent --- panel 5 of fig9 with shuffling test

    P['Figs'] = ['tc', 'mat']

    P['Fig_num_tsteps'] = 30  # timesteps for latent calculation
    P['Fig_ll_softmax'] = False


    P['Fig_tc_orthogonalize'] = True
    P['Fig_tc_value_types'] = ['max_ori_cos', 'median_abs_curvature', 'closure',   'normalized_symmetry', 'lkn']
    P['Fig_tc_value_color'] = ['blue',     'red',                  'orange' ,   'magenta',   'green'      ]
    P['Fig_tc_smooth_sigma'] = 1.5  # Gaussian SD in time bins for Fig_tc; 0 plots the raw trace
    P['Fig_tc_shuffle_max'] = False
    P['Fig_tc_shuffle_mean'] = True
    P['Fig_tc_n_perm'] = 200
    P['Fig_tc_seed'] = 0
    P['Fig_tc_n_jobs'] = -1

    P['Fig_mat_orthogonalize'] = True
    P['Fig_mat_value_types'] = ['max_ori_cos', 'median_abs_curvature', 'closure', 'normalized_symmetry', 'lkn']
    P['Fig_mat_n_perm'] = 1000
    P['Fig_mat_seed'] = 0
    P['Fig_mat_n_jobs'] = -1

    return P

def joblib_names(folder, names):
    if len(names) > 0:
        return list(names)
    found = [name[:-len('.joblib')] for name in os.listdir(folder) if name.endswith('.joblib')]
    def index(name):
        tail = name.rsplit('_', 1)[-1]
        return int(tail) if tail.isdigit() else name
    found.sort(key=index)
    if len(found) == 0:
        raise FileNotFoundError('no joblib files in ' + folder)
    return found


def LoadData(P):
    P['joblibnames'] = joblib_names(P['data_path'], P['joblibnames'])
    R = []
    for i in range(len(P['joblibnames'])):
        print(i)
        with open(os.path.join(P['data_path'], P['joblibnames'][i] + '.joblib'), 'rb') as f:
            R.append(joblib.load(f))
        if(hasattr(R[i]['terminationInfo'], 'error')):
            R[i]['flg']=0
            print(P['joblibnames'][i]+ '  err')

        else:
            R[i]['flg']=1
            print(P['joblibnames'][i] + '  OK')



    S = LoadV4Data.Load_ListOfStimuli(P['stim_data_folder'] + 'ListOfStimuliAndPC.h5')
    S_curve = LoadV4Data.Load_ListOfStimuli_curve(P['stim_data_folder'] + 'ListOfStimuliAndPC_curve.h5')
    # here, S_curve['ID'] is index of main stimulus dataframe, but starts from 1
    S_ori = LoadV4Data.Load_ListOfStimuli_gabor(P['stim_data_folder'] + 'ListOfStimuli_Gabor.h5')
    # here, S_ori energy is ordered by the same way with teh S entries

    Ss = {'S':S, 'S_curve':S_curve,'S_ori': S_ori}

    return [R,Ss ]

def Get_latent(R, P, orthogonalize):

    #########################
    # create latent traces
    #########################
    num_model = len(R)
    MUs =[]
    sess_names = []
    for i in range(num_model):
        if (R[i]['flg'] == 1):
            num_latents = R[i]['P']['GPFA']['n_latents']


            # create time points
            trials_start_times = R[i]['trials_start_times']
            trials_end_times =R[i]['trials_end_times']
            trials_times = svGPFA.utils.miscUtils.getTrialsTimes(
                start_times=trials_start_times,
                end_times=trials_end_times,
                n_steps=P['Fig_num_tsteps'])

            if(P['device']=='cuda'):
                trials_times= myVarGPFA.send_to_device(trials_times, P['device'])

            # calculate predicted latents
            mus, vars = R[i]['model'].predictLatents(times=trials_times)
            mus = mus.detach().cpu().numpy()
            trials_times = trials_times.detach().cpu().numpy()

            if(orthogonalize):
                C, D = R[i]['model'].getSVEmbeddingParams()
                C = C.detach().cpu().numpy()

                o_mus = svGPFA.utils.miscUtils.orthonormalizeLatentsMeans(
                    latents_means=mus, C=C)
                mus = np.array(o_mus)


            MUs.append(mus)
            sess_names.append(P['joblibnames'][i])

    Out = {'MUs':MUs, 'sess_names':sess_names, 'num_latents':num_latents, 'trials_times':trials_times}
    return Out


def _fig_tc_envelope(mi):
    # mi: (session, latent, time, feature) -> max over sessions and latents
    return np.max(np.max(mi, axis=0), axis=0)


def _fig_tc_smooth_time(curves, sigma, axis):
    if sigma <= 0:
        return curves
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(curves, sigma=sigma, axis=axis, mode='nearest')


def _fig_tc_mi_reductions(feat_arr, mus, random_state):
    n_time = mus.shape[1]
    n_lat = mus.shape[2]
    n_prop = feat_arr.shape[1]
    mi = np.empty((n_lat, n_time, n_prop), dtype=float)
    for i in range(n_lat):
        for t in range(n_time):
            mi[i, t, :] = mutual_info_regression(
                feat_arr, mus[:, t, i], n_neighbors=3, random_state=random_state)
    return np.max(mi, axis=0), np.mean(mi, axis=0)


def _fig_tc_mi_session(feat_arr, mus, random_state):
    mi_max, _ = _fig_tc_mi_reductions(feat_arr, mus, random_state)
    return mi_max


def _fig_tc_shuffled_summaries(feat_arr, MUs, mi_seed, trial_seed):
    rng = np.random.default_rng(int(trial_seed))
    maxes = []
    means = []
    for mus in MUs:
        mus_use = mus[rng.permutation(mus.shape[0])]
        mi_max, mi_mean = _fig_tc_mi_reductions(feat_arr, mus_use, mi_seed)
        maxes.append(mi_max)
        means.append(mi_mean)
    maxes = np.stack(maxes, axis=0)
    means = np.stack(means, axis=0)
    return np.max(maxes, axis=0), means


def ShowFig_tc(R, S, P):


    St_ori = Variability_GPFA_func.StimAnalysis_orientation(R,S, P)
    St_crv = Variability_GPFA_func.StimAnalysis_curve(R, S, P)

    #######################
    # create feature info
    #######################
    num_property = len( P['Fig_tc_value_types'])

    Info=[]
    for i in range(num_property ):
        if(P['Fig_tc_value_types'][i] in St_ori.keys()):
            Info.append(St_ori[P['Fig_tc_value_types'][i]])
        elif(P['Fig_tc_value_types'][i] in St_crv.keys()):
            Info.append(St_crv[P['Fig_tc_value_types'][i]])


    #######################
    # create latent
    #######################
    Lat = Get_latent(R, P, P['Fig_tc_orthogonalize'])
    MUs = Lat['MUs']
    sess_names = Lat['sess_names']
    num_name = len(sess_names)
    num_lat = MUs[0].shape[2]
    num_tstamp = MUs[0].shape[1]
    x = Lat['trials_times'][0, :, 0]



    #######################
    # calculate Mutual information
    #######################
    feat_arr = np.array(Info).T
    MI = np.zeros([num_name, num_lat, num_tstamp, num_property])
    for k in range(num_name):
        for i in range(num_lat):
            for m in range(num_tstamp):
                lat_arr = MUs[k][:, m, i]
                tp = mutual_info_regression(feat_arr, lat_arr)
                MI[k, i, m, :]=tp

    ####################
    # Fig_tc PDF: max MI and LL-weighted mean MI.
    ####################
    from scipy.ndimage import gaussian_filter1d
    smooth_sigma = P['Fig_tc_smooth_sigma']
    ll_by_name = _load_fig_ll(P['Fig_ll_h5'])
    ll_w = _fig_mat_ll_weights(sess_names, ll_by_name, P['Fig_ll_softmax'])
    fig3 = plt.figure(figsize=[10, 4.5])
    ax3 = fig3.add_subplot(121)
    ax_mean = fig3.add_subplot(122)
    for k in range(num_property):
        pl_max = np.max(np.max(MI[:, :, :, k], axis=0), axis=0)
        # Equal weight across latents within a session, then LL weight across sessions.
        session_mean = np.mean(MI[:, :, :, k], axis=1)
        pl_mean = np.tensordot(ll_w, session_mean, axes=(0, 0))
        if smooth_sigma > 0:
            pl_max = gaussian_filter1d(pl_max, sigma=smooth_sigma, mode='nearest')
            pl_mean = gaussian_filter1d(pl_mean, sigma=smooth_sigma, mode='nearest')
        ax3.plot(x, pl_max, P['Fig_tc_value_color'][k], label=P['Fig_tc_value_types'][k])
        ax_mean.plot(x, pl_mean, P['Fig_tc_value_color'][k], label=P['Fig_tc_value_types'][k])

    ax3.set_title('max MI')
    ax3.set_xlabel('time (sec)')
    ax3.set_ylabel('MI')
    ax3.legend()
    ax_mean.set_title('LL-weighted mean MI')
    ax_mean.set_xlabel('time (sec)')
    ax_mean.set_ylabel('MI')
    ax_mean.legend()

    shuffle_max = bool(P.get('Fig_tc_shuffle_max', False))
    shuffle_mean = bool(P.get('Fig_tc_shuffle_mean', False))
    if shuffle_max or shuffle_mean:
        import time
        n_trial = feat_arr.shape[0]
        for k, mus in enumerate(MUs):
            if mus.shape[0] != n_trial:
                raise ValueError(
                    sess_names[k] + ' has ' + str(mus.shape[0])
                    + ' trials, features have ' + str(n_trial))
        n_perm = int(P['Fig_tc_n_perm'])
        mi_seed = int(P['Fig_tc_seed'])
        n_jobs = int(P['Fig_tc_n_jobs'])
        if n_perm < 1:
            raise ValueError('Fig_tc_n_perm must be at least 1')

        t0 = time.perf_counter()
        _fig_tc_mi_session(feat_arr, MUs[0], mi_seed)
        one_session = time.perf_counter() - t0
        n_workers = os.cpu_count() if n_jobs < 0 else max(n_jobs, 1)
        print('Fig_tc shuffle: one session {0:.1f}s. Estimated total {1:.1f} min '
              '({2:d} perms, {3:d} sessions, {4:d} workers).'.format(
                  one_session, one_session * num_name * n_perm / n_workers / 60.0,
                  n_perm, num_name, n_workers))

        rng = np.random.default_rng(mi_seed)
        trial_seeds = rng.integers(0, 2**31 - 1, size=n_perm)
        null_pairs = joblib.Parallel(n_jobs=n_jobs, verbose=10)(
            joblib.delayed(_fig_tc_shuffled_summaries)(
                feat_arr, MUs, mi_seed, int(seed))
            for seed in trial_seeds)
        null = np.stack([pair[0] for pair in null_pairs], axis=0)
        null_session_mean = np.stack([pair[1] for pair in null_pairs], axis=0)
        obs = _fig_tc_envelope(MI)
        sigma = P['Fig_tc_smooth_sigma']
        obs = _fig_tc_smooth_time(obs, sigma, axis=0)
        null = _fig_tc_smooth_time(null, sigma, axis=1)
        p95 = np.percentile(null, 95, axis=0)
        null_mean = np.einsum('pstf,s->ptf', null_session_mean, ll_w)
        null_mean = _fig_tc_smooth_time(null_mean, sigma, axis=1)
        p95_mean = np.percentile(null_mean, 95, axis=0)
        for k in range(num_property):
            if shuffle_max:
                ax3.plot(x, p95[:, k], color=P['Fig_tc_value_color'][k], linestyle=':')
            if shuffle_mean:
                ax_mean.plot(x, p95_mean[:, k], color=P['Fig_tc_value_color'][k], linestyle=':')

    fig3.tight_layout()
    fig3.savefig(P['output_path'] + 'Fig_tc.pdf')
    plt.close(fig3)
    return


def _fig_mat_mi_combined(feat_arr, mus, random_state):
    # mus: (trial, time, latent). Profile matches Fig9 MI_combined.
    n_time = mus.shape[1]
    n_lat = mus.shape[2]
    n_prop = feat_arr.shape[1]
    mi = np.empty((n_lat, n_time, n_prop), dtype=float)
    for i in range(n_lat):
        for t in range(n_time):
            mi[i, t, :] = mutual_info_regression(
                feat_arr, mus[:, t, i], n_neighbors=3, random_state=random_state)
    return mi.reshape((n_lat * n_time, n_prop)).T


def _fig_mat_partial_corr_matrix(profiles):
    # Pearson partial correlation, same definition as pingouin.partial_corr
    # when every other column is a covariate.
    X = np.asarray(profiles, dtype=float).T
    X = X[np.all(np.isfinite(X), axis=1)]
    n_feat = X.shape[1]
    std = X.std(axis=0, ddof=1)
    if X.shape[0] < n_feat + 2 or np.any(std == 0) or not np.all(np.isfinite(std)):
        return np.full((n_feat, n_feat), np.nan)
    Xs = (X - X.mean(axis=0)) / std
    V = np.cov(Xs, rowvar=False, ddof=1)
    Vi = np.linalg.pinv(V, hermitian=True)
    d = np.sqrt(1.0 / np.diag(Vi))
    pcor = -Vi * np.outer(d, d)
    np.fill_diagonal(pcor, 1.0)
    return np.clip(pcor, -1.0, 1.0)


def _load_fig_ll(path):
    # HDF5: names and mean_gain_nat_per_spike, one value per session.
    import h5py
    with h5py.File(path, 'r') as h:
        raw_names = h['names'][()]
        gain = np.asarray(h['mean_gain_nat_per_spike'][()], dtype=float).ravel()
    names = []
    for name in raw_names:
        if isinstance(name, bytes):
            name = name.decode()
        names.append(str(name))
    if len(names) != gain.size:
        raise ValueError(path + ' names and mean_gain_nat_per_spike differ in length')
    return {name: float(value) for name, value in zip(names, gain)}


def _fig_mat_ll_weights(sess_names, ll_by_name, use_softmax):
    # use_softmax True always uses softmax. False divides by the sum when every
    # value is positive, and still uses softmax if any value is not positive.
    missing = [name for name in sess_names if name not in ll_by_name]
    if missing:
        raise ValueError('Fig_ll_h5 has no value for ' + ', '.join(missing))
    ll = np.array([float(ll_by_name[name]) for name in sess_names], dtype=float)
    if not np.all(np.isfinite(ll)):
        raise ValueError('Fig_ll_h5 weights must be finite')
    if use_softmax or not np.all(ll > 0):
        z = ll - np.max(ll)
        w = np.exp(z)
        w = w / np.sum(w)
    else:
        w = ll / np.sum(ll)
    return w


def _fig_mat_mean_partial(feat_arr, MUs, mi_seed, trial_seed, weights):
    rng = None if trial_seed is None else np.random.default_rng(trial_seed)
    mats = []
    for mus in MUs:
        if rng is None:
            mus_use = mus
        else:
            mus_use = mus[rng.permutation(mus.shape[0])]
        mats.append(_fig_mat_partial_corr_matrix(
            _fig_mat_mi_combined(feat_arr, mus_use, mi_seed)))
    stacked = np.stack(mats, axis=0)
    w = np.asarray(weights, dtype=float)
    w = w / np.sum(w)
    return np.tensordot(w, stacked, axes=(0, 0))


def _fig_mat_perm_pvalues(obs, null):
    n_perm = null.shape[0]
    n = obs.shape[0]
    abs_obs = np.abs(obs)
    p_unc = (1.0 + np.sum(np.abs(null) >= abs_obs, axis=0)) / (n_perm + 1.0)
    np.fill_diagonal(p_unc, np.nan)

    iu = np.triu_indices(n, k=1)
    null_max = np.max(np.abs(null[:, iu[0], iu[1]]), axis=1)
    p_fwer = np.full((n, n), np.nan)
    for a, b in zip(iu[0], iu[1]):
        p = (1.0 + np.sum(null_max >= abs_obs[a, b])) / (n_perm + 1.0)
        p_fwer[a, b] = p
        p_fwer[b, a] = p
    return p_unc, p_fwer


def _fig_mat_save_figure(output_path, obs, p_unc, p_fwer, value_types, n_perm):
    fig, axes = plt.subplots(1, 2, figsize=[12, 5])
    _fig_mat_show_matrix(
        axes[0], obs, p_unc, value_types,
        'partial cc(comb)\nperm p (n={0:d})'.format(n_perm))
    _fig_mat_show_matrix(
        axes[1], obs, p_fwer, value_types,
        'partial cc(comb)\nFWER p (n={0:d})'.format(n_perm))
    fig.tight_layout()
    fig.savefig(output_path + 'Fig_mat.pdf')
    plt.close(fig)
    return {'grandCC': obs, 'p_perm': p_unc, 'p_fwer': p_fwer}


def _fig_mat_show_matrix(ax, grand, pvals, labels, title):
    n = len(labels)
    grand_plot = np.array(grand, dtype=float)
    np.fill_diagonal(grand_plot, np.nan)
    cmap = plt.cm.Reds.copy()
    cmap.set_bad(color='black')
    im = ax.imshow(grand_plot, cmap=cmap, clim=(0, 0.5))
    ax.set_xticks(ticks=range(n), labels=labels, rotation=90)
    ax.set_yticks(ticks=range(n), labels=labels)
    ax.set_title(title)
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Color Intensity')
    for i in range(n):
        for j in range(n):
            if j < i:
                ax.text(j, i, f'{grand[i, j]:.2f}', ha='center', va='center', color='black')
            elif i < j and np.isfinite(pvals[i, j]):
                ax.text(j, i, f'{pvals[i, j]:.1e}', ha='center', va='center', color='black')


def ShowFig_mat(R, S, P):
    """Fig9 panel 5 with a within-session trial shuffle.

    The matrix is the log-likelihood-weighted mean, across sessions, of the
    partial correlation of combined mutual-information profiles (latent x time).
    Weights are the session log-likelihood gains in P['Fig_ll_h5'] and stay
    fixed during the trial shuffle. Trials are shuffled inside each session
    so descriptor groups and latent time courses stay intact.
    The left panel shows two-sided permutation p-values. The right panel
    shows family-wise p-values from the max statistic across descriptor pairs.
    """
    import time

    St_ori = Variability_GPFA_func.StimAnalysis_orientation(R, S, P)
    St_crv = Variability_GPFA_func.StimAnalysis_curve(R, S, P)

    value_types = P['Fig_mat_value_types']
    num_property = len(value_types)
    Info = []
    for i in range(num_property):
        if value_types[i] in St_ori.keys():
            Info.append(St_ori[value_types[i]])
        elif value_types[i] in St_crv.keys():
            Info.append(St_crv[value_types[i]])
    feat_arr = np.array(Info).T

    Lat = Get_latent(R, P, P['Fig_mat_orthogonalize'])
    MUs = Lat['MUs']
    sess_names = Lat['sess_names']
    for k, mus in enumerate(MUs):
        if mus.shape[0] != feat_arr.shape[0]:
            raise ValueError(
                sess_names[k] + ' has ' + str(mus.shape[0])
                + ' trials, features have ' + str(feat_arr.shape[0]))

    n_perm = int(P['Fig_mat_n_perm'])
    mi_seed = int(P['Fig_mat_seed'])
    n_jobs = int(P['Fig_mat_n_jobs'])
    if n_perm < 1:
        raise ValueError('Fig_mat_n_perm must be at least 1')

    ll_by_name = _load_fig_ll(P['Fig_ll_h5'])
    weights = _fig_mat_ll_weights(sess_names, ll_by_name, P['Fig_ll_softmax'])
    print('Fig_mat LL weights: ' + ', '.join(
        '{0:s}={1:.4f}'.format(name, w) for name, w in zip(sess_names, weights)))

    t0 = time.perf_counter()
    obs = _fig_mat_mean_partial(feat_arr, MUs, mi_seed, None, weights)
    one_pass = time.perf_counter() - t0
    n_workers = os.cpu_count() if n_jobs < 0 else max(n_jobs, 1)
    print('Fig_mat observed partial correlation done in {0:.1f}s. '
          'Estimated shuffle time {1:.1f} min ({2:d} perms, {3:d} workers).'.format(
              one_pass, one_pass * n_perm / n_workers / 60.0, n_perm, n_workers))

    rng = np.random.default_rng(mi_seed)
    trial_seeds = rng.integers(0, 2**31 - 1, size=n_perm)
    null_list = joblib.Parallel(n_jobs=n_jobs, verbose=10)(
        joblib.delayed(_fig_mat_mean_partial)(feat_arr, MUs, mi_seed, int(seed), weights)
        for seed in trial_seeds)
    null = np.stack(null_list, axis=0)
    p_unc, p_fwer = _fig_mat_perm_pvalues(obs, null)

    result = _fig_mat_save_figure(
        P['output_path'], obs, p_unc, p_fwer, value_types, n_perm)
    result['null'] = null
    return result


if __name__ == '__main__':
    print("Start if __name__ == '__main__'")
    print('call func()')



    P = SetParam()
    [D, S] = LoadData(P)
    if 'tc' in P['Figs']:
        ShowFig_tc(D, S, P)
    if 'mat' in P['Figs']:
        ShowFig_mat(D, S, P)
