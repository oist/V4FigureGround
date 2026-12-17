#!/usr/bin/env python
# -*- coding: utf-8 -*-
# F_GPFA_save_llf.py
#
# In-sample CIF log likelihood. Writes one HDF5 of session means.

import os
import numpy as np
import joblib
import torch
import svGPFA.utils.miscUtils
import F_GPFA_run as myVarGPFA


def SetParam():
    prefix = '/home/Analysis/'

    P = {'': ''}
    P['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'
    P['data_path'] = prefix + '/Data/GPFA_out/joblibs/'
    P['joblibnames'] = ['lat_5_0', 'lat_5_1', 'lat_5_2', 'lat_5_3', 'lat_5_4', 'lat_5_5', 'lat_5_6', 'lat_5_7',
                        'lat_5_8', 'lat_5_9', 'lat_5_10']

    P['output_fname'] = prefix + '/Data/TestOut/lat5_ll.h5'


    P['ll_dt'] = 1e-3  # seconds. CIF grid
    return P


def LoadData(P):
    R = []
    for i in range(len(P['joblibnames'])):
        print(i)
        with open(P['data_path'] + P['joblibnames'][i] + '.joblib', 'rb') as f:
            R.append(joblib.load(f))
        if hasattr(R[i]['terminationInfo'], 'error'):
            R[i]['flg'] = 0
            print(P['joblibnames'][i] + '  err')
        else:
            R[i]['flg'] = 1
            print(P['joblibnames'][i] + '  OK')
    return R


def _n_steps(start_times, end_times, dt):
    if dt <= 0:
        raise ValueError('ll_dt must be positive')
    spans = []
    for s, e in zip(start_times, end_times):
        s = float(s.item() if torch.is_tensor(s) else s)
        e = float(e.item() if torch.is_tensor(e) else e)
        spans.append(e - s)
    span = spans[0]
    if np.any(np.abs(np.asarray(spans) - span) > 1e-8):
        raise ValueError('trial durations differ within a fit')
    n_intervals = int(np.round(span / dt))
    if n_intervals < 1:
        raise ValueError('ll_dt is longer than the trial')
    return n_intervals + 1


def _one_run(spikes, trials_times, cif_vals):
    # In-sample point-process log likelihood minus a homogeneous Poisson,
    # in nats per spike. λ is the CIF on the requested grid; spike times use
    # the nearest grid value, with no linear interpolation.
    num_trials = trials_times.shape[0]
    num_neurons = len(spikes[0])
    gains = np.full(num_neurons, np.nan)
    ll_model = np.full(num_neurons, np.nan)
    ll_hom = np.full(num_neurons, np.nan)
    n_spikes = np.zeros(num_neurons, dtype=int)
    eps = 1e-12
    for k in range(num_neurons):
        ll = 0.0
        n_spk = 0
        duration = 0.0
        for i in range(num_trials):
            t = np.asarray(trials_times[i, :, 0].detach().cpu().numpy(), dtype=float).ravel()
            lam = np.asarray(cif_vals[i][k].detach().cpu().numpy(), dtype=float).ravel()
            if t.size < 2 or lam.size != t.size or not np.all(np.isfinite(lam)):
                ll = np.nan
                break
            lam = np.maximum(lam, 0.0)
            integ = np.trapezoid(lam, t)
            st = np.asarray(spikes[i][k].detach().cpu().numpy(), dtype=float).ravel()
            st = st[np.isfinite(st)]
            st = st[(st >= t[0]) & (st <= t[-1])]
            ll -= integ
            duration += t[-1] - t[0]
            if st.size > 0:
                idx = np.searchsorted(t, st, side='left')
                idx = np.clip(idx, 1, t.size - 1)
                left = idx - 1
                take_right = np.abs(t[idx] - st) < np.abs(st - t[left])
                idx = np.where(take_right, idx, left)
                lam_s = np.maximum(lam[idx], eps)
                ll += np.sum(np.log(lam_s))
                n_spk += st.size
        if not np.isfinite(ll) or n_spk < 1 or duration <= 0:
            continue
        rate0 = n_spk / duration
        ll0 = n_spk * np.log(rate0) - rate0 * duration
        ll_model[k] = ll
        ll_hom[k] = ll0
        n_spikes[k] = n_spk
        gains[k] = (ll - ll0) / n_spk
    return gains, ll_model, ll_hom, n_spikes


def _collect(R, P, dt):
    gains = []
    ll_model = []
    ll_hom = []
    n_spikes = []
    names = []
    n_steps = None
    for i in range(len(R)):
        if R[i]['flg'] != 1:
            continue
        n_steps = _n_steps(
            R[i]['trials_start_times'], R[i]['trials_end_times'], dt)
        trials_times = svGPFA.utils.miscUtils.getTrialsTimes(
            start_times=R[i]['trials_start_times'],
            end_times=R[i]['trials_end_times'],
            n_steps=n_steps)
        if P['device'] == 'cuda':
            trials_times = myVarGPFA.send_to_device(trials_times, P['device'])
        with torch.no_grad():
            cif_values = R[i]['model'].computeExpectedPosteriorCIFs(times=trials_times)
        g, lm, lh, ns = _one_run(R[i]['spikes_times'], trials_times, cif_values)
        gains.append(g)
        ll_model.append(lm)
        ll_hom.append(lh)
        n_spikes.append(ns)
        names.append(P['joblibnames'][i])
    return names, n_steps, gains, ll_model, ll_hom, n_spikes


def _save_h5(path, names, dt, n_steps, gains, ll_model, ll_hom, n_spikes, mean_gain):
    import h5py
    with h5py.File(path, 'w') as h:
        h.attrs['dt_sec'] = float(dt)
        h.attrs['n_steps'] = int(n_steps)
        h.create_dataset('names', data=np.array(names, dtype='S'))
        h.create_dataset('mean_gain_nat_per_spike', data=np.asarray(mean_gain, dtype=float))
        for i, name in enumerate(names):
            g = h.create_group(name)
            g.attrs['n_steps'] = int(n_steps)
            g.create_dataset('gain_nat_per_spike', data=np.asarray(gains[i], dtype=float))
            g.create_dataset('ll_model', data=np.asarray(ll_model[i], dtype=float))
            g.create_dataset('ll_homogeneous', data=np.asarray(ll_hom[i], dtype=float))
            g.create_dataset('n_spikes', data=np.asarray(n_spikes[i], dtype=int))


def SaveLLF(R, P):
    # Log likelihood on ll_dt. Writes the session-weight HDF5 only.
    dt = float(P['ll_dt'])
    names, n_steps, gains, ll_model, ll_hom, n_spikes = _collect(R, P, dt)
    if len(names) < 1:
        print('no successful runs')
        return
    mean_gain = np.array([np.nanmean(g) for g in gains])
    path = P['output_fname']
    os.makedirs(os.path.dirname(path), exist_ok=True)
    _save_h5(
        path, names, dt, n_steps, gains, ll_model, ll_hom, n_spikes, mean_gain)
    print('wrote ' + path)


if __name__ == '__main__':
    P = SetParam()
    R = LoadData(P)
    SaveLLF(R, P)
