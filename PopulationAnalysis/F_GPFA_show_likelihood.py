#!/usr/bin/env python
# -*- coding: utf-8 -*-
# F_variability_GPFA_show_likelihood.py
#
# Plot the session-mean log-likelihood gain from each Fig19 HDF5 file.

import platform
import numpy as np
import matplotlib.pyplot as plt


def SetParam():
    prefix ='/home/Analysis/'
    P = {'': ''}

    P['Fig_ll_h5'] = [
        prefix + '/Data/GPFA_out/llf/lat3_ll.h5',
        prefix + '/Data/GPFA_out/llf/lat4_ll.h5',
        prefix + '/Data/GPFA_out/llf/lat5_ll.h5',
        prefix + '/Data/GPFA_out/llf/lat6_ll.h5',
    ]
    
    P['Fig_labels'] = ['lat3', 'lat4', 'lat5', 'lat6']
    
    P['output_path'] =  prefix + '/TestOut/'
    
    P['Fig_show_run_label'] = False
    return P


def LoadData(P):
    import h5py
    paths = [str(path) for path in P['Fig_ll_h5']]
    if len(paths) < 1:
        raise ValueError('Fig_ll_h5 needs at least one file')
    runs = []
    for path in paths:
        with h5py.File(path, 'r') as h:
            names = []
            for name in h['names'][()]:
                if isinstance(name, bytes):
                    name = name.decode()
                names.append(str(name))
            mean_gain = np.asarray(h['mean_gain_nat_per_spike'][()], dtype=float).ravel()
        if len(names) != mean_gain.size:
            raise ValueError(path + ' names and mean_gain_nat_per_spike differ in length')
        runs.append({'names': names, 'mean': mean_gain})
    return runs


def ShowFig(D, P):
    # One point per session: mean log-likelihood gain stored in each HDF5 file.
    labels = [str(label) for label in P['Fig_labels']]
    if len(labels) != len(D):
        raise ValueError('Fig_labels must have one entry per Fig_ll_h5 file')
    runs = D

    n_file = len(runs)
    show_label = bool(P.get('Fig_show_run_label', True))
    fig, ax = plt.subplots(1, 1, figsize=[max(6.0, 1.6 * n_file + 2.0), 4.6])
    rng = np.random.default_rng(0)
    file_means = []
    plotted = []
    for f, run in enumerate(runs):
        y = run['mean']
        keep = np.isfinite(y)
        y = y[keep]
        names = [run['names'][i] for i in np.flatnonzero(keep)]
        x = np.full(y.size, f, dtype=float)
        if y.size > 1:
            x = x + rng.uniform(-0.12, 0.12, size=y.size)
        ax.scatter(x, y, s=36, color='black', alpha=0.5, zorder=3)
        mu = float(np.mean(y)) if y.size else np.nan
        file_means.append(mu)
        if y.size:
            plotted.append(y)
            ax.scatter([f], [mu], s=80, marker='+', color='red', linewidths=1.5, zorder=4)
        if show_label:
            for name, xi, yi in zip(names, x, y):
                ax.annotate(name, (xi, yi), fontsize=6, xytext=(4, 2), textcoords='offset points')
    if plotted:
        all_y = np.concatenate(plotted)
        span = float(np.max(all_y) - np.min(all_y))
        if span <= 0:
            span = 1.0
        gap = 0.08 * span
    else:
        gap = 0.02
    for f in range(n_file - 1):
        left = file_means[f]
        right = file_means[f + 1]
        if not (np.isfinite(left) and np.isfinite(right)):
            continue
        diff = right - left
        ax.annotate(
            '{:+.3f}'.format(diff),
            ((f + 0.5), max(left, right) + gap),
            ha='center', va='bottom', fontsize=8, color='red')
    ax.axhline(0.0, color='gray', linewidth=0.8)
    ax.set_xticks(np.arange(n_file))
    ax.set_xticklabels(labels, rotation=30, ha='right')
    ax.set_ylabel('mean nat / spike above homogeneous')
    ax.set_title('session mean log likelihood')
    fig.tight_layout()
    fig.savefig(P['output_path'] + 'Fig_llf_gain.pdf')
    plt.close(fig)
    return


if __name__ == '__main__':
    P = SetParam()
    D = LoadData(P)
    ShowFig(D, P)
