#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Modified from Variability_GPFA_show2.py
#
# Fig: orthogonalized latents across time. 

import numpy as np
import matplotlib.pyplot as plt
import joblib
import torch
import svGPFA.utils.miscUtils
import F_GPFA_run as myVarGPFA


def SetParam():
    
    prefix = '/home/Analysis/'

    P = {'': ''}
    P['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'

    P['data_path'] = prefix + 'Data/GPFA_out/joblibs/'
    P['joblibname'] = 'lat_5_8'
    P['output_path'] = prefix + 'TestOut/'
    P['output_label'] = 'latent_tc'

    # Fig: orthogonalized latents across time
    P['Fig_num_tsteps'] = 30
    P['Fig_rows'] = 3
    P['Fig_cols'] = 3

    return P


def LoadData(P):
    with open(P['data_path'] + P['joblibname'] + '.joblib', 'rb') as f:
        R = joblib.load(f)
    if hasattr(R['terminationInfo'], 'error'):
        R['flg'] = 0
    else:
        R['flg'] = 1
    return R


def ShowFig(R, P):
    # Orthogonalized latents across time.
    num_latents = R['P']['GPFA']['n_latents']
    output_label = P['output_label']

    trials_times = svGPFA.utils.miscUtils.getTrialsTimes(
        start_times=R['trials_start_times'],
        end_times=R['trials_end_times'],
        n_steps=P['Fig_num_tsteps'])

    if P['device'] == 'cuda':
        trials_times = myVarGPFA.send_to_device(trials_times, P['device'])

    mus, _ = R['model'].predictLatents(times=trials_times)
    mus = mus.detach().cpu().numpy()
    trials_times = trials_times.detach().cpu().numpy()
    C, D = R['model'].getSVEmbeddingParams()
    C = C.detach().cpu().numpy()

    o_mus = svGPFA.utils.miscUtils.orthonormalizeLatentsMeans(
        latents_means=mus, C=C)

    plt.figure(figsize=[4 * P['Fig_rows'], 4 * P['Fig_cols']])

    for m in range(num_latents):
        plt.subplot(P['Fig_cols'], P['Fig_rows'], m + 1)
        for k in range(len(o_mus)):
            plt.plot(trials_times[0, :, 0], o_mus[k][:, m], color='black', alpha=0.1)
        plt.title('Latent ' + str(m))
    plt.tight_layout()
    plt.savefig(P['output_path'] + 'Fig_' + output_label + '.png')
    plt.close()

    return


if __name__ == '__main__':
    P = SetParam()
    D = LoadData(P)
    ShowFig(D, P)
