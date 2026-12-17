#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Variability_s_single.py
#
# Spikes are Sps_*.h5 in Data/RecordingData/Spikes.
#
# In this script, single unit variability and response to FG is calculated

# general
import os
import numpy as np
import matplotlib.pyplot as plt
import h5py
import scipy.stats as stats
from sklearn.svm import SVC


def SetParam():

    prefix = '/home/Analysis/'

    P = {'': ''}
    P['scriptname'] = 'VariabilityTime_show'

    # ----------------------------------------------------------------------
    # info about original data              ------------------------------
    # ----------------------------------------------------------------------


    P['data_path'] = prefix + 'Data/RecordingData/Spikes/'
    P['output_path'] = prefix + 'Figs/'
    # ----------------------------------------------------------------------
    # info about selection           ------------------------------
    # ----------------------------------------------------------------------
    P['data_duration']=[0, 250] # in msec
    P['lkn_thres'] = 0.75 # between 0.5-1.0
    P['fg_stim_side'] = 'L' # setting for selection of shifted stimulus
    P['colors']=['blue', 'red']

    # Fig_CohensD: cohen's D Fig2D
    # Fig_NCPC: same plot as shishikura (PC x neural consistency) Fig2AB
    # Fig_FF: Fano factor, low versus high PC Fig2C
    P['Figs']=['Fig_CohensD', 'Fig_NCPC', 'Fig_FF']


    return P


def _text(value):
    if isinstance(value, bytes):
        return value.decode('utf-8')
    if isinstance(value, np.ndarray) and value.dtype == object:
        flat = []
        for item in value.ravel():
            if isinstance(item, bytes):
                flat.append(item.decode('utf-8'))
            else:
                flat.append(item)
        return np.array(flat, dtype=object).reshape(value.shape)
    return value


def load_sps(path):
    with h5py.File(path, 'r') as h:
        return {name: _text(h[name][()]) for name in h.keys()}


def spike_paths(folder):
    names = [name for name in os.listdir(folder)
             if name.startswith('Sps_') and name.endswith('.h5')]
    def index(name):
        stem = name[len('Sps_'):-len('.h5')]
        return int(stem) if stem.isdigit() else stem
    names.sort(key=index)
    if len(names) == 0:
        raise FileNotFoundError('no Sps_*.h5 in ' + folder)
    return [os.path.join(folder, name) for name in names]


def LoadData(P):

    D = {'Cells':[], 'MATS':[], 'MAT':[], 'STIMS':[], 'REPS':[], 'LKN':[],
         'FG':[], 'CO':[], 'Sess':[], 'Sess_type':[]}

    paths = spike_paths(P['data_path'])
    for path in paths:
        tp = load_sps(path)
        D['Cells'].append(tp['Cells'])
        D['MATS'].append(tp['MATS'])
        D['MAT'].append(tp['MAT'])
        D['STIMS'].append(tp['STIMS'])
        D['REPS'].append(tp['REPS'])
        D['LKN'].append(tp['LKN'])
        D['FG'].append(tp['FG'])
        D['CO'].append(tp['CO'])
        D['Sess'].append(tp['Sess'])
        D['Sess_type'].append(tp['Sess_type'])

    Res = {'D':D}

    return Res

def cal_NC_selectedstim(MAT, FG, ind):

    num_neuron = MAT.shape[0]

    actual_labels = []
    pred_labels = []
    for i in range(num_neuron):

        fg = FG[i, ind, :].flatten()
        neural = MAT[i, ind,  :].flatten().reshape(-1, 1)

        model = SVC(kernel='linear')  # 線形カーネルを使用
        model.fit(neural, fg)  # モデルをデータにフィット
        pred = model.predict(neural)
        actual_labels.append(fg)
        pred_labels.append(pred)


    out={'actual_labels':actual_labels, 'pred_labels':pred_labels}
    return out

def split_lkn_ind(lkn, P):
    lkn = np.asarray(lkn)
    thr = P['lkn_thres']
    return [np.where(lkn < thr)[0], np.where(lkn > thr)[0]]

def kcca_fg_stim_ids(side):
    # same blocks as Variability_GPFA_aka2.py stimulus_selection
    if(side == 'L'):
        starts = [106, 1, 526, 421]
    elif(side == 'R'):
        starts = [316, 211, 736, 631]
    else:
        return None
    ids = []
    for s in starts:
        ids.extend(range(s, s + 105))
    return np.array(ids, dtype=int)

def stim_keep_ind(stims, sess_type, P):
    stims = np.asarray(stims)
    side = P.get('fg_stim_side', '')
    if(side in ('L', 'R') and sess_type == 'FG'):
        ids = kcca_fg_stim_ids(side)
        return np.where(np.isin(stims.astype(int), ids))[0]
    return np.arange(len(stims))

def select_lkn_ind(stims, lkn, sess_type, P):
    keep = stim_keep_ind(stims, sess_type, P)
    sub = split_lkn_ind(np.asarray(lkn)[keep], P)
    return [keep[sub[0]], keep[sub[1]]]

def ShowFig_CohensD(R, P):

    num_sess = len(R['D']['Sess'])

    cohenARR = [[], []]
    for i in range(num_sess):
        num_cell = len(R['D']['Cells'][i])

        ind=select_lkn_ind(R['D']['STIMS'][i], R['D']['LKN'][i], R['D']['Sess_type'][i], P)

        sp = (R['D']['MAT'][i] <= P['data_duration'][1]) * (R['D']['MAT'][i] >= P['data_duration'][0])
        sp = np.sum(sp, axis=3)

        for k in range(2):
            s = sp[:, ind[k], :]
            FG = R['D']['FG'][i][:, ind[k], 0]   # same across repeats
            for j in range(num_cell):
                F_index = np.where(FG[j, :] == 'F')[0]
                G_index = np.where(FG[j, :] == 'G')[0]

                F_std = np.std(s[j, F_index, :].flatten())
                G_std = np.std(s[j, G_index, :].flatten())
                F_mean = np.mean(s[j, F_index, :].flatten())
                G_mean = np.mean(s[j, G_index, :].flatten())

                Cohen = np.abs(F_mean - G_mean) / (np.mean([F_std, G_std]))
                cohenARR[k].append(Cohen)

    cohenARR[0]= np.array(cohenARR[0])
    cohenARR[1] = np.array(cohenARR[1])

    colors = P['colors']

    plt.figure(figsize=(6, 5))
    pval = stats.wilcoxon(cohenARR[0], cohenARR[1], nan_policy='omit')
    plt.hist(cohenARR[0], bins=15, range=(0, 1),  color=colors[0], alpha=0.2, label='low')
    plt.hist(cohenARR[1], bins=15, range=(0, 1),  color=colors[1], alpha=0.2, label='high')
    plt.axvline(np.nanmean(cohenARR[0]), color=colors[0], linewidth=1.5)
    plt.axvline(np.nanmean(cohenARR[1]), color=colors[1], linewidth=1.5)
    plt.xlabel('cohens D')
    plt.ylabel('# of observation n='+ str(cohenARR[0].shape[0]))
    plt.legend()
    plt.title('abs cohens D(mean={0:2.3f}/{1:2.3f})(p={2:2.3e})'.format(np.nanmean(cohenARR[0]), np.nanmean(cohenARR[1]), pval.pvalue))

    plt.tight_layout()
    plt.savefig(P['output_path']+'s_single_Fig_CohensD.pdf')

    return

def ShowFig_NCPC(R, P):

    num_sess = len(R['D']['Sess'])

    Acc_high=[]
    Acc_low=[]
    for i in range(num_sess):
        print(i)
        ind = select_lkn_ind(R['D']['STIMS'][i], R['D']['LKN'][i], R['D']['Sess_type'][i], P)
        num_cells = len(R['D']['Cells'][i])
        tp0 = cal_NC_selectedstim(R['D']['MATS'][i], R['D']['FG'][i], ind[0])
        tp1 = cal_NC_selectedstim(R['D']['MATS'][i], R['D']['FG'][i], ind[1])

        num_stim_0 = len(ind[0])
        num_stim_1 = len(ind[1])
        acc_high = np.zeros([num_cells])
        acc_low = np.zeros([num_cells])
        for j in range(num_cells):
            acc_low[j] = np.sum(tp0['actual_labels'][j]==tp0['pred_labels'][j])/tp0['actual_labels'][j].shape[0]
            acc_high[j] = np.sum(tp1['actual_labels'][j]==tp1['pred_labels'][j])/tp1['actual_labels'][j].shape[0]

        Acc_high.extend(acc_high)
        Acc_low.extend(acc_low)

    #############################################
    # figure 0 scatter plots  regardless of cells
    #############################################
    plt.figure(figsize=(5, 10))
    plt.subplot(2,1,1)
    plt.scatter(Acc_low, Acc_high, c='black', alpha = 0.1 )
    plt.xlabel('NC for low PC stim')
    plt.ylabel('NC for high PC stim')
    plt.xlim(0,1)
    plt.ylim(0, 1)
    plt.plot([0,1], [0,1], color='black', alpha = 0.5)
    Acc_low = np.asarray(Acc_low, dtype=float)
    Acc_high = np.asarray(Acc_high, dtype=float)
    pval = stats.wilcoxon(Acc_low, Acc_high, nan_policy='omit')
    plt.title('Low-PC vs High-PC (mean={0:2.3f}/{1:2.3f}, p={2:2.3g}, n={3:d})'.format(
        np.nanmean(Acc_low), np.nanmean(Acc_high), pval.pvalue, len(Acc_high)))

    plt.subplot(2,1,2)
    plt.hist(Acc_high, bins=20, range=(0, 1), color='red', alpha = 0.5)
    plt.hist(Acc_low, bins=20, range=(0, 1), color='blue', alpha=0.5)
    plt.axvline(np.nanmean(Acc_low), color='blue', linewidth=1.5)
    plt.axvline(np.nanmean(Acc_high), color='red', linewidth=1.5)
    plt.xlim(0, 1)

    plt.tight_layout()
    plt.savefig(P['output_path']+'s_single_Fig_NCPC.pdf')


    return

def ShowFig_FF(R, P):

    num_sess = len(R['D']['Sess'])
    dur = (P['data_duration'][1] - P['data_duration'][0]) / 1000.0
    FF = [[], []]
    FR = [[], []]
    for i in range(num_sess):
        ind = select_lkn_ind(R['D']['STIMS'][i], R['D']['LKN'][i], R['D']['Sess_type'][i], P)
        s = (R['D']['MAT'][i] <= P['data_duration'][1]) * (R['D']['MAT'][i] >= P['data_duration'][0])
        s = np.sum(s, axis=3)
        num_cell = s.shape[0]
        for k in range(2):
            for j in range(num_cell):
                if(len(ind[k]) == 0):
                    FF[k].append(np.nan)
                    FR[k].append(np.nan)
                    continue
                FR[k].append(np.mean(s[j, ind[k], :]) / dur)
                vals = []
                for n in ind[k]:
                    c = s[j, n, :]
                    m = np.mean(c)
                    if(m > 0):
                        vals.append(np.var(c) / m)
                if(len(vals) > 0):
                    FF[k].append(np.nanmean(vals))
                else:
                    FF[k].append(np.nan)

    FF[0] = np.array(FF[0], dtype=float)
    FF[1] = np.array(FF[1], dtype=float)
    FR[0] = np.array(FR[0], dtype=float)
    FR[1] = np.array(FR[1], dtype=float)
    colors = P['colors']
    p_ff = stats.wilcoxon(FF[0], FF[1], nan_policy='omit')
    p_fr = stats.wilcoxon(FR[0], FR[1], nan_policy='omit')
    maxval = np.nanmax(np.concatenate([FF[0], FF[1]]))

    plt.figure(figsize=(6, 5))
    plt.hist(FF[0], bins=20, range=(0, maxval), color=colors[0], alpha=0.2, label='low')
    plt.hist(FF[1], bins=20, range=(0, maxval), color=colors[1], alpha=0.2, label='high')
    plt.axvline(np.nanmean(FF[0]), color=colors[0], linewidth=1.5)
    plt.axvline(np.nanmean(FF[1]), color=colors[1], linewidth=1.5)
    plt.xlabel('Fano factor')
    plt.ylabel('# of cells')
    plt.legend()
    plt.title('Fano factor (mean={0:2.3f}/{1:2.3f}, p={2:2.3g}, n={3:d})\nmean rate (mean={4:2.2f}/{5:2.2f} Hz, p={6:2.3g})'.format(
        np.nanmean(FF[0]), np.nanmean(FF[1]), p_ff.pvalue, len(FF[0]),
        np.nanmean(FR[0]), np.nanmean(FR[1]), p_fr.pvalue))
    plt.tight_layout()
    plt.savefig(P['output_path']+'s_single_Fig_FF.png')

    return

if __name__ == '__main__':
    print("Start if __name__ == '__main__'")
    print('call func()')

    P = SetParam()
    D = LoadData(P)

    if ('Fig_CohensD' in P['Figs']):
        ShowFig_CohensD(D, P)
    if ('Fig_NCPC' in P['Figs']):
        ShowFig_NCPC(D, P)
    if ('Fig_FF' in P['Figs']):
        ShowFig_FF(D, P)