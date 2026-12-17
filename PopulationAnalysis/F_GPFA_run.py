#!/usr/bin/env python
# -*- coding: utf-8 -*-
# modifiend from F_Variability_GPFA_run.py
#
# perform svGPFA
# output joblib file

# general
import numpy as np
import joblib
import h5py
import sys
import os
import time
from datetime import datetime
from scipy.signal import find_peaks

# if svGPFA is not imported, try this to check python path
#import sys;print(sys.prefix);print(sys.path)

import svGPFA.stats.kernels
import svGPFA.stats.svGPFAModelFactory
import svGPFA.stats.svEM
import svGPFA.stats.expectedLogLikelihood as svGPFA_ell
import svGPFA.utils.miscUtils
import svGPFA.utils.initUtils
import svGPFA.plot.plotUtilsPlotly
import torch
import svGPFA_initutils
import svGPFA_miscutils

sys.path.append(os.path.join(os.path.dirname(__file__), '../general'))

import LoadV4Data



def SetParam():
    prefix = '/home/Analysis/'
    P = {'': ''}
        
    if(torch.cuda.is_available()):
        P['device'] = torch.device("cuda")
        print('cuda is available')

    else:
        P['device'] = torch.device("cpu")


    # ----------------------------------------------------------------------
    # info about original data              ------------------------------
    # ----------------------------------------------------------------------
    # Filled_VisualResponsive_FGselective
    P['data_path'] = prefix + '/Data/RecordingData/Spikes/'  # Sps_*.h5
    P['data_folder'] = prefix + '/Data/RecordingData/'  # stimulus information

    P['output_path'] = prefix +'/TestOut/'
    P['output_name'] = 'out'

    # ----------------------------------------------------------------------
    # info about stimulus selection           ------------------------------
    # -------------------------------------------------------------------
    P['sessions'] = []  # if [], every Sps_*.h5 in data_path; otherwise those indices

    # Specific for this database 
    P['session_types']=['BO', 'FG']
    P['stimulus_selection'] = [[211, 316,421, 526],[106, 1, 526,421]]# L
    P['stimulus_selection_n'] = 105

    P['data_duration'] = [0.0, 0.25] # negative time is already removed in Sps_all.joblib
    P['lkn_num'] = []  # []: all stim
    P['lkn_name'] = ['low', 'high'] # lkn is Perceptual Consistency values


    # ----------------------------------------------------------------------
    # svGPFA settings          ------------------------------
    # ----------------------------------------------------------------------
    P['GPFA']={}
    # parameters to determine the shape of model
    P['GPFA']['n_latents'] = 5  # of latent variables, adjust as needed
    P['GPFA']['n_ind_points'] = [8]*P['GPFA']['n_latents']  #$  # of inducing points trial/condition specific?? (need # of latents)


    P['GPFA']['mean0_distribution']='normal' #$  #'normal' or 'uniform' or 'fix'
    P['GPFA']['mean0_distribution_params'] = [0.0, 20.0] #$   #mean and std for normal, lb and ub for uniform, value for fix
    P['GPFA']['cov0_distribution'] = 'fix' #$
    P['GPFA']['cov0_distribution_params'] = [1e-2] #$  # diag value for fix


    P['GPFA']['c0_distribution'] = 'normal' #$  # normal or fix
    P['GPFA']['c0_distribution_params'] = [0.0, 1.0]  #$ # if normal, [loc, scale, seed(optional)]
    P['GPFA']['d0_distribution'] = 'normal' #$
    P['GPFA']['d0_distribution_params'] =  [0.0, 1.0]   #$ # if normal, [loc, scale, seed(optional)]

    P['GPFA']['k_types'] = ["exponentialQuadratic"]*P['GPFA']['n_latents'] #$ #  need number of latents
    # "exponentialQuadratic" or "periodic"
    P['GPFA']['k_types_params'] = [[1.0]]*P['GPFA']['n_latents']  #$ # if exponentialQuadratic, lengthscale, if periodic, period


    P['GPFA']['ind_point_locs_distribution'] = ['equidistance']*P['GPFA']['n_latents'] #$ # need # of latents, 'fix' or 'equidistance'
    P['GPFA']['ind_point_locs_distribution_params'] = [[0.98, 0.99, 0.1, 0.11, 0.12, 0.13, 0.14, 0.15]]*P['GPFA']['n_latents'] #$ # if fix, all the points should be given



    # Optimizer settings that reached the earlier fits through
    # getDefaultParamsDict. add_optim_params copies this block into
    # spec["optim_params"], which getOptimParams reads.
    P['GPFA']['n_quad'] = 10  # quadrature points
    P['GPFA']['prior_cov_reg_param'] = 1e-3
    
    P['GPFA']['optim_method'] = "ecm"  # "ecm" or "mecm"
    P['GPFA']['em_max_iter'] = 30
    P['GPFA']['lengthscale'] = 1.0

    
    P['GPFA']['estep_estimate'] = True
    P['GPFA']['estep_max_iter'] = 20
    P['GPFA']['estep_lr'] = 1.0
    P['GPFA']['estep_tolerance_grad'] = 1e-7
    P['GPFA']['estep_tolerance_change'] = 1e-9
    P['GPFA']['estep_line_search_fn'] = "strong_wolfe"
    
    P['GPFA']['mstep_embedding_estimate'] = True
    P['GPFA']['mstep_embedding_max_iter'] = 20
    P['GPFA']['mstep_embedding_lr'] = 1.0
    P['GPFA']['mstep_embedding_tolerance_grad'] = 1e-7
    P['GPFA']['mstep_embedding_tolerance_change'] = 1e-9
    P['GPFA']['mstep_embedding_line_search_fn'] = "strong_wolfe"
    
    P['GPFA']['mstep_kernels_estimate'] = True
    P['GPFA']['mstep_kernels_max_iter'] = 20
    P['GPFA']['mstep_kernels_lr'] = 1.0
    P['GPFA']['mstep_kernels_tolerance_grad'] = 1e-7
    P['GPFA']['mstep_kernels_tolerance_change'] = 1e-9
    P['GPFA']['mstep_kernels_line_search_fn'] = "strong_wolfe"
    
    P['GPFA']['mstep_indpointslocs_estimate'] = True
    P['GPFA']['mstep_indpointslocs_max_iter'] = 20
    P['GPFA']['mstep_indpointslocs_lr'] = 1.0
    P['GPFA']['mstep_indpointslocs_tolerance_grad'] = 1e-7
    P['GPFA']['mstep_indpointslocs_tolerance_change'] = 1e-9
    P['GPFA']['mstep_indpointslocs_line_search_fn'] = "strong_wolfe"
    
    P['GPFA']['verbose'] = True

    P['GPFA']['sdf']=[0.001, 0.005] # bin and std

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


def spike_paths(folder, sessions):
    if len(sessions) == 0:
        names = [name for name in os.listdir(folder)
                 if name.startswith('Sps_') and name.endswith('.h5')]
        def index(name):
            stem = name[len('Sps_'):-len('.h5')]
            return int(stem) if stem.isdigit() else stem
        names.sort(key=index)
        if len(names) == 0:
            raise FileNotFoundError('no Sps_*.h5 in ' + folder)
        return [os.path.join(folder, name) for name in names]
    return [os.path.join(folder, 'Sps_' + str(i) + '.h5') for i in sessions]


def LoadData(P):

    S = LoadV4Data.Load_ListOfStimuli(P['data_folder'] + 'ListOfStimuliAndPC.h5')

    paths = spike_paths(P['data_path'], P['sessions'])

    D = {'Cells': [], 'MATS': [], 'MAT': [], 'STIMS': [], 'REPS': [], 'LKN': [],
         'FG': [], 'CO': [], 'Sess': [], 'Sess_type': []}

    for i in range(len(paths)):
        tp = load_sps(paths[i])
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

        print('num_neurons = '+str(len(D['Cells'][i])))

    Res = {'D': D, 'S':S}

    return Res

def get_lkn_ind(D, ratio):

    lkn = D['lkn'][0]

     # treat ratio or number
    if(len(ratio)==0):
        tp = np.argsort(lkn)
        half = int(len(lkn)/2)
        tgtind = [tp[0:half],tp[half:]]

    else:
        if(ratio[0]<1):
            num_ind = np.array(np.round(np.array(ratio)*len(lkn)), dtype=int)
        else:
            num_ind = ratio

        ind = np.argsort(lkn)
        rind = ind[::-1]

        mind = D['stims_m_ind'][ind]
        rmind = D['stims_m_ind'][rind]

        # make both mirror and original is included
        tp_low = []
        ct = 0
        while(len(tp_low)<num_ind[0]):# lows
            if(ind[ct] in tp_low):
                ct =ct+1
            else:
                tp_low.append(ind[ct])
                tp_low.append(mind[ct])
                ct=ct+1

        tp_high = []
        ct = 0
        while(len(tp_high)<num_ind[0]):# lows
            if(rind[ct] in tp_high):
                ct =ct+1
            else:
                tp_high.append(rind[ct])
                tp_high.append(rmind[ct])
                ct=ct+1

        tgtind = [tp_low, tp_high]

    return tgtind

def createStimulusArr(D, P):

    #################################
    # create array for stim ID to use
    #################################
    stims = [[],[]]
    for i in range(2): # bo and fg
        for j in range(len(P['stimulus_selection'][i])):
            stims[i].extend(list(np.array(range(P['stimulus_selection_n']))+P['stimulus_selection'][i][j]))
        stims[i]=np.array(stims[i], dtype = int)

    #################################
    # get info about mirror pair
    #################################
    stims_m=[np.zeros([len(stims[0])], dtype = int),np.zeros([len(stims[1])], dtype = int)]
    for k in range(2):# bo and fg
        df = D['S'][D['S']['session_type']== P['session_types'][k]]
        for i in range(len(stims[k])):
            if(np.isnan( df[df['stimulus_ID']==stims[k][i]]['mirror'].values[0])):
                stims_m[k][i]=-1
            else:
                stims_m[k][i] = df[df['stimulus_ID']==stims[k][i]]['mirror'].values[0]


    #################################
    # get info about likeness
    #################################
    lkn =[np.zeros([len(stims[0])]),np.zeros([len(stims[1])])]
    for k in range(2):# bo and fg
        df = D['S'][D['S']['session_type']== P['session_types'][k]]
        for i in range(len(stims[k])):
            lkn[k][i]=(df[df['stimulus_ID']==stims[k][i]]['FG_likeness'].values[0])


    #################################
    # get index for BO and FG
    #################################
    stim_inds = [np.zeros([len(stims[0])], dtype=int), np.zeros([len(stims[1])], dtype=int)]
    for k in range(2): # BO and FG
        index = D['D']['Sess_type'].index(P['session_types'][k])
        stimIDs = D['D']['STIMS'][index]
        for i in range(len(stims[k])):
            stim_inds[k][i] = np.where(stimIDs == stims[k][i])[0][0]



    #################################
    # info about index of mirror in BO ordering == FG ordering
    #################################
    stims_m_ind = np.zeros([len(stims[0])], dtype = int)
    for k in range(len(stims[0])):
        stims_m_ind[k] = np.where(stims_m[0][k] == stims[0])[0][0]


    R = {'stims':stims,'stims_m':stims_m, 'stim_inds':stim_inds, 'lkn':lkn, 'stims_m_ind':stims_m_ind}

    return R

def reformatSP(sp, sp_sum,  stiminds, P):

    num_sess = len(sp)
    num_stim = len(stiminds)

    ###############################
    # get num_neuron
    ###############################
    dd_sec = [P['data_duration'][0] * 1000, P['data_duration'][1] * 1000]

    neurons = []
    for i in range(num_sess):
        # check at least one spike for a neuron for target trials (low, and high lkn)
        flg = (dd_sec[0] <= sp[i][:, stiminds, :, :]) * (sp[i][:, stiminds, :, :] < dd_sec[1])
        flg = np.sum(np.sum(np.sum(flg, axis=3), axis=2), axis=1)
        neurons.append(np.where(flg > 0)[0])



    Res = []
    # number of trials = nm_stim x num_rep
    for j in range(num_stim):
        # number of lkn selected indices of stimuli(84)
        tp=[]
        for m in range(num_sess): # (10)
            for i in range(len(neurons[m])):
                ind0 = np.where(dd_sec[0]<=sp[m][neurons[m][i], stiminds[j], :, :].flatten())
                ind1 = np.where(sp[m][neurons[m][i], stiminds[j], :, :].flatten() < dd_sec[1])
                tgtind  = np.intersect1d(ind0, ind1)
                tgt_spikes  = sp[m][neurons[m][i], stiminds[j], :, :].flatten()[tgtind]

                if(len(tgt_spikes)==0):
                    tp.append(torch.tensor([], dtype=torch.float32))
                else:
                    tp.append(torch.tensor(np.array(tgt_spikes)/1000, dtype=torch.float32))  #change to sec

        Res.append(tp)


    return Res

def PreProcess(D,  P):

    num_sess = len(D['D']['Sess'])

    #################################
    # create Stimulus Array to use that matches both BO and FG stims
    #################################
    S = createStimulusArr(D, P)


    #################################
    # cat all session data  for BO and FG session
    #################################
    sp = []
    sp_count =[]
    for i in range(num_sess):
        if (D['D']['Sess_type'][i] == P['session_types'][0]):
            type = 0
        elif (D['D']['Sess_type'][i] == P['session_types'][1]):
            type = 1

        tgt = D['D']['MAT'][i]
        tgt = tgt[:, S['stim_inds'][type], :, :]
        sp.append(tgt)

        tgt = D['D']['MATS'][i]
        tgt = tgt[:, S['stim_inds'][type],  :]
        sp_count.append(tgt)
    # here, all the stimuli is included

    #################################
    # stimuli to select and use
    #################################
    inds = get_lkn_ind(S, P['lkn_num'])  # here, mirror and  original for low and high  is taken    # S['lkn'][0]=S['lkn'][1]
    inds_names = [P['lkn_name'][0]] * len(inds[0]) + [P['lkn_name'][1]] * len(inds[1])
    inds = np.concatenate([inds[0], inds[1]])

    sel_stims = [S['stims'][0][inds], S['stims'][1][inds]] # stim names in BO


    #################################
    # remove unused stimuli and reformat (make repeat sum) of  sp
    # to spikes_times format
    #################################
    spikes_times = reformatSP(sp, sp_count, inds, P)


    if(len(spikes_times)>0):
        n_neurons = len(spikes_times[0])
        n_trials = len(spikes_times)

        trials_start_times = [P['data_duration'][0]] * n_trials
        trials_end_times = [P['data_duration'][1]] * n_trials

        R={'spikes_times':spikes_times, 'n_neurons':n_neurons, 'n_trials':n_trials, 'inds':inds,
           'inds_names':inds_names, 'trials_start_times':trials_start_times,
           'trials_end_times':trials_end_times, 'sel_stims':sel_stims, 'S':S}

    else:
        R=[]

    return R

def add_variational_params(specs, data_info, P):

    num_trials = data_info['n_trials']
    num_latents = P['GPFA']['n_latents']
    n_ind_points = P['GPFA']['n_ind_points']


    #####    #####
    # means
    if(P['GPFA']['mean0_distribution']=='normal'):
        meanval = P['GPFA']['mean0_distribution_params'][0]
        stdval = P['GPFA']['mean0_distribution_params'][1]
        var_mean0 = [torch.normal(mean=meanval, std=stdval,
                                  size=(num_trials, n_ind_points[k], 1),
                                  dtype=torch.double, device = P['device'])
                     for k in range(num_latents)]

    elif(P['GPFA']['mean0_distribution']=='uniform'):
        lowval = P['GPFA']['mean0_distribution_params'][0]
        highval = P['GPFA']['mean0_distribution_params'][1]
        var_mean0 = [torch.rand(  size=(num_trials, n_ind_points[k], 1),
                                  dtype=torch.double, device = P['device'])*(highval-lowval)+ lowval
                     for k in range(num_latents)]

    elif(P['GPFA']['mean0_distribution']=='fix'):
        var_mean0 =[torch.ones(
            size=(num_trials, n_ind_points[k], 1),
            dtype=torch.double,
            device=P['device']
        )*P['GPFA']['mean0_distribution_params'][0] for k in range(num_latents)]


    # covs
    if (P['GPFA']['cov0_distribution'] == 'fix'):
        diagoval = P['GPFA']['cov0_distribution_params'][0]
        var_cov0 = [[] for r in range(num_latents)]
        for k in range(num_latents):
            var_cov0[k] = torch.empty((num_trials, n_ind_points[k], n_ind_points[k]),
                                      dtype=torch.double, device = P['device'])
            for r in range(num_trials):
                var_cov0[k][r, :, :] = (torch.eye(n_ind_points[k],
                                                 dtype=torch.double, device = P['device']) * diagoval)

    specs["variational_params0"] = {"variational_mean0": var_mean0,
                                    "variational_cov0": var_cov0}

    return specs

def add_embedding_params(spec, data_info, P):

    num_latents = P['GPFA']['n_latents']
    num_neurons = data_info['n_neurons']

    # means
    if(P['GPFA']['c0_distribution']=='normal'):
        c0 =  torch.normal(mean=P['GPFA']['c0_distribution_params'][0],
                           std=P['GPFA']['c0_distribution_params'][1],
                           size=(num_neurons, num_latents), dtype=torch.double).to(P['device'])

    if(P['GPFA']['d0_distribution']=='normal'):
        d0 = torch.normal(mean=P['GPFA']['d0_distribution_params'][0],
                          std=P['GPFA']['d0_distribution_params'][1],
                          size=(num_neurons, 1),dtype=torch.double).to(P['device'])

    spec["embedding_params0"]["c0"] = c0
    spec["embedding_params0"]["d0"] = d0

    return spec

def add_kernel_params(spec, data_info, P):

    num_latents = P['GPFA']['n_latents']


    k_params0 = []
    for i in range(num_latents):
        k_params0.append(torch.DoubleTensor(P['GPFA']['k_types_params'][i]).to(P['device']))

    # common  params
    spec['kernels_params0']={
                "k_types": P['GPFA']['k_types'],
                "k_params0": k_params0 }


    return spec

def add_indpt_params(spec, data_info, P):

    num_latents = P['GPFA']['n_latents']
    num_indpt = P['GPFA']['n_ind_points']
    num_trials = data_info['n_trials']

    # case the distributions are al equidistance and the number of ind_points are the same,
    if all(item == 'equidistance' for item in P['GPFA']['ind_point_locs_distribution']):
        if len(set(P['GPFA']['n_ind_points'])) == 1:
            spec["ind_points_locs_params0"] = {
                "common_n_ind_points": num_indpt[0],
                "ind_points_locs0_layout": "equidistant",
            }

    else:  # directly give the inducing points
        spec["ind_points_locs_params0"]["ind_points_locs0"]=[]
        tp = spec["ind_points_locs_params0"].pop("ind_points_locs0_layout")
        #tp = spec["ind_points_locs_params0"].pop("n_ind_points")
        for i in range(num_latents):
            if(P['GPFA']['ind_point_locs_distribution'][i]=='fix'):
                indpt_locs = torch.tensor(P['GPFA']['ind_point_locs_distribution_params'][i], dtype = torch.float64).to(P['device'])
                indpt_locs = indpt_locs.unsqueeze(1)
                repeated_tensor = indpt_locs.repeat((num_trials, 1, 1))
                spec["ind_points_locs_params0"]["ind_points_locs0"].append(repeated_tensor)
            elif(P['GPFA']['ind_point_locs_distribution'][i]=='estimate'):
                indpt_locs = torch.tensor( data_info['sp_peaks'], dtype = torch.float64).to(P['device'])
                indpt_locs = indpt_locs.unsqueeze(1)
                repeated_tensor = indpt_locs.repeat((num_trials, 1, 1))
                spec["ind_points_locs_params0"]["ind_points_locs0"].append(repeated_tensor)
            elif(P['GPFA']['ind_point_locs_distribution'][i]=='estimate2'):
                tp_indpt = list(data_info['sp_peaks'])
                tp_indpt.extend(P['GPFA']['ind_point_locs_distribution_params'][i])
                indpt_locs = torch.tensor( tp_indpt, dtype = torch.float64).to(P['device'])
                indpt_locs = indpt_locs.unsqueeze(1)
                repeated_tensor = indpt_locs.repeat((num_trials, 1, 1))
                spec["ind_points_locs_params0"]["ind_points_locs0"].append(repeated_tensor)

            else:
                print('other distribution is not supported !!')
                return

    return spec

def add_optim_params(spec, data_info, P):

    # getOptimParams reads section "optim_params". "optim_params0" is not read.
    spec["optim_params"] = {
        "n_quad": P['GPFA']['n_quad'],
        "prior_cov_reg_param": P['GPFA']['prior_cov_reg_param'],
        "optim_method": P['GPFA']['optim_method'],
        "em_max_iter": P['GPFA']['em_max_iter'],
        "verbose": P['GPFA']['verbose'],

        "estep_estimate": P['GPFA']['estep_estimate'],
        "estep_max_iter": P['GPFA']['estep_max_iter'],
        "estep_lr": P['GPFA']['estep_lr'],
        "estep_tolerance_grad": P['GPFA']['estep_tolerance_grad'],
        "estep_tolerance_change": P['GPFA']['estep_tolerance_change'],
        "estep_line_search_fn": P['GPFA']['estep_line_search_fn'],

        "mstep_embedding_estimate": P['GPFA']['mstep_embedding_estimate'],
        "mstep_embedding_max_iter": P['GPFA']['mstep_embedding_max_iter'],
        "mstep_embedding_lr": P['GPFA']['mstep_embedding_lr'],
        "mstep_embedding_tolerance_grad": P['GPFA']['mstep_embedding_tolerance_grad'],
        "mstep_embedding_tolerance_change": P['GPFA']['mstep_embedding_tolerance_change'],
        "mstep_embedding_line_search_fn": P['GPFA']['mstep_embedding_line_search_fn'],

        "mstep_kernels_estimate": P['GPFA']['mstep_kernels_estimate'],
        "mstep_kernels_max_iter": P['GPFA']['mstep_kernels_max_iter'],
        "mstep_kernels_lr": P['GPFA']['mstep_kernels_lr'],
        "mstep_kernels_tolerance_grad": P['GPFA']['mstep_kernels_tolerance_grad'],
        "mstep_kernels_tolerance_change": P['GPFA']['mstep_kernels_tolerance_change'],
        "mstep_kernels_line_search_fn": P['GPFA']['mstep_kernels_line_search_fn'],

        "mstep_indpointslocs_estimate": P['GPFA']['mstep_indpointslocs_estimate'],
        "mstep_indpointslocs_max_iter": P['GPFA']['mstep_indpointslocs_max_iter'],
        "mstep_indpointslocs_lr": P['GPFA']['mstep_indpointslocs_lr'],
        "mstep_indpointslocs_tolerance_grad": P['GPFA']['mstep_indpointslocs_tolerance_grad'],
        "mstep_indpointslocs_tolerance_change": P['GPFA']['mstep_indpointslocs_tolerance_change'],
        "mstep_indpointslocs_line_search_fn": P['GPFA']['mstep_indpointslocs_line_search_fn'],
    }

    return spec

def send_to_device(data, device):
    # Move tensors onto the requested device.
    if isinstance(data, torch.Tensor):
        return data.to(device)

    # Recurse into dictionaries.
    elif isinstance(data, dict):
        return {key: send_to_device(value, device) for key, value in data.items()}

    # Recurse into lists and tuples.
    elif isinstance(data, (list, tuple)):
        return type(data)(send_to_device(item, device) for item in data)

    # Leave non-tensors unchanged.
    else:
        return data

def _stack_spike_times(self, spikeTimes):
    # The package rebuilds this with torch.tensor(), which creates a CPU tensor.
    # Keep spike times on the input tensor's device, in the same order.
    device = None
    dtype = torch.float32
    for trial in spikeTimes:
        for neuronSpikes in trial:
            if isinstance(neuronSpikes, torch.Tensor):
                device = neuronSpikes.device
                dtype = neuronSpikes.dtype
                break
        if device is not None:
            break

    nTrials = len(spikeTimes)
    stackedSpikeTimes = [[] for _ in range(nTrials)]
    neuronForSpikeIndex = [[] for _ in range(nTrials)]
    for trialIndex in range(nTrials):
        times = [spikeTime
                 for neuronIndex in range(len(spikeTimes[trialIndex]))
                 for spikeTime in spikeTimes[trialIndex][neuronIndex]]
        neurons = [neuronIndex
                   for neuronIndex in range(len(spikeTimes[trialIndex]))
                   for spikeTime in spikeTimes[trialIndex][neuronIndex]]
        if len(times) == 0:
            stackedSpikeTimes[trialIndex] = torch.empty(0, dtype=dtype, device=device)
        elif isinstance(times[0], torch.Tensor):
            stackedSpikeTimes[trialIndex] = torch.stack([t.reshape(()) for t in times])
        else:
            stackedSpikeTimes[trialIndex] = torch.tensor(times, dtype=dtype, device=device)
        neuronForSpikeIndex[trialIndex] = torch.tensor(neurons)
    return stackedSpikeTimes, neuronForSpikeIndex

svGPFA_ell.PointProcessELL._PointProcessELL__stackSpikeTimes = _stack_spike_times

def _get_chol_from_vec(vec, nIndPoints):
    # The package builds chol and tril_indices on CPU.
    # cholVecs live on CUDA, so expand them on vec's device.
    chol = torch.zeros((nIndPoints, nIndPoints), dtype=vec.dtype, device=vec.device)
    trilIndices = torch.tril_indices(nIndPoints, nIndPoints, device=vec.device)
    chol[trilIndices[0, :], trilIndices[1, :]] = vec
    return chol

def _build_covs_from_chol_vecs(cholVecs):
    # Allocate the covariances on the same device as cholVecs.
    # A CPU allocation would split devices again in the later product with Kzz.
    K = len(cholVecs)
    R = cholVecs[0].shape[0]
    covs = [[None] for k in range(K)]
    for k in range(K):
        Pk = cholVecs[k].shape[1]
        nIndPointsK = int((-1 + (1 + 8 * Pk) ** 0.5) / 2)
        covs[k] = torch.empty(
            (R, nIndPointsK, nIndPointsK),
            dtype=cholVecs[k].dtype, device=cholVecs[k].device)
        for r in range(R):
            cholKR = _get_chol_from_vec(vec=cholVecs[k][r, :, 0], nIndPoints=nIndPointsK)
            covs[k][r, :, :] = torch.matmul(cholKR, torch.transpose(cholKR, 0, 1))
    return covs

svGPFA.utils.miscUtils.getCholFromVec = _get_chol_from_vec
svGPFA.utils.miscUtils.buildCovsFromCholVecs = _build_covs_from_chol_vecs

def GetSDF(D, P):

    num_neurons = D['n_neurons']
    num_trials = D['n_trials']
    st = D['trials_start_times'][0]
    en = D['trials_end_times'][0]
    nBin = np.round((en-st)/P['GPFA']['sdf'][0]).astype(int)+1
    Bin = np.linspace(st, en, nBin)
    sigmaval = P['GPFA']['sdf'][1]

    Bin_c = Bin[:-1]+(Bin[1]-Bin[0])/2.0


    FP = np.zeros([ Bin.shape[0]-1])
    Res = []
    for i in range(num_neurons):
        #print(i)
        for j in range(num_trials):
            sp_time = D['spikes_times'][j][i]
            for k in range(len(sp_time)):
                FP[:]= FP[:]+ np.exp(-(Bin_c - np.array(sp_time[k])) ** 2 / (2 * sigmaval ** 2))

        Res.append(Bin_c[np.argmax(FP)])

    Res = np.unique(Res)

    return Res

def Fit(PD, P):


    data_info = {'':''}
    data_info['spikes_times'] = send_to_device(PD['spikes_times'], P['device'])
    data_info['n_neurons'] = PD['n_neurons']
    data_info['n_trials'] = PD['n_trials']
    data_info['trials_start_times'] = send_to_device(PD['trials_start_times'], P['device'])
    data_info['trials_end_times'] = send_to_device(PD['trials_end_times'], P['device'])

    #data_info['sp_peaks']=GetSDF(PD, P)
    if(P['GPFA']['ind_point_locs_distribution'][0]=='estimate'):
        P['GPFA']['n_ind_points']=[len(data_info['sp_peaks'])]*(P['GPFA']['n_latents'])
    elif(P['GPFA']['ind_point_locs_distribution'][0]=='estimate2'):
        P['GPFA']['n_ind_points']=[len(data_info['sp_peaks'])+len(P['GPFA']['ind_point_locs_distribution_params'][0])]*(P['GPFA']['n_latents'])


    ######################
    # set parameters
    ######################

    # here creates default params_spec dictionary
    params_spec = svGPFA_initutils.getDefaultParamsDict(
        n_neurons=data_info['n_neurons'], n_trials=data_info['n_trials'] , n_latents=P['GPFA']['n_latents'],
        em_max_iter=P['GPFA']['em_max_iter'], lengthscale=P['GPFA']['lengthscale'],
        n_ind_points=P['GPFA']['n_ind_points'],
        n_quad=P['GPFA']['n_quad'],
        prior_cov_reg_param=P['GPFA']['prior_cov_reg_param'],
        device = P['device'])


    # add trial specific, trial common, and constant  variational params
    params_spec = add_variational_params(params_spec, data_info, P)

    # add embedding params
    params_spec = add_embedding_params(params_spec, data_info, P)

    # add kernel params
    params_spec = add_kernel_params(params_spec, data_info, P)

    # add inducing point params
    params_spec = add_indpt_params(params_spec, data_info, P)

    # add optimization params
    params_spec = add_optim_params(params_spec, data_info, P)

    # get kernel_types
    params_spec, kernels_types = svGPFA_initutils.getParamsAndKernelsTypes(
        n_trials=data_info['n_trials'], n_neurons=data_info['n_neurons'], n_latents=P['GPFA']['n_latents'],
        trials_start_times=data_info['trials_start_times'],
        trials_end_times=data_info['trials_end_times'],
        dynamic_params_spec=params_spec, device = P['device'])


    # build kernels
    kernels_params0 = params_spec["initial_params"]["posterior_on_latents"]["kernels_matrices_store"][
        "kernels_params0"]
    kernels = svGPFA_miscutils.buildKernels(
        kernels_types=kernels_types, kernels_params=kernels_params0)

    # device issue
    for i in range(len(kernels)):
        kernels[i]._scale = kernels[i]._scale.to(P['device'])

    # create model
    kernelMatrixInvMethod = svGPFA.stats.svGPFAModelFactory.kernelMatrixInvChol
    indPointsCovRep = svGPFA.stats.svGPFAModelFactory.indPointsCovChol
    model = svGPFA.stats.svGPFAModelFactory.SVGPFAModelFactory.buildModelPyTorch(
        conditionalDist=svGPFA.stats.svGPFAModelFactory.PointProcess,
        linkFunction=svGPFA.stats.svGPFAModelFactory.ExponentialLink,
        embeddingType=svGPFA.stats.svGPFAModelFactory.LinearEmbedding,
        kernels=kernels, kernelMatrixInvMethod=kernelMatrixInvMethod,
        indPointsCovRep=indPointsCovRep)

    #print(data_info['spikes_times'][0][0].device)
    #print(params_spec)

    # set parameters to the model
    model.setParamsAndData(
        measurements=data_info['spikes_times'],
        initial_params=params_spec["initial_params"],
        eLLCalculationParams=params_spec["ell_calculation_params"],
        priorCovRegParam=params_spec["optim_params"]["prior_cov_reg_param"])

    ######################
    # fit
    ######################
    # maximize the lower bound
    current_time = datetime.now()
    print(current_time.strftime("%Y-%m-%d %H:%M:%S"))

    svEM = svGPFA.stats.svEM.SVEM_PyTorch()
    tic = time.perf_counter()
    lowerBoundHist, elapsedTimeHist, terminationInfo, iterationsModelParams = \
        svEM.maximize(model=model, optim_params=params_spec["optim_params"],
                      method=params_spec["optim_params"]["optim_method"],
                      out=sys.stdout)
    toc = time.perf_counter()
    print(f"Elapsed time {toc - tic:0.4f} seconds")
    print('fit finished')

    RES = {"lowerBoundHist": lowerBoundHist, "elapsedTimeHist": elapsedTimeHist,
           "terminationInfo": terminationInfo, "iterationModelParams": iterationsModelParams,
           "model": model, "spikes_times": data_info['spikes_times'],
           "n_neurons": data_info['n_neurons'], "n_trials": data_info['n_trials'],
           "trials_start_times": data_info['trials_start_times'],
           "trials_end_times": data_info['trials_end_times'],
           "inds_names": PD['inds_names'],
           "inds": PD['inds'], "sel_stims":PD['sel_stims'],"S":PD['S']}

    return RES

def Cal(D, P):

    PD = PreProcess(D,  P)
    RES = Fit(PD, P)
    RES['sess_type'] = 'ALL'
    RES['session_ind'] = []
    RES['session'] = P['sessions']
    RES['session_name'] = D['D']['Sess']
    RES['P'] = P

    with open(P['output_path'] + '/' + P['output_name'] + '_joblib_sess_All.joblib',
              "wb") as f:
        joblib.dump(RES, f)


    return True

if __name__ == '__main__':
    print("Start if __name__ == '__main__'")
    print('call func()')

    P = SetParam()
    D = LoadData(P)
    R = Cal(D, P)


