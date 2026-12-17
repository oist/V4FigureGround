import numpy as np

# using stimulus information in R(GPFA results), extract curvature values in S_info
def StimAnalysis_curve(R, S_info, P):
    # curvature

    S = S_info['S']
    S_curve = S_info['S_curve']

    stims = R[0]['S']['stims'][0][R[0]['inds']]  # stimulus ID in BO session
    stims_m = R[0]['S']['stims_m'][0][R[0]['inds']]  # mirror stimulus ID in BO session
    lkn = R[0]['S']['lkn'][0][R[0]['inds']]

    # find curvature for each stim
    num_stim = len(stims)
    max_abs_curvature = np.zeros([num_stim])
    mean_abs_curvature = np.zeros([num_stim])
    median_abs_curvature = np.zeros([num_stim])
    median_curvature = np.zeros([num_stim])

    orientation = np.zeros([num_stim])
    closure = np.zeros([num_stim])
    normalized_symmetry = np.zeros([num_stim])

    max_curve_orientation=np.zeros([num_stim])

    all_curvatre = []
    all_curvature_err = []
    all_curvature_orientation =[]
    all_curvature_arclen=[]
    # sorted() の結果は Python の list。配列にしてから比べる。
    curve_index = np.asarray(S_curve['index'])
    for j in range(num_stim):
        # ind is index of target stim in the dataframe S (when BO is selected)
        ind = S.loc[(S['session_type'] == 'BO') & (S['stimulus_ID'] == stims[j])].index[0]
        crvindex = int(np.flatnonzero(curve_index == ind)[0]) # index in S_curve

        curves = S_curve['Curves'][crvindex]['curvature_F'].values
        max_abs_curvature[j] = np.max(np.abs(curves))
        tpind = np.argmax(np.abs(curves))
        mean_abs_curvature[j] = np.mean(np.abs(curves))
        median_abs_curvature[j] = np.median(np.abs(curves))
        median_curvature[j] = np.median(curves)
        closure[j] = S['closure'][ind]
        normalized_symmetry[j] = S['normalized_symmetry_strength'][ind]
        tp0 = np.where(curves > 0)[0].shape[0]
        tp1 = np.where(curves < 0)[0].shape[0]

        all_curvatre.append(curves)
        all_curvature_err.append(S_curve['Curves'][crvindex]['error'].values)
        all_curvature_orientation.append(S_curve['Curves'][crvindex]['orientation'].values)
        all_curvature_arclen.append(S_curve['Curves'][crvindex]['arc_length'].values)
        orientation[j] = S['orientation'][ind]
        max_curve_orientation[j] = S_curve['Curves'][crvindex]['orientation'].values[tpind]

    Res = {'stims': stims, 'stims_m': stims_m, 'lkn': lkn, 'orientation': orientation,
           'max_abs_curvature': max_abs_curvature, 'mean_abs_curvature': mean_abs_curvature,
           'median_abs_curvature': median_abs_curvature, 'median_curvature': median_curvature,
           'closure': closure, 'normalized_symmetry': normalized_symmetry,
           'all_curvature': all_curvatre, 'all_curvature_err': all_curvature_err,
           'all_curvature_orientation':all_curvature_orientation,
           'all_curvature_arclen':all_curvature_arclen,
           'max_curve_orientation':max_curve_orientation}


    return Res

# using stimulus information in R(GPFA results), extract gabor energy values in S_info
def StimAnalysis_orientation(R, S_info, P):
    # orientation

    S = S_info['S']
    S_ori_energy = S_info['S_ori']['energy']
    ori_dimension = np.where(S_info['S_ori']['gabor_dimension']=='orientation')[0][0]
    oris = S_info['S_ori']['gabor_orientation']
    ori_scale = S_info['S_ori']['gabor_scale']
    num_ori_scale = ori_scale.shape[0]

    stims = R[0]['S']['stims'][0][R[0]['inds']]  # stimulus ID in BO session
    stims_m = R[0]['S']['stims_m'][0][R[0]['inds']]  # mirror stimulus ID in BO session
    lkn = R[0]['S']['lkn'][0][R[0]['inds']]

    # find curvature for each stim
    num_stim = len(stims)
    max_ori = np.zeros([num_stim])
    max_ori_cos = np.zeros([num_stim])
    max_ori_arr = np.zeros([num_stim, num_ori_scale])
    all_energy = []

    for j in range(num_stim):
        # ind is index of target stim in the dataframe S (when BO is selected)
        ind = S.loc[(S['session_type'] == 'BO') & (S['stimulus_ID'] == stims[j])].index[0]
        # orientation index is same as S
        energy = S_ori_energy[ind]
        tp = np.argmax(energy, axis =ori_dimension) # array of max energy index across scale
        val, counts = np.unique(tp, return_counts=True) # numbe of each
        max_ori[j] = oris[val[np.argmax(counts)]]
        max_ori_arr[j,:] = oris[tp]
        max_ori_cos[j] = np.sin(np.radians(max_ori[j])*2)
        all_energy.append(energy)

    Res = {'stims': stims, 'stims_m': stims_m, 'lkn': lkn,
           'max_ori': max_ori, 'max_ori_arr': max_ori_arr,
           'max_ori_cos':max_ori_cos, 'oris':oris, 'scale':ori_scale,
           'all_energy':all_energy}

    return Res

