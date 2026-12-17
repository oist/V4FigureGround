#!/usr/bin/env python
# -*- coding: utf-8 -*-
# LoadV4Data.py
#
#


# general
import h5py
import pandas as pd

def Load_ListOfStimuli(Fname):

    with h5py.File(Fname , "r") as h5:
        names=list(h5.keys())

        # retrieve easy array entries
        R = pd.DataFrame()
        for i in range(len(names)):

            if(isinstance (h5[names[i]], h5py.Dataset)):

                R[names[i]]=getHdfData_array(h5, names[i])


    return R

def Load_ListOfStimuli_curve(Fname):

    with h5py.File(Fname , "r") as h5:
        names=list(h5.keys())

        # retrieve easy array entries
        R = pd.DataFrame()
        for i in range(len(names)):

            if(isinstance (h5[names[i]], h5py.Dataset)):

                R[names[i]]=getHdfData_array(h5, names[i])


    uqarr = sorted(R[~R['ID'].duplicated()]['ID'])
    numID = len(uqarr)
    Out = []
    for i in range(int(numID)):
        tgt = R[R['ID']==uqarr[i]].reset_index(drop=True)
        Out.append(tgt)

    Res = {'Curves':Out, 'index':uqarr}

    return Res

def Load_ListOfStimuli_gabor(Fname):
    R={}
    with h5py.File(Fname , "r") as h5:
        names=list(h5.keys())

        for i in range(len(names)):

            if(names[i]=='energy'):
                R[names[i]]=[]
                IDs = list(h5[names[i]].keys())
                for j in range(len(IDs)):
                    tp=getHdfData_array(h5[names[i]], IDs[j])
                    R[names[i]].append(tp)

            else:
                if (isinstance(h5[names[i]], h5py.Dataset)):
                    R[names[i]] = getHdfData_array(h5, names[i])

    return R

def getHdfData_array(f, name):

    try:
        f[name].asstr()

    except:
        Res = f[name][:]

    else:
        Res = f[name].asstr()[:]

    return Res.squeeze()

if __name__ == '__main__':
    print("Start if __name__ == '__main__'")
    print('call func()')
