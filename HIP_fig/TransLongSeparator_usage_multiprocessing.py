# -*- coding: utf-8 -*-
"""
Created on Mon Aug 22 15:28:23 2022

@author: pc
"""
import os,sys,inspect
sys.path.append(os.getcwd()+"/../neuronVis")
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
import TransLongSeparator as TLS
import time
import numpy as np
import copy
import IONData
import nrrd
import BrainRegion as BR 
import pickle
import pandas as pd 
import seaborn	as sns
from matplotlib import cm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
import multiprocessing


def do():
    tls = TLS.TransLongSeparator()
    routeFile = 'all_files/all_CA3_df_21_points.pkl'
    dirName, routes, somaInd, terminalRegion, neuronId = tls.loadRoute(routeFile)
    # targList0 = np.array(np.where(np.asarray(terminalRegion)=='CA3'))
    # targList1 = np.array(np.where(np.asarray(terminalRegion)=='CA1'))
    # targList2 = np.array(np.where(np.asarray(terminalRegion)=='CA2'))
    # targList = np.concatenate((targList0, targList1, targList2),axis=1)
    # targList = targList0
    # routes_ = list(np.asarray(routes)[targList])
    # somaInd_ = list(np.asarray(somaInd)[targList])
    # neuronId_ = list(np.asarray(neuronId)[targList])
    # routes_ = list(np.asarray(routes)[np.where(np.asarray(terminalRegion)=='CA3')])
    # somaInd_ = list(np.asarray(somaInd)[np.where(np.asarray(terminalRegion)=='CA3')])
    # neuronId_ = list(np.asarray(neuronId)[np.where(np.asarray(terminalRegion)=='CA3')])
    # routes__ = list(np.asarray(routes_)[np.where(np.asarray(somaInd_)<50)])
    # neuronId__ = list(np.asarray(neuronId_)[np.where(np.asarray(somaInd_)<50)])
    # routes__ = routes_[0]; neuronId__ = neuronId_[0]
    # routes___ = list(np.asarray(routes__)[np.where(np.asarray(neuronId__)==neuronId__[100])])
    
    # In[0]
    # neuronSet = sorted(set(neuronId__))
    neuronSet = sorted(set(neuronId))
    
    neuronList = []
    for n in neuronSet:
        neuronid = {}
        neuronid['sampleid'],neuronid['name'] = str.split(n,'_')
        neuronid['name'] = neuronid['name']+'.swc'
        neuronList.append(neuronid)
        
    iondata = IONData.IONData()
    _,FP = iondata.getAnnotation()
    annotation, _ = nrrd.read(FP)
    
    br = BR.BrainRegion()
    br.praseJson()
    subRegion = br.getRegionList('CA3')
    subRegionID = []
    for sub_ in subRegion:
        subRegionID.append(sub_[-1]) 
    # In[0-1]  T-L_index
    df = pd.DataFrame(0, index=range(len(neuronList)), columns=range(100+1))
    jj = 0
    for neuron in neuronList[:10]:
        tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name']) 
        routesRaw = []
        for p in tree.terminals: 
            if p.x > 13200 or p.y > 8000 or p.z > 11400 or p.type == 3:
                continue
            # regionID = annotation[int(p.x/10),int(p.y/10),int(p.z/10)]
            # if regionID in subRegionID:
            if tree.root.z < 5700: # mirror to right
                p.xyz[2] = 11400 - p.xyz[2]  
                p.z = 11400 - p.z
            routeRaw = []
            while p.parentIndex != -1:
                if p.z > 5700:
                    regionID = annotation[int(p.x/10),int(p.y/10),int(p.z/10)]
                    if regionID in subRegionID:
                        routeRaw.extend(p.xyz)
                p = p.parent 
            routeRaw.extend(p.xyz) # include soma
            routesRaw.append(routeRaw)
        startT = time.time()
        edges0, edges1, edges0_, edges1_, ang_, _, _, _, _, _,TransC,LongC,axisInd = tls.seperateRoute(routesRaw)
        endT0 = time.time()
        print('\nRoute num:',len(ang_),'='*5,'Time:',endT0 - startT,'s','Neuron No.:',jj,'\n')
        axisIndArray = np.asarray(axisInd)
        temp = axisIndArray.flatten()
        if np.shape(temp)[0] == np.shape(axisIndArray)[0]:
            temp = axisIndArray.sum()    
        axisIndSet = sorted(set(list(temp)))
        T_L_index = []
        for ind in axisIndSet:
            TS = 0; LS = 0
            for ii in range(len(axisInd)):
                ii_ind = np.asarray(np.where(np.asarray(axisInd[ii])==ind))
                if np.shape(ii_ind)[1] != 0:
                    TS += sum(np.asarray(TransC[ii])[ii_ind][0])
                    LS += sum(np.asarray(LongC[ii])[ii_ind][0])
            T_L_index.append((TS-LS)/(TS+LS))
        
        df.loc[jj,axisIndSet] = T_L_index
        somaLoc = []
        for ii in range(len(axisInd)):
            if axisInd[ii]:
                somaLoc.append(axisInd[ii][-1])  
        df.loc[jj, 100] = np.median(np.asarray(somaLoc))
        jj += 1
    with open(dirName+routeFile+'_/'+'T-L_index.pkl','wb') as f:
        pickle.dump(df,f)

if __name__ == '__main__':
    process_list = []
    for i in range(12):
        p = multiprocessing.Process(target=do,args=())
        p.start()
        process_list.append(p)

    for i in process_list:
        p.join()

