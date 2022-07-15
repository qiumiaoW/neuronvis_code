# -*- coding: utf-8 -*-
"""
Created on Thu Jul 14 09:44:13 2022

@author: Xie
"""

import sys
import os
sys.path.append(os.getcwd()+"/../neuronVis")
import IONData
import BrainRegion as BR 
import numpy as np
import nrrd
import time
from scipy.stats import spearmanr
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import json


iondata = IONData.IONData()
neuronList = iondata.getNeuronListBySomaRegion('SS')
neuronList_SS = []
for neuron in neuronList:
    if neuron['sampleid'] != '000002' and neuron['sampleid'] != 'sample':
        neuronList_SS.append(neuron)
neuronList = iondata.getNeuronListBySomaRegion('VIS')
neuronList_VIS = []
for neuron in neuronList:
    if neuron['sampleid'] != '000002' and neuron['sampleid'] != 'sample':
        neuronList_VIS.append(neuron)
neuronList = iondata.getNeuronListBySomaRegion('AUD')
neuronList_AUD = []
for neuron in neuronList:
    if neuron['sampleid'] != '000002' and neuron['sampleid'] != 'sample':
        neuronList_AUD.append(neuron)
neuronList_All = neuronList_SS + neuronList_VIS + neuronList_AUD 

# In[1] initialization
br = BR.BrainRegion()
br.praseJson()
br1= br.getRegion('STR')
br1.annotation()
xyz = np.where(br1.readdata == 1)
ipsi = True

# neuronList_ = neuronList_SS
# regionNameColor = ['SS', [0.5,1.0,0.5]]

neuronList_ = neuronList_VIS
regionNameColor = ['VIS', [1.0,0.5,0.5]]

subSize = [20, 20, 20] # in 10 microns

treeList = []
for neuron in neuronList_:
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    pointsin = br1.pointsIn(tree.points)
    tree.points = pointsin
    if len(pointsin) != 0:
        treeList.append(tree)
    
def distance_(p1,p2):
    return ((p1.x-p2.x)**2+(p1.y-p2.y)**2+(p1.z-p2.z)**2)**0.5
    
# In[2] subdivision of TH
dirName = '../resource/'+regionNameColor[0]+'_subdivision/'
if not os.path.exists(dirName):
    os.mkdir(dirName)

startT = time.time()    
x1 = np.min(np.array(xyz[0]))
x2 = np.max(np.array(xyz[0]))
y1 = np.min(np.array(xyz[1]))
y2 = np.max(np.array(xyz[1]))
z1 = np.min(np.array(xyz[2]))
z2 = np.max(np.array(xyz[2]))

subdivisionNum = 0
treeInlenALLSub = []
subdivisionInd = []
for ii in range((x2-x1)//subSize[0]+1):
    for jj in range((y2-y1)//subSize[1]+1):
        for kk in range((z2-z1)//subSize[2]+1):
            subdivision = np.zeros(br1.readdata.shape)
            subdivision[x1+ii*subSize[0]:x1+(ii+1)*subSize[0],
                        y1+jj*subSize[1]:y1+(jj+1)*subSize[1],
                        z1+kk*subSize[2]:z1+(kk+1)*subSize[2]] = 1
            subdivisionNum += 1
            treeInlen = []
            for tree in treeList:
                rootz = tree.root.z
                pointsin = []
                axonInLen = 0
                if len(tree.points) == 0:
                    treeInlen.append(axonInLen)
                    continue
                for point in tree.points:
                    if ipsi:
                        z=int(point.z/10) if subdivision.shape[2]>rootz else subdivision.shape[2]*2-int(point.z/10) # ipsi
                    else:
                        z=int(point.z/10) if subdivision.shape[2]<rootz else subdivision.shape[2]*2-int(point.z/10) # contra
                    if int(point.x/10) >= subdivision.shape[0] or int(point.y/10) >= subdivision.shape[1] or z >= subdivision.shape[2]:
                        continue 
                    if subdivision[int(point.x/10),int(point.y/10),z]:
                        if pointsin != []:
                            for pointsin_ in reversed(pointsin):
                                if pointsin_.index == point.parent.index or pointsin_.parent.index == point.index:
                                    axonInLen += distance_(pointsin_,point)
                                    break                            
                        pointsin.append(point)
                treeInlen.append(axonInLen)
            if np.sum(np.array(treeInlen)) != 0:
                treeInlenALLSub.append(treeInlen)
                subdivisionInd.append([ii,jj,kk])

endT = time.time()
print(endT-startT)   
with open (dirName+'STR_treeInlenALLSub.json','w') as ft:    
    json.dump(treeInlenALLSub,ft)  
with open (dirName+'STR_subdivisionInd.json','w') as ft:    
    json.dump(subdivisionInd,ft)      
# nrrd.write(dirName+'TH_subdivision.nrrd', subdivision)

# In[3] Spearman rank correlation
arr_ = np.array(treeInlenALLSub)
# arr_ = arr_/arr_*arr_ # 0 to nan
rho, p = spearmanr(arr_,axis=1, nan_policy='omit')

df = pd.DataFrame(rho)
g = sns.clustermap(df, fmt="d", metric='euclidean', method='average', cmap='plasma',
                   xticklabels=False, yticklabels=False)
fig = g.fig
fig.savefig(dirName+'STR_subdivision_axonLenSpearmanR_clusterHeatmap.pdf')