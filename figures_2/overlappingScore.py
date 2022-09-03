# -*- coding: utf-8 -*-
"""
Created on Tue Jul 12 15:21:57 2022

@author: Xie
"""

import sys
import os
sys.path.append(os.getcwd()+"/../neuronVis")
import IONData
import BrainRegion as BR 
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import NeuronProcess
import time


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
br1= br.getRegion('TH')

# neuronList_ = neuronList_SS
# regionNameColor = ['SS', [0.5,1.0,0.5]]

neuronList_ = neuronList_VIS
regionNameColor = ['VIS', [1.0,0.5,0.5]]

# In[2] get overlap score
startT = time.time()
treeList = []
for neuron in neuronList_[0:10]:
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    pointsin = br1.pointsIn(tree.points)
    tree.points = pointsin
    treeList.append(tree)
    
somaDistance = []
overlap = []
for ii in range(len(treeList)):
    newTreeList = treeList[ii+1:]
    for tree in newTreeList:
        p = np.array(tree.xyz)
        rangemin1=np.array([np.min(p[:,0]),np.min(p[:,1]),np.min(p[:,2])])-50
        rangemax1=np.array([np.max(p[:,0]),np.max(p[:,1]),np.max(p[:,2])])+50
        p = np.array(treeList[ii].xyz)
        rangemin2=np.array([np.min(p[:,0]),np.min(p[:,1]),np.min(p[:,2])])-50
        rangemax2=np.array([np.max(p[:,0]),np.max(p[:,1]),np.max(p[:,2])])+50
        rangemin = np.array([np.min([rangemin1[0],rangemax2[0]]),
                              np.min([rangemin1[1],rangemin2[1]]),np.min([rangemin1[2],rangemin2[2]])])
        rangemax = np.array([np.max([rangemax1[0],rangemax2[0]]),
                              np.max([rangemax1[1],rangemax2[1]]),np.max([rangemax1[2],rangemax2[2]])])
        
        width=rangemax-rangemin
        step=np.max(width)/30
        size=(int(width[0]/step),int(width[1]/step),int(width[2]/step))
        
        density1 = NeuronProcess.densityEstimation3D(tree,rangemin.tolist(),step,size)
        density2 = NeuronProcess.densityEstimation3D(treeList[ii],rangemin.tolist(),step,size)
        
        overlap.append(NeuronProcess.getOverlap(density1,density2))
        
        x1 = tree.root.x;   y1 = tree.root.y;   z1 = tree.root.z
        x2 = treeList[ii].root.x;   y2 = treeList[ii].root.y;   z2 = treeList[ii].root.z
        somaDistance.append( ((x1-x2)**2+(y1-y2)**2+(z1-z1)**2)**0.5 )
endT = time.time()
print(endT-startT)
# startT = time.time()
# rangeminAll = []
# rangemaxAll = []
# treeList = []
# for neuron in neuronList_[0:10]:
#     tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
#     pointsin = br1.pointsIn(tree.points)
#     tree.points = pointsin
#     treeList.append(tree)
#     p = np.array(tree.xyz)
#     rangeminAll.append(np.array([np.min(p[:,0]),np.min(p[:,1]),np.min(p[:,2])])-50)
#     rangemaxAll.append(np.array([np.max(p[:,0]),np.max(p[:,1]),np.max(p[:,2])])+50)
    
# rangemin = np.array([np.min(np.array(rangeminAll)[:,0]),
#                      np.min(np.array(rangeminAll)[:,1]),np.min(np.array(rangeminAll)[:,2])])
# rangemax = np.array([np.max(np.array(rangeminAll)[:,0]),
#                      np.max(np.array(rangeminAll)[:,1]),np.max(np.array(rangeminAll)[:,2])])
# width=rangemax-rangemin
# step=np.max(width)/30
# size=(int(width[0]/step),int(width[1]/step),int(width[2]/step))

# densityAll = []
# for tree in treeList:
#     densityAll.append( NeuronProcess.densityEstimation3D(tree,rangemin.tolist(),step,size) )
 
# somaDistance = []
# overlap = []
# for ii in range(len(treeList)):
#     density1 = densityAll[ii]
#     for jj in range(len(treeList)):
#         if jj == ii:
#             continue
#         density2 = densityAll[jj]
#         overlap.append(NeuronProcess.getOverlap(density1,density2))
        
#         x1 = treeList[jj].root.x;   y1 = treeList[jj].root.y;   z1 = treeList[jj].root.z
#         x2 = treeList[ii].root.x;   y2 = treeList[ii].root.y;   z2 = treeList[ii].root.z
#         somaDistance.append( ((x1-x2)**2+(y1-y2)**2+(z1-z1)**2)**0.5 )
# endT = time.time()
# print(endT-startT)
# In[3] plot
dirName = '../resource/'+regionNameColor[0]+'_overlap/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
ax = sns.regplot(np.array(somaDistance)/1000,np.array(overlap),x_bins = 10)
ax.set_xlabel('Soma distance (mm)')
ax.set_ylabel('Axon overlap')
fig = plt.gcf()
fig.savefig(dirName+regionNameColor[0]+'_somaDist_overlap.pdf')




    