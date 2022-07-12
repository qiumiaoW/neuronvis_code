# -*- coding: utf-8 -*-
"""
Created on Sun Jul 10 08:57:09 2022

@author: Xie
"""
import sys
import copy
import os
sys.path.append(os.getcwd()+"/../neuronVis")
import IONData
import pandas as pd
import BrainRegion as BR 
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster import hierarchy
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from matplotlib.patches import Patch
import Visual as nv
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

# neuronList_ = neuronList_SS
# regionNameColor = ['SSp', [0.5,1.0,0.5]]

neuronList_ = neuronList_VIS
regionNameColor = ['VIS', [1.0,0.5,0.5]]

# In[2] get sub region name
br.parse()
subbr = br.getRegion(regionNameColor[0]).children
subbrList = []
for child in subbr:
    if br.getRegion(child.name).st_level % 2 == 0:
        subbrList.append(child.name)
    # if not ('1' in child.name or '2' in child.name or '4' in child.name or '5' in child.name or '6' in child.name):
    #     subbrList.append(child.name)
    
# In[3] get terminal num
df = pd.DataFrame()
for neuron in neuronList_:
    property_ = iondata.getNeuronPropertyByID(
        neuron['sampleid'], neuron['name']) 
    brproperty=BR.RegionProperty(copy.deepcopy(br))
    brproperty.setProperty(property_['terminalregion'])
    prop = []
    for regionName in subbrList:
        prop.append(brproperty.getSumProperty(regionName))
    df[neuron['sampleid']+"-"+neuron['name']] = prop
    
df.set_index(pd.Index(subbrList),
              inplace=True, drop=True) 
# In[4] box polot
dirName = '../resource/'+regionNameColor[0]+'_terminalNum/'
if not os.path.exists(dirName):
    os.mkdir(dirName)

ax = sns.boxplot( data = df.T )
sns.stripplot(data = df.T,ax=ax,size=2,color = 'c')
# sns.swarmplot(data = df.T,ax=ax,size=2,color = 'c')
ax.set_ylim([-10,300])
ax.set_ylabel('Number of terminal')
fig = plt.gcf()
fig.savefig(dirName+regionNameColor[0]+'terminalNum_boxPlot.pdf')












