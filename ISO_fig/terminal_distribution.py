# -*- coding: utf-8 -*-
"""
Created on Thu Aug  4 12:40:34 2022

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
import json
import numpy as np
from matplotlib.patches import Patch
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42


## In[1] initialization
def getPropertyBiRegion(property_, brpropertyLeft, brpropertyRight, regionName):
    """
    import IONData as IONData
    import BrainRegion as BR
    iondata = IONData.IONData()
    br = BR.BrainRegion()
    br.praseJson()
    brpropertyLeft = BR.RegionProperty(copy.deepcopy(br))
    brpropertyRight = BR.RegionProperty(copy.deepcopy(br))
    property_ = iondata.getNeuronPropertyByID(
        neuron['sampleid'], neuron['name']) # neuron in neuronList:
    brpropertyLeft.setProperty(property_['projectleftregion'])
    brpropertyRight.setProperty(property_['projectrightregion'])
    """
    leftSum = brpropertyLeft.getSumProperty(regionName)
    rightSum = brpropertyRight.getSumProperty(regionName)
    if property_['somapoint'][2] < 5700:
        ipsi = leftSum
        contra = rightSum
    else:
        ipsi = rightSum
        contra = leftSum
    return ipsi, contra

iondata = IONData.IONData()
br = BR.BrainRegion()
br.praseJson()

# regionNameParent = 'HIP'
regionNameColor = ['SS', [1.0,0.5,1.0]]
clusterNum = 3
dirName = '../resource/'+regionNameColor[0]+'_nblast/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
    
import pickle
with open(dirName+'neuronList_and_aba.pkl','rb') as f: 
    neuronList,_ = pickle.load(f)
# In[2]
subbr = []
for neuron in neuronList:
    property_ = iondata.getNeuronPropertyByID(
        neuron['sampleid'], neuron['name']) # neuron in neuronList:
    brproperty=BR.RegionProperty(copy.deepcopy(br))
    brproperty.setProperty(property_['terminalregion'])
    # subbr.append(list(property_['projectregion'].keys()))
    subbr.extend(list(property_['terminalregion'].keys()))
subbrUnique = sorted(set(subbr))
# In[3-1]
st_level = 6
subbr_ =[]
for sub in subbrUnique:
    if br.getRegion(sub) is None:
        continue
    while br.getRegion(sub).st_level > st_level:
        sub = br.getRegion(id = br.getRegion(sub).parentID).name    
    if br.getRegion(sub).st_level < st_level:
        continue
    print(sub,br.getRegion(sub).st_level,br.getRegion(id = br.getRegion(sub).parentID).name )
    subbr_.append(sub)
       
subbrUnique_ = sorted(set(subbr_))
parentbr = []
for sub in subbrUnique_ :
    parentbr.append(br.getRegion(id = br.getRegion(sub).parentID).name)   
parentbrUnique = sorted(set(parentbr))
# In[4]
regionList = subbrUnique_[:]
list_ = []
for ii in range(len(regionList)):
    list_.append([parentbr[ii],regionList[ii]])
list_.sort()
parentbrIpsi = [];      parentbrContra = []
regionListIpsi = [];    regionListContra = []
regionList_ =[];        parentbr_ = []
for list__ in list_:
    parentbrIpsi.append(list__[0]+'-ipsi')
    parentbrContra.append(list__[0]+'-contra')
    parentbr_.append(list__[0])
    regionListIpsi.append(list__[1]+'-ipsi')
    regionListContra.append(list__[1]+'-contra')
    regionList_.append(list__[1])
    
     
# In[5]
dfAllMean = pd.DataFrame()
for tag in range(clusterNum):
    with open((dirName+regionNameColor[0]+'_neuronList_cluster_{:0>3d}.json').format(tag), 'r') as result_file:
        neuronList_ = json.load(result_file)   
        print(len(neuronList_))
    df = pd.DataFrame()
    for neuron in neuronList_:
        property_ = iondata.getNeuronPropertyByID(
            neuron['sampleid'], neuron['name']) # neuron in neuronList:
        brpropertyLeft = BR.RegionProperty(copy.deepcopy(br))
        brpropertyRight = BR.RegionProperty(copy.deepcopy(br))
        brpropertyLeft.setProperty(property_['terminalleftregion'])
        brpropertyRight.setProperty(property_['terminalrightregion'])
        
        propIpsi = [];    propContra = []
        for regionName in regionList_:
            ipsi, contra = getPropertyBiRegion(
                property_, brpropertyLeft, brpropertyRight, regionName)
            propIpsi.append(ipsi)
            propContra.append(contra)
        prop = propIpsi + propContra
        df[neuron['sampleid']+"-"+neuron['name']] = prop
        
    df.set_index(pd.Index(regionListIpsi + regionListContra),
                  inplace=True, drop=True)   
    df['Parent'] = parentbrIpsi + parentbrContra
    name_ = 'dfCluster '+'{:0>2d}'.format(tag)
    locals()[name_] = df   
    dfMean = np.mean(df,axis=1)
    dfMean = pd.DataFrame(dfMean)
    dfMean.columns = [name_[2:]]
    dfAllMean[name_[2:]] = dfMean[name_[2:]]
dfAllMean['Parent'] = parentbrIpsi + parentbrContra
parent_ = dfAllMean.pop('Parent')

# In[6]
fig = plt.figure(figsize=[6,8])
ax = plt.axes((0.2,0.1,0.6,0.88))
scatter_ = ax.scatter([range(dfAllMean.shape[1])]*dfAllMean.shape[0],[range(dfAllMean.shape[0])]*dfAllMean.shape[1],
                 s = dfAllMean.T[dfAllMean.T>1].fillna(0))

plt.xticks(ticks=range(dfAllMean.shape[1]),labels=dfAllMean.columns,rotation=30)
plt.yticks(ticks=range(dfAllMean.shape[0]),labels=dfAllMean.index)
plt.xlim([0-0.5,dfAllMean.shape[1]-0.5])
plt.ylim([0-1,dfAllMean.shape[0]])
#kw = dict(prop="sizes", num=5)
ax.legend(*scatter_.legend_elements("sizes",4), loc="upper right", title="Terminal number") #!!!!!!!!!!
# labels = {0:min(scatter_._sizes),1:max(scatter_._sizes)}
# handles = [Patch(size=labels[Key]) for Key in labels]
# ax.legend(handles,labels, loc="upper right", title="Terminal number")
ax.plot([0-0.5,dfAllMean.shape[1]-0.5],[dfAllMean.shape[0]/2-0.5,dfAllMean.shape[0]/2-0.5],'--')
# plt.savefig(r"./test.png")
# In[6-1] br shade
layerName = []
for ln in parentbrUnique:
    layerName.append(ln+'-ipsi')
for ln in parentbrUnique:
    layerName.append(ln+'-contra')
layerName_ = parentbrIpsi + parentbrContra
fontsize = 10
ii = 0
ymin = 0 - 0.5
tx = ax.get_xlim()[1]*1.01

for ln in layerName[:len(parentbrUnique)]:
    layer = layerName_.index(ln)+layerName_.count(ln)-1+0.5
    ymax = layer
    ymean = (ymin + ymax) / 2    
    if (ii % 2) == 0:
        ax.axhspan(ymin, ymax, color='grey', alpha=0.2, linewidth=0)
    # else:
    #     ax.axhspan(ymin, ymax, color='grey', alpha=0.1, linewidth=0)
    if fontsize>0:
        ax.text(tx, ymean, ln, fontdict={'va':'center', 'ha':'left', 'fontsize':fontsize})    
    ymin = ymax
    ii += 1
    
for ln in layerName[len(parentbrUnique):]:
    layer = layerName_.index(ln)+layerName_.count(ln)-1+0.5
    ymax = layer
    ymean = (ymin + ymax) / 2    
    if (ii % 2) == (len(parentbrUnique) % 2):
        ax.axhspan(ymin, ymax, color='grey', alpha=0.2, linewidth=0)
    # else:
    #     ax.axhspan(ymin, ymax, color='grey', alpha=0.1, linewidth=0)
    if fontsize>0:
        ax.text(tx, ymean, ln, fontdict={'va':'center', 'ha':'left', 'fontsize':fontsize})    
    ymin = ymax
    ii += 1
# plt.savefig(dirName+regionNameColor[0]+'_terminalNum_scatter.pdf',format='pdf')
# plt.savefig(dirName+regionNameColor[0]+'_terminalNum_scatter.png')