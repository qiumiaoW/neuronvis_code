# -*- coding: utf-8 -*-
"""
Created on Mon Jun 27 08:52:01 2022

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

def getAxonLengthBiRegion(property_, brpropertyLeft, brpropertyRight, regionName):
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

## In[1] cluster
br = BR.BrainRegion()
br.praseJson()
# In[3]

# neuronList_ = neuronList_SS
# regionNameColor = ['SS', [0.5,1.0,0.5]]
# cutTree = 6.5

neuronList_ = neuronList_VIS
regionNameColor = ['VIS', [1.0,0.5,0.5]]
cutTree = 8

subbr = []
for neuron in neuronList_:
    property_ = iondata.getNeuronPropertyByID(
        neuron['sampleid'], neuron['name']) # neuron in neuronList:
    brproperty=BR.RegionProperty(copy.deepcopy(br))
    brproperty.setProperty(property_['projectregion'])
    # subbr.append(list(property_['projectregion'].keys()))
    subbr.extend(list(property_['projectregion'].keys()))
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

# In[4-1]
df = pd.DataFrame()
for neuron in neuronList_:
    property_ = iondata.getNeuronPropertyByID(
        neuron['sampleid'], neuron['name']) # neuron in neuronList:
    brpropertyLeft = BR.RegionProperty(copy.deepcopy(br))
    brpropertyRight = BR.RegionProperty(copy.deepcopy(br))
    brpropertyLeft.setProperty(property_['projectleftregion'])
    brpropertyRight.setProperty(property_['projectrightregion'])
    
    propIpsi = [];    propContra = []
    for regionName in regionList_:
        ipsi, contra = getAxonLengthBiRegion(
            property_, brpropertyLeft, brpropertyRight, regionName)
        propIpsi.append(ipsi)
        propContra.append(contra)
    prop = propIpsi + propContra
    df[neuron['sampleid']+"-"+neuron['name']] = prop
    
df.set_index(pd.Index(regionListIpsi + regionListContra),
              inplace=True, drop=True)   
ndf=(np.log2(df/1000+1))
ndf['Parent'] = parentbrIpsi + parentbrContra
print(ndf)
parent_ = ndf.pop('Parent')
# In[]
dirName = '../resource/'+regionNameColor[0]+'_clusterEuclidean_1/'
if not os.path.exists(dirName):
    os.mkdir(dirName)

# In[5]
dfT = ndf.T
Z = hierarchy.linkage(dfT,  method='average',
                      metric='euclidean', optimal_ordering=False)
fig = plt.figure(figsize=(12, 9), dpi=300)
ax = fig.add_subplot(2, 2, 1) 
ax.set_ylabel("Distance") 
hierarchy.dendrogram(Z, labels=(dfT.index))
# plt.show()
# # In[5-1] Silhouette Coefficient
score = []
clusterNum = []
for height_ in Z[1:,2]:
    cluster = hierarchy.cut_tree(Z, height=height_)
    clusterTag = sorted(np.unique(cluster))
    clusterNum.append(len(clusterTag))
    kmeans = KMeans(n_clusters = len(clusterTag))	
    result_list = kmeans.fit_predict(dfT)
    score.append( silhouette_score(dfT, result_list) )

ax = fig.add_subplot(2, 2, 2)  
ax.set_xlabel("Distance")
ax.set_ylabel("Silhouette Coefficient")
ax.plot(Z[1:,2],score)
ax = fig.add_subplot(2, 2, 4)
ax.set_xlabel("Cluster number")
ax.set_ylabel("Silhouette Coefficient")  
ax.plot(clusterNum,score)
ax = fig.add_subplot(2, 2, 3)  
ax.set_xlabel("Cluster number")
ax.set_ylabel("Distance")  
ax.scatter(clusterNum,Z[1:,2])
fig.savefig(dirName+regionNameColor[0]+'clusterScore.pdf')
plt.show()

# In[5-2]
temp = max(score)
maxScoreInd = score.index(temp)
print(Z[maxScoreInd+1,2])
# cluster = hierarchy.cut_tree(Z, height=Z[maxScoreInd+1,2]) # automatic
cluster = hierarchy.cut_tree(Z, height=cutTree) # Customized, height=6.5 for SS, height=8 for VIS
dfT['Cluster'] = cluster
clusterTag = sorted(np.unique(cluster))
print(clusterTag)
cluster_ = dfT.pop("Cluster")
# In[2]
lut1 = dict(zip(parent_.unique(), sns.color_palette("tab10",len(parentbrUnique))*2))
c_parent = parent_.map(lut1)
c_cent = (len(clusterTag)+3)//2
cc = sns.diverging_palette(10,100, s=80, l=30, n=len(clusterTag)+3)
cc.remove(cc[c_cent]);  cc.remove(cc[c_cent-1]);  cc.remove(cc[c_cent-1])
lut2 = dict(zip(cluster_.unique(),cc))
c_cluster = cluster_.map(lut2)
# colors = pd.concat([c_parent, c_cluster],axis=1,ignore_index=False)
g = sns.clustermap(ndf, fmt="d", metric='euclidean', method='average', cmap='plasma',
                   xticklabels=False, yticklabels=True, row_cluster=False, 
                   col_colors=c_cluster, row_colors=c_parent)

species = pd.Series(data = c_parent)
lut = dict(zip(pd.Series(parentbr_).unique(), species.unique()))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Parent',
           bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
fig = g.fig
# fig.savefig(dirName+regionNameColor[0]+'clusterHeatmap_parentLegend.pdf')

species = pd.Series(data = c_cluster)
lut = dict(zip(pd.Series(cluster_).unique(), species.unique()))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Cluster',
            bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
fig = g.fig
# fig.savefig(dirName+regionNameColor[0]+'clusterHeatmap_clusterLegend.pdf')
    
# In[6] show neuron
# clusterSorted = cluster_.sort_values()
# neuronvis = nv.neuronVis((800,600))
# jj = 0
# for tag in clusterTag:
#     clusterNeuronList =[]
#     for ii in range(jj,len(clusterSorted)):
#         print(ii)
#         if clusterSorted[ii] == tag:
#             sampleid, name = clusterSorted.index[ii].split('-')
#             temp = {}
#             temp['sampleid'] = sampleid
#             temp['name'] = name
#             clusterNeuronList.append(temp)
#             jj = ii
#             if ii == len(clusterSorted)-1:
#                 with open((dirName+regionNameColor[0]+'_neuronList_cluster_{:0>3d}.json').format(tag), 'w') as result_file:
#                     json.dump(clusterNeuronList, result_file) 
#                 neuronvis.addNeuronByList(clusterNeuronList,mirrorToRight=True)
#                 neuronvis.addRegion(regionNameColor[0],regionNameColor[1])
#                 neuronvis.render.setLineWidth(1)
#                 neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
#                 neuronvis.render.savepng((dirName+regionNameColor[0]+'_cluster_{:0>3d}_dorsal.png').format(tag))
#                 neuronvis.render.setLookAt(eye=(0,0,-20000),center=(0,0,0),up=(-1,0,0)) # left
#                 neuronvis.render.savepng((dirName+regionNameColor[0]+'_cluster_{:0>3d}_left.png').format(tag))
#                 neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
#                 neuronvis.render.savepng((dirName+regionNameColor[0]+'_cluster_{:0>3d}_posterior.png').format(tag))
#                 neuronvis.clear() 
#         else:
#             with open((dirName+regionNameColor[0]+'_neuronList_cluster_{:0>3d}.json').format(tag), 'w') as result_file:
#                 json.dump(clusterNeuronList, result_file)   
#             neuronvis.addNeuronByList(clusterNeuronList,mirrorToRight=True)
#             neuronvis.addRegion(regionNameColor[0],regionNameColor[1])
#             neuronvis.render.setLineWidth(1)
#             neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
#             neuronvis.render.savepng((dirName+regionNameColor[0]+'_cluster_{:0>3d}_dorsal.png').format(tag))
#             neuronvis.render.setLookAt(eye=(0,0,-20000),center=(0,0,0),up=(-1,0,0)) # left
#             neuronvis.render.savepng((dirName+regionNameColor[0]+'_cluster_{:0>3d}_left.png').format(tag))
#             neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
#             neuronvis.render.savepng((dirName+regionNameColor[0]+'_cluster_{:0>3d}_posterior.png').format(tag))
#             neuronvis.clear() 
#             jj += 1
#             break
# neuronvis.render.closeWindow()
            
        



