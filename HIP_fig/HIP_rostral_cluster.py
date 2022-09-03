# -*- coding: utf-8 -*-
"""
Created on Tue Jul 26 14:33:35 2022

@author: Xie
"""

import os,sys,json,inspect
sys.path.append(os.getcwd()+"/../neuronVis")
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)

import seaborn as sns
from scipy.cluster.hierarchy import linkage ,fcluster,fclusterdata,dendrogram,to_tree

import pandas as pd
import matplotlib.pyplot as plt
import  IONData
import NeuronImageCluster as NIC
import numpy as np
from scipy.cluster import hierarchy
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from matplotlib.patches import Patch
import time
import Visual as nv
import json
import Scene

# In[0]
# # iondata = IONData.IONData()
# # neuronList = iondata.getNeuronListBySomaRegion('HIP')
# # neuronList_HIP = []
# # for neuron in neuronList:
# #     if neuron['sampleid'] != '000002' and neuron['sampleid'] != 'sample':
# #         neuronList_HIP.append(neuron)
regionNameParent = 'HIP'
# regionNameColor = ['CA1', [1.0,0.5,0.5]]
# cutTree = 0.9
dirName = '../resource/'+regionNameParent+'_NeuronImageCluster/rostral/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
    
# CA1List = pd.read_pickle('../HIP_fig/CA1_neuron_ids.pkl')
# CA3List = pd.read_pickle('../HIP_fig/CA3_neuron_ids.pkl')
# DGList = pd.read_pickle('../HIP_fig/DG_neuron_ids.pkl')
# SUBList = pd.read_pickle('../HIP_fig/SUB_neuron_ids.pkl')
# SUBrList = pd.read_pickle('../HIP_fig/SUBr_neuron_ids.pkl')
# HIPList = CA1List + CA3List + DGList + SUBList + SUBrList
# neuronList_  = CA1List
# neuronList = []
# for n in neuronList_:
#     neuronid = {}
#     neuronid['sampleid'],neuronid['name'] = str.split(n,'_')
#     neuronid['name'] = neuronid['name']+'.swc'
#     neuronList.append(neuronid)

# # dic_c = pd.read_pickle('../HIP_fig/HIP_caudal_clusters_balists1_1_1_1000.pkl')
# # dic_r = pd.read_pickle('../HIP_fig/HIP_rostral_clusters_balists1_1_1_1000.pkl')
filePath = '../resource/rostral_swc_hip/'
swcList = os.listdir(filePath)
neuronList = []
for n in swcList:
    neuronid = {}
    neuronid['sampleid'],neuronid['name'] = str.split(n,'_')
    neuronid['name'] = neuronid['name']
    neuronList.append(neuronid)
neuronList.pop(3684)
swcList.pop(3684)
# In[1]
startT = time.time()

NIC.plotNeuronMPR(swcList[3684:],smooth=False)
endT1 = time.time()
heatmap = NIC.calculateDistByPlugin(neuronList)
endT2 = time.time()
print((endT1-startT),'s','-'*10,(endT2-endT1),'s')
df =pd.DataFrame(heatmap)

## In[1-1]
select_cols=df.columns[0:]
df2= df[select_cols]
# print(df2)
# import matplotlib
# matplotlib.use('TkAgg')

for i in range(df2.shape[0]):
    for j in range(0,i):
        df2.iloc[i,j] = df2.iloc[j,i]

df2.to_csv(dirName+'ssim.csv')
# print(df2)
# In[5]
dfT = df2.T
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
ax.set_ylabel("Silhouette coefficient")
ax.plot(Z[1:,2],score)
ax = fig.add_subplot(2, 2, 4)
ax.set_xlabel("Cluster number")
ax.set_ylabel("Silhouette coefficient")  
ax.plot(clusterNum,score)
ax = fig.add_subplot(2, 2, 3)  
ax.set_xlabel("Cluster number")
ax.set_ylabel("Distance")  
ax.scatter(clusterNum,Z[1:,2])
# fig.savefig(dirName+regionNameColor[0]+'clusterScore.pdf')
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

# In[5-3]
# c_cent = (len(clusterTag)+3)//2
# cc = sns.diverging_palette(10,100, s=80, l=30, n=len(clusterTag)+3)
# cc.remove(cc[c_cent]);  cc.remove(cc[c_cent-1]);  cc.remove(cc[c_cent-1])
c_cent = (len(clusterTag)*2+3)//2
cc = sns.diverging_palette(10,100, s=80, l=30, n=len(clusterTag)*2+3)
cc.remove(cc[c_cent]);  cc.remove(cc[c_cent-1]);  cc.remove(cc[c_cent-1])
cc = cc[0::2]
lut2 = dict(zip(cluster_.unique(),cc))
c_cluster = cluster_.map(lut2)
g = sns.clustermap(df2, fmt="d", metric='euclidean', method='average', cmap='plasma',
                   xticklabels=False, yticklabels=False, row_cluster=True, 
                   col_colors=c_cluster)

species = pd.Series(data = c_cluster)
lut = dict(zip(pd.Series(cluster_).unique(), species.unique()))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Cluster',
            bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
fig = g.fig
# fig.savefig(dirName+regionNameColor[0]+'_clusterHeatmap_clusterLegend.pdf')

# In[6] show neuron
import pickle
with open('CA1_objs1.pkl','rb') as f:  # Python 3: open(..., 'rb')
   df2,Z,score, cluster_, clusterTag, dirName,regionNameColor,neuronList = pickle.load(f)
# In[6-1]
clusterSorted = cluster_.sort_values()
clusterSortedDf=pd.DataFrame(clusterSorted)
clusterSortedDf.reset_index(inplace=True)

neuronvis = nv.neuronVis((800,600))
jj = 0
for tag in clusterTag:
    print('cluster:',tag)
    clusterNeuronList =[]
    for ii in range(jj,len(clusterSorted)):
        # print(ii)
        if clusterSortedDf['Cluster'][ii] == tag:
            print(ii)
            # sampleid, name = clusterSorted.index[ii].split('-')
            # temp = {}
            # temp['sampleid'] = sampleid
            # temp['name'] = name
            clusterNeuronList.append(neuronList[clusterSortedDf['index'][ii]])
            jj = ii
            if ii == len(clusterSorted)-1:
                with open((dirName+regionNameColor[0]+'_neuronList_cluster_{:0>3d}.json').format(tag), 'w') as result_file:
                    json.dump(clusterNeuronList, result_file) 
                neuronvis.addNeuronByList(clusterNeuronList,somaColor=[1,1,1],mirrorToRight=True,dendriteHide=True)
                # neuronvis.addRegion(regionNameColor[0],regionNameColor[1])
                neuronvis.render.setLineWidth(1)
                neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
                neuronvis.render.savepng((dirName+regionNameColor[0]+'_cluster_{:0>3d}_dorsal.png').format(tag))
                neuronvis.render.setLookAt(eye=(0,0,-20000),center=(0,0,0),up=(-1,0,0)) # left
                neuronvis.render.savepng((dirName+regionNameColor[0]+'_cluster_{:0>3d}_left.png').format(tag))
                neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
                neuronvis.render.savepng((dirName+regionNameColor[0]+'_cluster_{:0>3d}_posterior.png').format(tag))
                neuronvis.clear() 
        else:
            with open((dirName+regionNameColor[0]+'_neuronList_cluster_{:0>3d}.json').format(tag), 'w') as result_file:
                json.dump(clusterNeuronList, result_file)   
            neuronvis.addNeuronByList(clusterNeuronList,somaColor=[1,1,1],mirrorToRight=True,dendriteHide=True)
            # neuronvis.addRegion(regionNameColor[0],regionNameColor[1])
            neuronvis.render.setLineWidth(1)
            neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
            neuronvis.render.savepng((dirName+regionNameColor[0]+'_cluster_{:0>3d}_dorsal.png').format(tag))
            neuronvis.render.setLookAt(eye=(0,0,-20000),center=(0,0,0),up=(-1,0,0)) # left
            neuronvis.render.savepng((dirName+regionNameColor[0]+'_cluster_{:0>3d}_left.png').format(tag))
            neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
            neuronvis.render.savepng((dirName+regionNameColor[0]+'_cluster_{:0>3d}_posterior.png').format(tag))
            neuronvis.clear() 
            jj += 1
            print('breaked')
            break
neuronvis.render.closeWindow()








