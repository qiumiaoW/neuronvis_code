# -*- coding: utf-8 -*-
"""
Created on Thu Aug 18 09:25:48 2022

@author: Xie
"""

import sys,copy,os,inspect
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")
import BrainRegion as BR 
import IONData
import nrrd
# import Visual as nv
import pandas as pd
from io import StringIO
import navis
from functools import reduce
import time
from scipy.cluster import hierarchy
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from matplotlib.patches import Patch
import Visual as nv
import json
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42

## In[0] initialization
# regionNameColor = ['AUD', [0.5,0.5,1.0]] # 13 neurons 
# regionNameColor = ['VIS', [0.5,1.0,0.5]] # 84 neurons
regionNameColor = ['SS', [1.0,0.5,1.0]] # 437 neurons
cutTree = 60
dirName = '../resource/'+regionNameColor[0]+'_nblast/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
## In[0-1]
# br = BR.BrainRegion()
# br.praseJson()
# iondata = IONData.IONData()
# _,FP = iondata.getAnnotation()
# annotation, _ = nrrd.read(FP)

# def getExactNeuronListBySomaRegion(regionName):
#     subRegion0 = br.getRegionList(regionName)
#     subRegionID0 = []
#     for sub_ in subRegion0:
#         subRegionID0.append(sub_[-1])
    
#     neuronList = iondata.getNeuronListBySomaRegion(regionName)
#     neuronList_ = []
#     for neuron in neuronList:
#         if neuron['sampleid'] != '000001' and neuron['sampleid'] != '000002':
#             property_ = iondata.getNeuronPropertyByID(
#                 neuron['sampleid'], neuron['name']) # neuron in neuronList:
#             rootxyz = property_['somapoint']
#             regionID = annotation[int(rootxyz[0]/10),int(rootxyz[1]/10),int(rootxyz[2]/10)]
#             if regionID in subRegionID0:
#                 neuronList_.append(neuron)
#     return neuronList_
            
## In[1] get neuron list   
iondata = IONData.IONData()        
neuronList_ = iondata.getExactNeuronListBySomaRegion(regionNameColor[0])    

# In[2] 
neuronList = copy.deepcopy(neuronList_[:])
# br = BR.BrainRegion()
df = pd.DataFrame()
treeList = []
for neuron in neuronList:
    swccontext = iondata.getNeuronByID(
        neuron['sampleid'], neuron['name'])   
    df_string = StringIO(swccontext)
    df = pd.read_csv(df_string, names=['node_id','label','x','y','z','radius','parent_id','type'], sep=" ")
    df = df.astype('float')
    n = navis.TreeNeuron(df)
    n.name = neuron['sampleid']+"-"+neuron['name']
    if n.nodes['z'][0] < 5700:
        n.nodes['z'] = 2*5700 - n.nodes['z']
        print("mirror")        
    treeList.append(n)

neurons = reduce(lambda x, y: x+y,treeList)
neurons_um = neurons/100
dps = navis.make_dotprops(neurons_um, k=20, resample=0.1)
# In[2_1] need press F9 !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
startT = time.time()
aba = navis.nblast_allbyall(dps,n_cores=24, progress=False,normalized=True)
endT = time.time()
print('\nNeuron Num.:',len(neuronList_),'='*5,'Time:',endT - startT)
import pickle
with open(dirName+'neuronList_and_aba.pkl','wb') as f: 
    pickle.dump([neuronList,aba],f)
# In[3]
aba_mean = (aba + aba.T) / 2
aba_dist = 1 - aba_mean
aba_dist = aba_dist.reset_index(drop = True)

# from scipy.spatial.distance import squareform
# from scipy.cluster.hierarchy import linkage, dendrogram, set_link_color_palette

# import matplotlib.pyplot as plt
# import matplotlib.colors as mcl
# import seaborn as sns

# set_link_color_palette([mcl.to_hex(c) for c in sns.color_palette('muted', 10)])

# # To generate a linkage, we have to bring the matrix from square-form to vector-form
# aba_vec = squareform(aba_dist, checks=False)
# # In[3_1]
# # Generate linkage
# Z_ward = linkage(aba_vec, method='ward')

# # Plot a dendrogram
# # dn = dendrogram(Z_ward, labels=aba_mean.columns)
# dn = dendrogram(Z_ward, no_labels=True, color_threshold = cutTree)

# ax = plt.gca()
# ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right')

# sns.despine(trim=True, bottom=True)
# ax.set_ylabel("Distance") 
# plt.show()
# fig = plt.gcf()
# # fig.savefig(dirName+regionNameColor[0]+'dendrogram.pdf')

# In[5]
dfT = aba_dist.T
dfT = dfT.reset_index(drop = True)
Z = hierarchy.linkage(dfT,  method='ward',
                      metric='euclidean', optimal_ordering=False)
# fig = plt.figure(figsize=(12, 9), dpi=300)
# ax = fig.add_subplot(2, 2, 1) 
fig = plt.figure()
ax = fig.add_subplot(1, 1, 1)
ax.set_ylabel("Distance") 
# hierarchy.dendrogram(Z, labels=(dfT.index))
dn = hierarchy.dendrogram(Z,no_labels=True, color_threshold = cutTree)
# fig.savefig(dirName+regionNameColor[0]+'_dendrogram.png')
# fig.savefig(dirName+regionNameColor[0]+'_dendrogram.pdf',format='pdf')
# plt.show()
# In[5-1] Silhouette Coefficient
# score = []
# clusterNum = []
# for height_ in Z[1:,2]:
#     cluster = hierarchy.cut_tree(Z, height=height_)
#     clusterTag = sorted(np.unique(cluster))
#     clusterNum.append(len(clusterTag))
#     kmeans = KMeans(n_clusters = len(clusterTag))	
#     result_list = kmeans.fit_predict(dfT)
#     score.append( silhouette_score(dfT, result_list) )

# ax = fig.add_subplot(2, 2, 2)  
# ax.set_xlabel("Distance")
# ax.set_ylabel("Silhouette coefficient")
# ax.plot(Z[1:,2],score)
# ax = fig.add_subplot(2, 2, 4)
# ax.set_xlabel("Cluster number")
# ax.set_ylabel("Silhouette coefficient")  
# ax.plot(clusterNum,score)
# ax = fig.add_subplot(2, 2, 3)  
# ax.set_xlabel("Cluster number")
# ax.set_ylabel("Distance")  
# ax.scatter(clusterNum,Z[1:,2])
# # fig.savefig(dirName+regionNameColor[0]+'clusterScore.pdf')
# plt.show()

# In[5-2]
# temp = max(score)
# maxScoreInd = score.index(temp)
# print(Z[maxScoreInd+1,2])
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
g = sns.clustermap(dfT, fmt="d", metric='euclidean', method='ward', cmap='plasma',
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
# import pickle
# with open('CA1_objs1.pkl','rb') as f:  # Python 3: open(..., 'rb')
#    df2,Z,score, cluster_, clusterTag, dirName,regionNameColor,neuronList = pickle.load(f)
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
                neuronvis.addRegion(regionNameColor[0],regionNameColor[1])
                neuronvis.render.setLineWidth(1)
                neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
                neuronvis.render.savepng((dirName+regionNameColor[0]+'_num{:0>3d}_cluster{:0>3d}_dorsal.png').format(len(clusterNeuronList),tag))
                neuronvis.render.setLookAt(eye=(0,0,-20000),center=(0,0,0),up=(-1,0,0)) # left
                neuronvis.render.savepng((dirName+regionNameColor[0]+'_num{:0>3d}_cluster{:0>3d}_left.png').format(len(clusterNeuronList),tag))
                neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
                neuronvis.render.savepng((dirName+regionNameColor[0]+'_num{:0>3d}_cluster{:0>3d}_posterior.png').format(len(clusterNeuronList),tag))
                neuronvis.clear() 
        else:
            with open((dirName+regionNameColor[0]+'_neuronList_cluster_{:0>3d}.json').format(tag), 'w') as result_file:
                json.dump(clusterNeuronList, result_file)   
            neuronvis.addNeuronByList(clusterNeuronList,somaColor=[1,1,1],mirrorToRight=True,dendriteHide=True)
            neuronvis.addRegion(regionNameColor[0],regionNameColor[1])
            neuronvis.render.setLineWidth(1)
            neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
            neuronvis.render.savepng((dirName+regionNameColor[0]+'_num{:0>3d}_cluster{:0>3d}_dorsal.png').format(len(clusterNeuronList),tag))
            neuronvis.render.setLookAt(eye=(0,0,-20000),center=(0,0,0),up=(-1,0,0)) # left
            neuronvis.render.savepng((dirName+regionNameColor[0]+'_num{:0>3d}_cluster{:0>3d}_left.png').format(len(clusterNeuronList),tag))
            neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
            neuronvis.render.savepng((dirName+regionNameColor[0]+'_num{:0>3d}_cluster{:0>3d}_posterior.png').format(len(clusterNeuronList),tag))
            neuronvis.clear() 
            jj += 1
            print('breaked')
            break
neuronvis.render.closeWindow()


