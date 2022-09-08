# -*- coding: utf-8 -*-
"""
Created on Fri Sep  2 12:29:32 2022

@author: trxie
"""
import sys,os,inspect
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
from scipy.stats.stats import pearsonr
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from scipy.cluster import hierarchy


dirName = '../resource/SSp_2_SSs/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
    
layer = [120, 400, 570, 850, 1200] # in micron, SS results employing ../neuronVis/LayerThickness.py
layerName = ['L1','L2/3','L4','L5','L6']

nList =[] ####################### neuron list
somaD = [] ###################### depth of soma
endD = [] ####################### depth of terminal

nListID = []
for n in nList:
    nListID.append(n['sampleid']+'_'+n['name'][:-4])

# In[4] layer analysis
layerTag = []
s_layer123 = []; i_layer123 = []
s_layer4 = []; i_layer4 = []
s_layer5 = []; i_layer5 = []
s_layer6 = []; i_layer6 = []
endNum = []; e_layer1 = []
e_layer23 = []; e_layer4 = []
e_layer5 = []; e_layer6 = []
for ii in range(len(somaD)):
    if somaD[ii] < layer[1]:
        s_layer123.append(somaD[ii])
        i_layer123.append(ii)
        tag = 'Layer 123'
    elif layer[1] <= somaD[ii] < layer[2]:
        s_layer4.append(somaD[ii])
        i_layer4.append(ii)
        tag = 'Layer 4'
    elif layer[2] <= somaD[ii] < layer[3]:
        s_layer5.append(somaD[ii])
        i_layer5.append(ii)
        tag = 'Layer 5'
    elif layer[3] <= somaD[ii]:
        s_layer6.append(somaD[ii])
        i_layer6.append(ii)
        tag = 'Layer 6'
    layerTag.append(tag)
    array_ = np.asarray(endD[ii])
    endNum.append(len(endD[ii]))
    num1 = np.shape(np.where(array_ < layer[0]))[1]
    num23 = np.shape(np.where(array_ < layer[1]))[1]
    num4 = np.shape(np.where(array_ < layer[2]))[1]
    num5 = np.shape(np.where(array_ < layer[3]))[1]
    # num6 = np.shape(np.where(array_ < layer[4]))[1]
    num6 = len(endD[ii])
    e_layer1.append(num1)
    e_layer23.append(num23-num1)
    e_layer4.append(num4-num23)
    e_layer5.append(num5-num4)
    e_layer6.append(num6-num5)
    outLierID = list(np.where(np.asanyarray(endNum)<=5)[0])

# In[5] build date frame
df = pd.DataFrame(0, index=range(8), columns=range(len(somaD)))
df.loc[0] = np.asarray(e_layer1)/endNum
df.loc[1] = np.asarray(e_layer23)/endNum
df.loc[2] = np.asarray(e_layer4)/endNum
df.loc[3] = np.asarray(e_layer5)/endNum
df.loc[4] = np.asarray(e_layer6)/endNum
df.loc[5] = somaD
df.loc[6] = layerTag
df.loc[7] = endNum
df.index = ['Layer 1','Layer 23','Layer 4','Layer 5','Layer 6','Depth of soma',
            'Layer of soma','Number of terminal']
ndf = df.drop(columns=outLierID)
somaD_ = [i for num,i in enumerate(somaD) if num not in outLierID]
nListID_ = [i for num,i in enumerate(nListID) if num not in outLierID]
nList_ = [i for num,i in enumerate(nList) if num not in outLierID]
ndf.columns = nListID_
dfT = ndf.sort_values(by='Depth of soma',axis = 1).T
somaDepth = dfT.pop('Depth of soma')
somaLayer = dfT.pop('Layer of soma')
terminalNum = dfT.pop('Number of terminal')

# In[6] dendrogram
cutTree = 1.5
fig = plt.figure()
Z = hierarchy.linkage(dfT, method='ward', metric='euclidean', optimal_ordering=False)
dn = hierarchy.dendrogram(Z, no_labels=False,color_threshold = cutTree,labels=(dfT.index))
ax = plt.gca()
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right')
sns.despine(trim=True, bottom=True)
ax.set_ylabel("Distance") 
fig.savefig((dirName+'dendrogram_{:d}neuronds.png').format(len(nListID_)))
fig.savefig((dirName+'dendrogram_{:d}neuronds.pdf').format(len(nListID_)),format='pdf')

# In[6] cut tree
cluster = hierarchy.cut_tree(Z, height=cutTree) # Customized height
dfT['Cluster'] = cluster
clusterTag = sorted(np.unique(cluster))
print(clusterTag)
cluster_ = dfT.pop("Cluster")
# In[6-0] clustermap
ndf = dfT.T.astype(float)
# fig = plt.figure()
# g = sns.heatmap(ndf,cmap='plasma')
lut1 = dict(zip(somaLayer.unique(), sns.color_palette("tab10",len(somaLayer.unique()))*2))
c_layer = somaLayer.map(lut1)

c_cent = (len(clusterTag)*2+3)//2
cc = sns.diverging_palette(10,100, s=80, l=30, n=len(clusterTag)*2+3)
cc.remove(cc[c_cent]);  cc.remove(cc[c_cent-1]);  cc.remove(cc[c_cent-1])
cc = cc[0::2]
lut2 = dict(zip(cluster_.unique(),cc))
c_cluster = cluster_.map(lut2)
g = sns.clustermap(ndf, method='ward', metric='euclidean',cmap='plasma',
                   row_cluster=False,col_cluster=True,col_colors=[c_cluster,c_layer])

species = pd.Series(data = c_cluster)
lut = dict(zip(pd.Series(cluster_).unique(), species.unique()))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Cluster',
            bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')

g.figure.savefig((dirName+'somaLayer_vs_EndLayer_{:d}neuronds_cluster_clusterLegend.png').format(len(nListID_)))
g.figure.savefig((dirName+'somaLayer_vs_EndLayer_{:d}neuronds_cluster_clusterLegend.pdf').format(len(nListID_)),format='pdf')

g = sns.clustermap(ndf, method='ward', metric='euclidean',cmap='plasma',
                   row_cluster=False,col_cluster=False,col_colors=c_layer)
g.figure.savefig((dirName+'somaLayer_vs_EndLayer_{:d}neuronds_layerLegend.png').format(len(nListID_)))
g.figure.savefig((dirName+'somaLayer_vs_EndLayer_{:d}neuronds_layerLegend.pdf').format(len(nListID_)),format='pdf')