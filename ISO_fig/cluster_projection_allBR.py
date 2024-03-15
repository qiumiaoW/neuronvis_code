# -*- coding: utf-8 -*-
"""
Created on Sat Sep 17 10:03:03 2022

@author: pc
"""
import sys,os,inspect
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")
import ProjectionAna as PA
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
import json
import copy
from tqdm import tqdm
from matplotlib import cm
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
import Visual as nv
import GeometryAdapter
from scipy.cluster import hierarchy
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from matplotlib.patches import Patch
import holoviews as hv
import plotly
import plotly.graph_objects as go
import plotly.express as pex
# import BrainRegion as BR
# br = BR.BrainRegion()
# br.praseJson()
import IONData
iondata = IONData.IONData()
# import nrrd
# _,FP = iondata.getAnnotation()
# annotation, _ = nrrd.read(FP)
import NeuronListID as NLID
nlID = NLID.NeuronListID()
pa0 = PA.ProjectionAna()
import pickle
import math
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats import multicomp


## In[0] initialization
pa = copy.deepcopy(pa0)
iondata = IONData.IONData()        
regionNameColor0 = ['SS', [1.0,0.5,1.0]] # 437 neurons
regionNameColor1 = ['VIS', [0.5,1.0,0.5]] # 84 neurons
regionNameColor2 = ['AUD', [0.5,0.5,1.0]] # 13 neurons 

regionNameColor_all = [regionNameColor0, regionNameColor1, regionNameColor2]

regionNameColor = ['SS_VIS_AUD', [0,0,0]]
threshold_terminal = 5

# In[1] get neuron list   
neuronList_PT = []
neuronList_CT = []
neuronList_IT = []
neuronNum_PT = []
neuronNum_CT = []
neuronNum_IT = []
neuronList_CT_rm = []
for regionNameColor_ in regionNameColor_all[0:]:
    pa = copy.deepcopy(pa0)
    pa.setSourceRegion(regionNameColor_[0],regionNameColor_[1])
    neuronList_ = pa.getNeuronList(neuronList=[],checkSwc=False)
    ## In[0-0]
    regionNameColor_t1 = pa.setTargetRegion('TH',color=[0.5,0.5,0.5])
    neuronList0_1 = pa.getNeuronList(neuronList=neuronList_,checkSwc=False,side='bilateral',thresholdNum=0,prop_='project')
    regionNameColor_t2 = pa.setTargetRegion('MY',color=[0.5,0.5,0.5])
    neuronList0_2 = pa.getNeuronList(neuronList=neuronList_,checkSwc=False,side='bilateral',thresholdNum=0,prop_='project')
    regionNameColor_t3 = pa.setTargetRegion('P',color=[0.5,0.5,0.5])
    neuronList0_3 = pa.getNeuronList(neuronList=neuronList_,checkSwc=False,side='bilateral',thresholdNum=0,prop_='project')
    regionNameColor_t4 = pa.setTargetRegion('MB',color=[0.5,0.5,0.5])
    neuronList0_4 = pa.getNeuronList(neuronList=neuronList_,checkSwc=False,side='bilateral',thresholdNum=0,prop_='project')
    # # In[0-0-0]
    neuronList0_PT = nlID.listAddRegion(nlID.ID2List(set(nlID.list2ID(neuronList0_2)).union(nlID.list2ID(neuronList0_3)).union(nlID.list2ID(neuronList0_4))))
    n_ = []
    for n in neuronList0_PT:
        if 'IT' not in n['type'] and 'CT' not in n['type'] :        
            n_.append(n)
    neuronList0_PT = n_
    neuronList0_CT = nlID.listAddRegion(nlID.ID2List(set(nlID.list2ID(neuronList0_1)).difference(nlID.list2ID(neuronList0_PT))))
    n_ = []
    for n in neuronList0_CT:
        if 'IT' not in n['type'] and 'PT' not in n['type'] :        
            n_.append(n)
    neuronList0_CT = n_
    neuronList0_IT = nlID.listAddRegion(nlID.ID2List(set(nlID.list2ID(neuronList_)).difference(nlID.list2ID(neuronList0_PT)).difference(nlID.list2ID(neuronList0_CT))))
    n_ = []
    for n in neuronList0_IT:
        if 'PT' not in n['type'] and 'CT' not in n['type'] :        
            n_.append(n)
    neuronList0_IT = n_
    """
    neuronList0_PT = neuronList0_MY.union(neuronList0_P).union(neuronList0_MB)
    neuronList0_CT = neuronList0_TH.difference(neuronList0_PT)
    neuronList0_IT = neuronList0_All.difference(neuronList0_PT).difference(neuronList0_CT)
    """
    pa.setTargetRegion('STRd')
    neuronList0_5 = pa.getNeuronList(neuronList=neuronList0_CT,checkSwc=False,side='bilateral',thresholdNum=threshold_terminal,prop_='terminal')
    neuronList0_CT = nlID.listAddRegion(nlID.ID2List(set(nlID.list2ID(neuronList0_CT)).difference(nlID.list2ID(neuronList0_5))))
    neuronList_PT.extend(neuronList0_PT)
    neuronList_CT.extend(neuronList0_CT)
    neuronList_IT.extend(neuronList0_IT)
    neuronNum_PT.append(len(neuronList0_PT))
    neuronNum_CT.append(len(neuronList0_CT))
    neuronNum_IT.append(len(neuronList0_IT))
    neuronList_CT_rm.extend(neuronList0_5)


# In[2]
dirName = '../resource/'+regionNameColor[0]+'_clusterEuclidean_20240229/'
if not os.path.exists(dirName):
    os.mkdir(dirName)

with open(dirName+'neuronList_and_num.pkl','wb') as f: 
    pickle.dump([neuronList_CT,neuronList_PT,neuronList_IT,neuronNum_CT,neuronNum_PT,neuronNum_IT,neuronList_CT_rm],f)
# with open('../resource/SS_VIS_AUD_clusterEuclidean_20230713/neuronList_and_num.pkl','rb') as f: 
#     [neuronList_CT,neuronList_PT,neuronList_IT,neuronNum_CT,neuronNum_PT,neuronNum_IT,neuronList_CT_rm] = pickle.load(f)

neuronList = neuronList_CT #________________________________________________________
neuronNum = neuronNum_CT #_________________________________________________________

dirName = dirName + 'CT/' #__________________________________________________________
if not os.path.exists(dirName):
    os.mkdir(dirName)
# In[3] get arbor length data frame of all neurons
subbrUnique,parentbrUnique = pa.getTargetRegion(neuronList=neuronList,st_level=6,root='root',higherLevel=False)
df = pa.getTargetProperty(neuronList=neuronList, prop_='project')  
ndf=(np.log2(df/1000+1))
ndf['Parent'] = pa.parentbrIpsi + pa.parentbrContra
parentbr__ = []
for item_ in pa.parentbrIpsi:
    parentbr__.append(item_[-4:]+item_[-5]+item_[0:-5])
for item_ in pa.parentbrContra:
    parentbr__.append(item_[-6:]+item_[-7]+item_[0:-7])
ndf['Parent__'] = parentbr__
nndf = ndf.sort_values(by='Parent__',ascending=False,axis = 0)
nndf.pop('Parent__')
parent_ = nndf.pop('Parent')
sub_ = list(nndf.index)
sub = []
for i in sub_[:int(len(sub_)/2)]:
    sub.append(i[:-5])
# df__ = df.sort_values(by=['DORpm-ipsi','DORpm-contra','DORsm-ipsi','DORsm-contra'],ascending=False,axis = 1)
# In[5]
cutTree = 14
dfT = nndf.T
# dfT.loc[0:neuronNum[0],regionNameColor0[0]+'-ipsi'] = 0
# dfT.loc[neuronNum[0]:neuronNum[0]+neuronNum[1],regionNameColor1[0]+'-ipsi'] = 0
# dfT.loc[neuronNum[0]+neuronNum[1]:np.array(neuronNum).sum(),regionNameColor2[0]+'-ipsi'] = 0
# dfT.pop('VERM-ipsi')
# dfT.pop('VERM-contra')
# dfT.pop('HEM-ipsi')
# dfT.pop('HEM-contra')
# lengthSSipsi = dfT.pop(regionNameColor[0]+'-ipsi')
# increaseWeight = 3
# raw1 = dfT['MY-sen-ipsi']
# dfT['MY-sen-ipsi'] = dfT['MY-sen-ipsi']+increaseWeight
# dfT['MY-sen-ipsi'][dfT['MY-sen-ipsi']==increaseWeight] = 0
# raw2 = dfT['MY-sat-ipsi']
# dfT['MY-sat-ipsi'] = dfT['MY-sat-ipsi']+increaseWeight
# dfT['MY-sat-ipsi'][dfT['MY-sat-ipsi']==increaseWeight] = 0
# raw3 = dfT['MY-mot-ipsi']
# dfT['MY-mot-ipsi'] = dfT['MY-mot-ipsi']+increaseWeight
# dfT['MY-mot-ipsi'][dfT['MY-mot-ipsi']==increaseWeight] = 0
# raw4 = dfT['MY-sen-contra']
# dfT['MY-sen-contra'] = dfT['MY-sen-contra']+increaseWeight
# dfT['MY-sen-contra'][dfT['MY-sen-contra']==increaseWeight] = 0
# raw5 = dfT['MY-sat-contra']
# dfT['MY-sat-contra'] = dfT['MY-sat-contra']+increaseWeight
# dfT['MY-sat-contra'][dfT['MY-sat-contra']==increaseWeight] = 0
# raw6 = dfT['MY-mot-contra']
# dfT['MY-mot-contra'] = dfT['MY-mot-contra']+increaseWeight
# dfT['MY-mot-contra'][dfT['MY-mot-contra']==increaseWeight] = 0
# raw7 = dfT['P-sen-ipsi']
# dfT['P-sen-ipsi'] = dfT['P-sen-ipsi']+increaseWeight
# dfT['P-sen-ipsi'][dfT['P-sen-ipsi']==increaseWeight] = 0
# raw8 = dfT['P-sat-ipsi']
# dfT['P-sat-ipsi'] = dfT['P-sat-ipsi']+increaseWeight
# dfT['P-sat-ipsi'][dfT['P-sat-ipsi']==increaseWeight] = 0
# raw9 = dfT['P-mot-ipsi']
# dfT['P-mot-ipsi'] = dfT['P-mot-ipsi']+increaseWeight
# dfT['P-mot-ipsi'][dfT['P-mot-ipsi']==increaseWeight] = 0
# raw10 = dfT['P-sen-contra']
# dfT['P-sen-contra'] = dfT['P-sen-contra']+increaseWeight
# dfT['P-sen-contra'][dfT['P-sen-contra']==increaseWeight] = 0
# raw11 = dfT['P-sat-contra']
# dfT['P-sat-contra'] = dfT['P-sat-contra']+increaseWeight
# dfT['P-sat-contra'][dfT['P-sat-contra']==increaseWeight] = 0
# raw12 = dfT['P-mot-contra']
# dfT['P-mot-contra'] = dfT['P-mot-contra']+increaseWeight
# dfT['P-mot-contra'][dfT['P-mot-contra']==increaseWeight] = 0
dfT = dfT.reset_index(drop = True)
Z = hierarchy.linkage(dfT,  method='ward',
                      metric='euclidean', optimal_ordering=False)
fig = plt.figure(figsize=(3.5, 1.5), dpi=300)
ax = fig.add_subplot(1, 1, 1) 
ax.set_ylabel("Distance") 
color_list = ['r','g','b','c','m','y','chocolate','gold','lawngreen','dodgerblue','blueviolet','hotpink',
              'lightcoral','darkred','orangered','saddlebrown','orange','khaki','yellowgreen','lightgreen',
              'cyan','skyblue','slateblue','indigo','violet','deeppink','pink','gray']
hierarchy.set_link_color_palette(color_list)
dn = hierarchy.dendrogram(Z, labels=['']*(Z.shape[0]+1),color_threshold=cutTree,
                          above_threshold_color='k')
# plt.show()
# # In[5-1] Silhouette Coefficient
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
# ax.set_ylabel("Silhouette Coefficient")
# ax.plot(Z[1:,2],score)
# ax = fig.add_subplot(2, 2, 4)
# ax.set_xlabel("Cluster number")
# ax.set_ylabel("Silhouette Coefficient")  
# ax.plot(clusterNum,score)
# ax = fig.add_subplot(2, 2, 3)  
# ax.set_xlabel("Cluster number")
# ax.set_ylabel("Distance")  
# ax.scatter(clusterNum,Z[1:,2])
fig.savefig((dirName+regionNameColor[0]+'clusterScore_{:0>3d}cells.pdf'.format(len(neuronList))),format='pdf')
# fig.savefig(dirName+regionNameColor[0]+'clusterScore.png')
# plt.show()

# In[2-2-1]
df_c = pd.DataFrame()
df_c['leaves'] = dn['leaves']
df_c['leaves_color_list'] = dn['leaves_color_list']
df_c.index = np.asarray(dfT.index)[dn['leaves']]
df_c = df_c.sort_values(by='leaves',ascending=True,axis = 0)

color_list_dic = {}
colormap = []
ii = 0
for c in color_list:
    color_list_dic[c] = ii
    colormap.append(matplotlib.colors.to_rgb(c))
    ii += 1
    
cluster = []
for i in df_c['leaves_color_list']:
    cluster.append(color_list_dic.get(i)) 

# # In[5-2]
# temp = max(score)
# maxScoreInd = score.index(temp)
# print(Z[maxScoreInd+1,2])
# cluster = hierarchy.cut_tree(Z, height=Z[maxScoreInd+1,2]) # automatic
# cluster = hierarchy.cut_tree(Z, height=cutTree) # Customized, height=6.5 for SS, height=8 for VIS
dfT['Cluster'] = cluster
clusterTag = sorted(np.unique(cluster))
print(clusterTag)
cluster_ = dfT.pop("Cluster")

# # In[2]
lut1 = dict(zip(parent_.unique(), sns.color_palette("tab10",len(pa.parentbrUnique))*2))
c_parent = parent_.map(lut1)
# c_cent = (len(clusterTag)+3)//2
# cc = sns.diverging_palette(10,100, s=80, l=30, n=len(clusterTag)+3)
# cc.remove(cc[c_cent]);  cc.remove(cc[c_cent-1]);  cc.remove(cc[c_cent-1])
# lut2 = dict(zip(cluster_.unique(),cc))
# c_cluster = cluster_.map(lut2)
lut2 = dict(zip(sorted(cluster_.unique()),color_list))
c_cluster = cluster_.map(lut2)
# colors = pd.concat([c_parent, c_cluster],axis=1,ignore_index=False)
g = sns.clustermap(dfT.T, fmt="d", metric='euclidean', method='ward', cmap='plasma',
                   xticklabels=False, yticklabels=True, row_cluster=False, 
                   col_colors=c_cluster, row_colors=c_parent)

species = pd.Series(data = c_parent)
lut = dict(zip(pd.Series(parent_).unique(), species.unique()))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Parent',
           bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
fig = g.fig
fig.savefig(dirName+regionNameColor[0]+'clusterHeatmap_parentLegend.pdf',format='pdf')

species = pd.Series(data = c_cluster)
lut = dict(sorted(zip(pd.Series(cluster_).unique(), species.unique())))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Cluster',
            bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
fig = g.fig
fig.savefig(dirName+regionNameColor[0]+'clusterHeatmap_clusterLegend.pdf',format='pdf')

# In[6] show neuron
clusterSorted = cluster_.sort_values()
clusterSortedDf=pd.DataFrame(clusterSorted)
clusterSortedDf.reset_index(inplace=True)
neuronvis = nv.neuronVis((800,600))
colorIndex = 0
jj = 0
cellNum = []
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
                with open((dirName+regionNameColor[0]+'_neuronList_cluster_{:0>3d}_{:0>3d}cells.json').\
                          format(tag,len(clusterNeuronList)), 'w') as result_file:
                    json.dump(clusterNeuronList, result_file) 
                neuronvis.addNeuronByList(clusterNeuronList,mirrorToRight=True,
                                          color=colormap[colorIndex],somaColor=[(0.3,0.3,0.3)],dendriteHide=True)                
                colorIndex = (colorIndex+1) % len(colormap)
                neuronvis.addRegion(regionNameColor0[0],regionNameColor0[1])
                neuronvis.addRegion(regionNameColor1[0],regionNameColor1[1])
                neuronvis.addRegion(regionNameColor2[0],regionNameColor2[1])
                neuronvis.render.setLineWidth(1)
                neuronvis.render.setBackgroundColor([1,1,1])
                neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
                neuronvis.render.savepng((dirName+regionNameColor[0]+'_cluster_{:0>3d}_{:0>3d}cells_dorsal_{}.png').\
                                          format(tag,len(clusterNeuronList),color_list[colorIndex]))
                neuronvis.render.setLookAt(eye=(0,0,20000),center=(0,0,0),up=(-1,0,0)) # right
                neuronvis.render.savepng((dirName+regionNameColor[0]+'_cluster_{:0>3d}_{:0>3d}cells_right_{}.png').\
                                          format(tag,len(clusterNeuronList),color_list[colorIndex]))
                neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
                neuronvis.render.savepng((dirName+regionNameColor[0]+'_cluster_{:0>3d}_{:0>3d}cells_posterior_{}.png').\
                                          format(tag,len(clusterNeuronList),color_list[colorIndex]))
                neuronvis.clear() 
                cellNum.append(len(clusterNeuronList))
        else:
            with open((dirName+regionNameColor[0]+'_neuronList_cluster_{:0>3d}_{:0>3d}cells.json').\
                      format(tag,len(clusterNeuronList)), 'w') as result_file:
                json.dump(clusterNeuronList, result_file)   
            neuronvis.addNeuronByList(clusterNeuronList,mirrorToRight=True,
                                      color=colormap[colorIndex],somaColor=[(0.3,0.3,0.3)],dendriteHide=True)                
            colorIndex = (colorIndex+1) % len(colormap)
            neuronvis.addRegion(regionNameColor0[0],regionNameColor0[1])
            neuronvis.addRegion(regionNameColor1[0],regionNameColor1[1])
            neuronvis.addRegion(regionNameColor2[0],regionNameColor2[1])
            neuronvis.render.setLineWidth(1)
            neuronvis.render.setBackgroundColor([1,1,1])
            neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
            neuronvis.render.savepng((dirName+regionNameColor[0]+'_cluster_{:0>3d}_{:0>3d}cells_dorsal_{}.png').\
                                      format(tag,len(clusterNeuronList),color_list[colorIndex]))
            neuronvis.render.setLookAt(eye=(0,0,20000),center=(0,0,0),up=(-1,0,0)) # right
            neuronvis.render.savepng((dirName+regionNameColor[0]+'_cluster_{:0>3d}_{:0>3d}cells_right_{}.png').\
                                      format(tag,len(clusterNeuronList),color_list[colorIndex]))
            neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
            neuronvis.render.savepng((dirName+regionNameColor[0]+'_cluster_{:0>3d}_{:0>3d}cells_posterior_{}.png').\
                                      format(tag,len(clusterNeuronList),color_list[colorIndex]))
            neuronvis.clear() 
            cellNum.append(len(clusterNeuronList))
            jj += 1
            break
neuronvis.render.closeWindow()

# # In[7] terminal distribution
# cellNum = [93, 171, 69, 74, 462, 79, 85]
# clusterTag = [0, 1, 2, 3, 4, 5, 6]
pa.getParentbr(subbrUnique_=sub)
dfAllMean1 = pd.DataFrame()
for tag in clusterTag:
    with open((dirName+regionNameColor[0]+'_neuronList_cluster_{:0>3d}_{:0>3d}cells.json').format(tag,cellNum[tag]), 'r') as result_file:
        neuronList_ = json.load(result_file)   
        print(len(neuronList_))
    df_T = pa.getTargetProperty(neuronList=neuronList_, prop_='terminal')  
    name_ = 'dfCluster '+'{:0>2d}'.format(tag)
    locals()[name_] = df_T   
    dfMean = np.mean(df_T,axis=1)
    dfMean = pd.DataFrame(dfMean)
    dfMean.columns = [name_[2:]]
    dfAllMean1[name_[2:]] = dfMean[name_[2:]]
dfAllMean1['Parent'] = pa.parentbrIpsi + pa.parentbrContra
dfAllMean1_ipsi = dfAllMean1.iloc[:len(pa.parentbrIpsi),:]
dfAllMean1_cotra = dfAllMean1.iloc[len(pa.parentbrIpsi):,:]
dfAllMean = pd.concat([dfAllMean1_cotra,dfAllMean1_ipsi],axis=0)
# dfAllMean = dfAllMean1.iloc[::-1]
# dfAllMean = dfAllMean.drop(regionNameColor[0]+'-ipsi',axis=0)
# dfAllMean = dfAllMean.drop('VERM-ipsi',axis=0)
# dfAllMean = dfAllMean.drop('VERM-contra',axis=0)
# dfAllMean = dfAllMean.drop('HEM-ipsi',axis=0)
# dfAllMean = dfAllMean.drop('HEM-contra',axis=0)
parent_ = dfAllMean.pop('Parent')
# dfAllMean1 = dfAllMean1.drop('SS-ipsi',axis=0)
# parent1_ = dfAllMean1.pop('Parent')

# # In[7-1]
fig = plt.figure(figsize=[6,8])
ax = plt.axes((0.2,0.1,0.6,0.88))
scatter_ = ax.scatter(np.asarray([range(dfAllMean.shape[1])]*dfAllMean.shape[0]),
                      np.asarray([range(dfAllMean.shape[0])]*dfAllMean.shape[1]).T,
                      s = dfAllMean[dfAllMean>1].fillna(0))

plt.xticks(ticks=range(dfAllMean.shape[1]),labels=dfAllMean.columns,rotation=45)
plt.yticks(ticks=range(dfAllMean.shape[0]),labels=dfAllMean.index)
plt.xlim([0-0.5,dfAllMean.shape[1]-0.5])
plt.ylim([0-1,dfAllMean.shape[0]])
ax.plot([0-0.5,dfAllMean.shape[1]-0.5],[dfAllMean.shape[0]/2-0.5,dfAllMean.shape[0]/2-0.5],'--')
# ax.plot([0-0.5,dfAllMean.shape[1]-0.5],[dfAllMean.shape[0]/2,dfAllMean.shape[0]/2],'--')

# # In[7-2] br shade
# layerName = []
# # for ln in pa.parentbrUnique[::-1]:
# for ln in pa.parentbrUnique:
#     layerName.append(ln+'-contra')
# # for ln in pa.parentbrUnique[::-1]:
# for ln in pa.parentbrUnique:
#     layerName.append(ln+'-ipsi')
# # layerName_ = pa.parentbrIpsi + pa.parentbrContra
layerName = parent_.unique()
layerName_ = list(parent_)
fontsize = 10
ii = 0
ymin = 0 - 0.5
tx = ax.get_xlim()[1]*1.02

for ln in layerName[:int(len(layerName)/2)]:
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
    
for ln in layerName[int(len(layerName)/2):]:
    layer = layerName_.index(ln)+layerName_.count(ln)-1+0.5
    ymax = layer
    ymean = (ymin + ymax) / 2    
    if (ii % 2) == (len(pa.parentbrUnique) % 2):
        ax.axhspan(ymin, ymax, color='grey', alpha=0.2, linewidth=0)
    # else:
    #     ax.axhspan(ymin, ymax, color='grey', alpha=0.1, linewidth=0)
    if fontsize>0:
        ax.text(tx, ymean, ln, fontdict={'va':'center', 'ha':'left', 'fontsize':fontsize})    
    ymin = ymax
    ii += 1

ax.legend(*scatter_.legend_elements("sizes",4), loc="upper right", title="Terminal number") #!!!!!!!!!!
plt.savefig(dirName+regionNameColor[0]+'_terminalNum_scatter.pdf',format='pdf')
# plt.savefig(dirName+regionNameColor[0]+'_terminalNum_scatter.png')

# # In[9] alluvial diagram
dfAllMean_arr = dfAllMean.values
dfAllMean_1col = dfAllMean_arr.flatten('F')
data = pd.DataFrame()
# data['Cluster'] = ['Cluster 00', 'Cluster 01', 'Cluster 02', 'Cluster 03', 'Cluster 04']*dfAllMean.shape[0]
c_ = []
for c in clusterTag:
    c_.extend(['Cluster {:0>2d}'.format(c)]*dfAllMean.shape[0])
data['Cluster'] = c_
data['Brain region'] = list(parent_)*dfAllMean.shape[1]
data['Value'] = dfAllMean_1col
data[data['Value']<1] = 0
data = data.loc[~(data==0).all(axis=1)]
data = data.sort_values(by='Brain region',ascending=True,axis = 0)
data = data.sort_values(by='Cluster',ascending=True,axis = 0)

# # In[9-1] 
fig = pex.parallel_categories(data,dimensions=['Cluster', 'Brain region'],
                color="Value", color_continuous_scale=pex.colors.sequential.Inferno)
fig.write_image(dirName+regionNameColor[0]+'_cluster2terminal_sankey.pdf',format='pdf')

# # In[8] soma depth
# cellNum = [40, 70, 44, 213, 111, 59]
# clusterTag = [0, 1, 2, 3, 4, 5]
for tag in clusterTag[:]:
    with open((dirName+regionNameColor[0]+'_neuronList_cluster_{:0>3d}_{:0>3d}cells.json').format(tag,cellNum[tag]), 'r') as result_file:
        neuronList_ = json.load(result_file)   
        print(len(neuronList_))
    somaDepth_ = pa.getSomaDepth(neuronList=neuronList_)
    data = pd.DataFrame(somaDepth_, columns=['Depth'])
    fig = plt.figure()
    ax1 = fig.add_subplot(1, 1, 1)  
    ax1 = sns.kdeplot(data=data,y='Depth',shade='fill',color=color_list[tag])
    ax1.set_ylabel("Depth ($\mu$m)")  
    ax1.set_ylim([0,1250])
    ax1.invert_yaxis()    
    ax1.set_title('Somas in '+regionNameColor[0])
    
    fontsize = 10
    ii = 0
    ymin = 0
    tx1 = ax1.get_xlim()[1]*(1.05)
    # tx2 = ax2.get_xlim()[1]*(1.05)
    for ln in pa.layerName:
        ymax = pa.layer[ii]
        ymean = (ymin + ymax) / 2    
        if (ii % 2) == 0:
            ax1.axhspan(ymin, ymax, color='grey', alpha=0.2, linewidth=0)
            # ax2.axhspan(ymin, ymax, color='grey', alpha=0.2, linewidth=0)
        # else:
        #     ax1.axhspan(ymin, ymax, color='grey', alpha=0.1, linewidth=0)
        if fontsize>0:
            ax1.text(tx1, ymean, ln, fontdict={'va':'center', 'ha':'left', 'fontsize':fontsize})    
            # ax2.text(tx2, ymean, ln, fontdict={'va':'center', 'ha':'left', 'fontsize':fontsize})    
        ymin = ymax
        ii += 1
        
    fig.savefig((dirName+'cluster_{:0>3d}_{:0>3d}somaLayerDistribution.pdf').format(tag,len(somaDepth_)),format='pdf')
    fig.savefig((dirName+'cluster_{:0>3d}_{:0>3d}somaLayerDistribution.png').format(tag,len(somaDepth_)))

# # In[9] local projection analysis
# # cellNum = [405, 269, 813, 264, 454]
# # clusterTag = [0, 1, 2, 3, 4]
# propMean = [];      propSem = []
# for tag in clusterTag[:]:
#     with open((dirName+regionNameColor[0]+'_neuronList_cluster_{:0>3d}_{:0>3d}cells.json').format(tag,cellNum[tag]), 'r') as result_file:
#         neuronList_ = json.load(result_file)   
#         print(len(neuronList_))
#     prop = []
#     for neuron in tqdm(neuronList_):
#         pa.setProperty(neuron, prop_='project')
#         ipsi, contra = pa.getPropertyBiRegion(regionName=regionNameColor[0])
#         prop.append(ipsi)
#     propMean.append(np.mean(prop))
#     propSem.append(np.std(prop)/(len(prop)**0.5))

# # # In[9-1]
# fig1 = plt.figure(figsize=(3.5, 2.5), dpi=300)
# ax1 = fig1.add_subplot(1, 1, 1)  
# bar_width = 0.7
# xtick=np.asarray(range(len(clusterTag)))
# ax1.bar(x=xtick,height=np.asanyarray(propMean)/1000,width=bar_width,label=regionNameColor[0],color=regionNameColor[1])
# ax1.errorbar(xtick,np.asanyarray(propMean)/1000,yerr=np.asanyarray(propSem)/1000,fmt='+',
#              ecolor=regionNameColor[1],color=regionNameColor[1],elinewidth=2,capsize=8)
# c_ = []
# for c in clusterTag:
#     c_.extend(['Cluster {:0>2d}'.format(c)])
# plt.xticks(xtick, c_,rotation=45)
# plt.ylabel('Projection length (mm)')
# plt.savefig(dirName+'barGraph_projection_length_in_'+regionNameColor[0]+'ipsi.pdf',format='pdf')

# # In[10] soma position analysis
# # cellNum = [259, 87, 453, 405, 219, 782]
# # clusterTag = [0, 1, 2, 3, 4, 5]
# Num_SSp = [];      Num_SSs = []
# for tag in clusterTag[:]:
#     with open((dirName+regionNameColor[0]+'_neuronList_cluster_{:0>3d}_{:0>3d}cells.json').format(tag,cellNum[tag]), 'r') as result_file:
#         neuronList_ = json.load(result_file)   
#         print(len(neuronList_))
#     SSp = 0;    SSs = 0
#     for neuron in tqdm(neuronList_):
#         if regionNameColor[0]+'p' in neuron['region']:
#             SSp += 1
#         else:
#             SSs += 1
#     Num_SSp.append(SSp)
#     Num_SSs.append(SSs)
        
# # # In[10-1]
# fig1 = plt.figure(figsize=(3.5, 2.5), dpi=300)
# ax1 = fig1.add_subplot(1, 1, 1)  
# bar_width = 0.7
# xtick=np.asarray(range(len(clusterTag)))
# ax1.bar(x=xtick,height=np.asanyarray(Num_SSp),width=bar_width,label=regionNameColor[0]+'p',color='r')
# ax1.bar(x=xtick,height=np.asanyarray(Num_SSs),width=bar_width,label=regionNameColor[0]+'s',color='b',bottom=np.asanyarray(Num_SSp))
# c_ = []
# for c in clusterTag:
#     c_.extend(['Cluster {:0>2d}'.format(c)])
# plt.xticks(xtick, c_,rotation=45)
# plt.ylabel('Number of neurons')
# plt.legend()
# plt.savefig(dirName+'barGraph_Num_'+regionNameColor[0]+'p_'+regionNameColor[0]+'s.pdf',format='pdf')

# # In[11] soma position analysis
# cellNum = [259, 87, 453, 405, 219, 782]
# clusterTag = [0, 1, 2, 3, 4, 5]
Num_SS = [];      Num_VIS = [];      Num_AUD = []
for tag in clusterTag[:]:
    with open((dirName+regionNameColor[0]+'_neuronList_cluster_{:0>3d}_{:0>3d}cells.json').format(tag,cellNum[tag]), 'r') as result_file:
        neuronList_ = json.load(result_file)   
        print(len(neuronList_))
    SS = 0;    VIS = 0;    AUD = 0
    for neuron in tqdm(neuronList_):
        if regionNameColor0[0] in neuron['region']:
            SS += 1
        elif regionNameColor1[0] in neuron['region']:
            VIS += 1
        elif regionNameColor2[0] in neuron['region']:
            AUD += 1
    Num_SS.append(SS)
    Num_VIS.append(VIS)
    Num_AUD.append(AUD)
        
# # In[11-1]
fig1 = plt.figure(figsize=(3.5, 2.5), dpi=300)
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.7
xtick=np.asarray(range(len(clusterTag)))
ax1.bar(x=xtick,height=np.asanyarray(Num_SS),width=bar_width,label=regionNameColor0[0],color=regionNameColor0[1])
ax1.bar(x=xtick,height=np.asanyarray(Num_VIS),width=bar_width,label=regionNameColor1[0],color=regionNameColor1[1],bottom=np.asanyarray(Num_SS))
ax1.bar(x=xtick,height=np.asanyarray(Num_AUD),width=bar_width,label=regionNameColor2[0],color=regionNameColor2[1],bottom=np.asanyarray(Num_SS)+np.asanyarray(Num_VIS))
c_ = []
for c in clusterTag:
    c_.extend(['Cluster {:0>2d}'.format(c)])
plt.xticks(xtick, c_,rotation=45)
plt.ylabel('Number of neurons')
plt.legend()
plt.savefig(dirName+'barGraph_somaNum_'+regionNameColor[0]+'.pdf',format='pdf')

# In[3] quantify projection strength
# name_ = 'IT' #______________________________________________
# neuronList = neuronList_IT #______________________________________________
# neuronNum = neuronNum_IT #______________________________________________
# subbrUnique,parentbrUnique = pa.getTargetRegion(neuronList=neuronList,st_level=6,root='Isocortex',higherLevel=False)
# figsize = (1,5)
# rmSelf = True

name_ = 'PT' #______________________________________________
neuronList = neuronList_PT #______________________________________________
neuronNum = neuronNum_PT #______________________________________________
subbrUnique,parentbrUnique = pa.getTargetRegion(neuronList=neuronList,st_level=5,root='root',higherLevel=False)
figsize = (1,8)
rmSelf = False

df__ = pa.getTargetProperty(neuronList=neuronList, prop_='project')  

df__ = df__.drop('CBX-ipsi')
df__ = df__.drop('CBX-contra')
df__ = df__.drop('CBN-ipsi')
df__ = df__.drop('CBN-contra')
# a = df__.loc[~(df__==0).all(axis=1)] *****************************************************
# In[3-1] bar plot
SS_ = df__.iloc[:,0:neuronNum[0]]
# # SS_ = SS_.drop(regionNameColor0[0]+'-ipsi')
SS_raw = copy.deepcopy(SS_)
if rmSelf:
    SS_.loc[regionNameColor0[0]+'-ipsi'] = 0
SS_=(np.log2(SS_/1000+1))
SS_mean = SS_.mean(axis=1)
SS_sem = SS_.std(axis=1)/math.sqrt(np.size(SS_,1))
VIS_ = df__.iloc[:,neuronNum[0]:neuronNum[0]+neuronNum[1]]
# # VIS_ = VIS_.drop(regionNameColor1[0]+'-ipsi')
VIS_raw = copy.deepcopy(VIS_)
if rmSelf:
    VIS_.loc[regionNameColor1[0]+'-ipsi'] = 0
VIS_=(np.log2(VIS_/1000+1))
VIS_mean = VIS_.mean(axis=1)
VIS_sem = VIS_.std(axis=1)/math.sqrt(np.size(VIS_,1))
AUD_ = df__.iloc[:,neuronNum[0]+neuronNum[1]:neuronNum[0]+neuronNum[1]+neuronNum[2]]
# # AUD_ = AUD_.drop(regionNameColor2[0]+'-ipsi')
AUD_raw = copy.deepcopy(AUD_)
if rmSelf:
    AUD_.loc[regionNameColor2[0]+'-ipsi'] = 0
AUD_=(np.log2(AUD_/1000+1))
AUD_mean = AUD_.mean(axis=1)
AUD_sem = AUD_.std(axis=1)/math.sqrt(np.size(AUD_,1))

yLabel = df__.index
fig1 = plt.figure(figsize=figsize)
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.3
ytick=np.asarray(range(len(yLabel)))
ax1.barh(y=ytick,width=np.asanyarray(SS_mean),height=bar_width,label=regionNameColor0[0],color=regionNameColor0[1])
ax1.barh(y=ytick+bar_width,width=np.asanyarray(VIS_mean),height=bar_width,label=regionNameColor1[0],color=regionNameColor1[1])
ax1.barh(y=ytick+2*bar_width,width=np.asanyarray(AUD_mean),height=bar_width,label=regionNameColor2[0],color=regionNameColor2[1])
ax1.invert_yaxis()
plt.yticks(ytick+bar_width, yLabel)
plt.xlabel('Axon length (log2(mm))')
plt.legend()

plt.errorbar(y=ytick,x=np.asanyarray(SS_mean),xerr=np.asanyarray(SS_sem),
             fmt='+',ms=0,ecolor=regionNameColor0[1],color=regionNameColor0[1],elinewidth=1,capsize=2,capthick=1)
plt.errorbar(y=ytick+bar_width,x=np.asanyarray(VIS_mean),xerr=np.asanyarray(VIS_sem),
             fmt='+',ms=0,ecolor=regionNameColor1[1],color=regionNameColor1[1],elinewidth=1,capsize=2,capthick=1)
plt.errorbar(y=ytick+2*bar_width,x=np.asanyarray(AUD_mean),xerr=np.asanyarray(AUD_sem),
             fmt='+',ms=0,ecolor=regionNameColor2[1],color=regionNameColor2[1],elinewidth=1,capsize=2,capthick=1)
plt.savefig(dirName+name_+'_barGraph_axonLength_'+regionNameColor[0]+'.pdf',format='pdf')

# In[3-2] one way ANOVA
p_anova = [];       p_AUD_SS = [];      p_AUD_VIS = [];     p_SS_VIS = []
for regi_ in df__.index:
    data0 = pd.DataFrame()
    data0['weight'] = SS_raw.loc[regi_]
    data0['group'] = regionNameColor0[0]
    data1 = pd.DataFrame()
    data1['weight'] = VIS_raw.loc[regi_]
    data1['group'] = regionNameColor1[0]
    data2 = pd.DataFrame()
    data2['weight'] = AUD_raw.loc[regi_]
    data2['group'] = regionNameColor2[0]
    data = pd.concat([data0,data1,data2],axis=0)
    model = ols('weight ~ group', data=data).fit()
    anova_results = sm.stats.anova_lm(model, typ=2)
    mc = multicomp.MultiComparison(data['weight'],data['group'])
    tukeyhsd_results = mc.tukeyhsd()
    # print(anova_results)
    # print(tukeyhsd_results)
    p_anova.append(anova_results.iloc[0,-1])
    p_AUD_SS.append(tukeyhsd_results.pvalues[0])
    p_AUD_VIS.append(tukeyhsd_results.pvalues[1])
    p_SS_VIS.append(tukeyhsd_results.pvalues[2])

res = pd.DataFrame()
res['p_ANOVA'] = p_anova
res['p_AUD_SS'] = p_AUD_SS
res['p_AUD_VIS'] = p_AUD_VIS
res['p_SS_VIS'] = p_SS_VIS
res = res.set_index(df__.index)

res.to_csv(dirName+name_+'_barGraph_axonLength_'+regionNameColor[0]+'_pValue.csv',sep=',',index=True,header=True)
