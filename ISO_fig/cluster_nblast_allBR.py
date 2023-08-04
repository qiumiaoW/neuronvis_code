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
import ProjectionAna as PA
pa0 = PA.ProjectionAna()
from tqdm import tqdm
import plotly.express as pex
import pickle
import NeuronListID as NLID
nlID = NLID.NeuronListID()
import psutil


## In[0] initialization
pa = copy.deepcopy(pa0)
iondata = IONData.IONData()        
regionNameColor0 = ['SS', [1.0,0.5,1.0]] # 437 neurons
regionNameColor1 = ['VIS', [0.5,1.0,0.5]] # 84 neurons
regionNameColor2 = ['AUD', [0.5,0.5,1.0]] # 13 neurons 

regionNameColor_all = [regionNameColor0, regionNameColor1, regionNameColor2]

regionNameColor = ['SS_VIS_AUD', [0,0,0]]
threshold_terminal = 5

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
            
# In[1] get neuron list   
neuronList_PT = []
neuronList_CT = []
neuronList_IT = []
neuronNum_PT = []
neuronNum_CT = []
neuronNum_IT = []
for regionNameColor_ in regionNameColor_all:
    pa = copy.deepcopy(pa0)
    pa.setSourceRegion(regionNameColor_[0],regionNameColor_[1])
    neuronList_ = pa.getNeuronList(neuronList=[],checkSwc=False)
    ## In[0-0]
    regionNameColor_t1 = pa.setTargetRegion('TH',color=[0.5,0.5,0.5])
    neuronList0_1 = pa.getNeuronList(neuronList=neuronList_,checkSwc=False,side='bilateral',thresholdNum=0)
    regionNameColor_t2 = pa.setTargetRegion('MY',color=[0.5,0.5,0.5])
    neuronList0_2 = pa.getNeuronList(neuronList=neuronList_,checkSwc=False,side='bilateral',thresholdNum=0)
    regionNameColor_t3 = pa.setTargetRegion('P',color=[0.5,0.5,0.5])
    neuronList0_3 = pa.getNeuronList(neuronList=neuronList_,checkSwc=False,side='bilateral',thresholdNum=0)
    regionNameColor_t4 = pa.setTargetRegion('MB',color=[0.5,0.5,0.5])
    neuronList0_4 = pa.getNeuronList(neuronList=neuronList_,checkSwc=False,side='bilateral',thresholdNum=0)
    # # In[0-0-0]
    neuronList0_PT = nlID.listAddRegion(nlID.ID2List(set(nlID.list2ID(neuronList0_2)).union(nlID.list2ID(neuronList0_3)).union(nlID.list2ID(neuronList0_4))))
    neuronList0_CT = nlID.listAddRegion(nlID.ID2List(set(nlID.list2ID(neuronList0_1)).difference(nlID.list2ID(neuronList0_PT))))
    neuronList0_IT = nlID.listAddRegion(nlID.ID2List(set(nlID.list2ID(neuronList_)).difference(nlID.list2ID(neuronList0_PT)).difference(nlID.list2ID(neuronList0_CT))))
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

# In[2]
dirName = '../resource/'+regionNameColor[0]+'_nblast_20230713/'
if not os.path.exists(dirName):
    os.mkdir(dirName)


# with open(dirName+'neuronList_and_num.pkl','wb') as f: 
#     pickle.dump([neuronList_CT,neuronList_PT,neuronList_IT,neuronNum_CT,neuronNum_PT,neuronNum_IT],f)

with open(dirName+'neuronList_and_num.pkl','rb') as f: 
    [neuronList_CT,neuronList_PT,neuronList_IT,neuronNum_CT,neuronNum_PT,neuronNum_IT] = pickle.load(f)

dirName = dirName+'/IT/' #_______________________________________
if not os.path.exists(dirName):
    os.mkdir(dirName) 
neuronList = copy.deepcopy(neuronList_IT[:]) #_______________________________________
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
# print('\nNeuron Num.:',len(neuronList),'='*5,'Time:',endT - startT)
print(psutil.virtual_memory())
print('__________________________________________',startT, 'to', endT)
with open(dirName+'neuronList_and_aba.pkl','wb') as f: 
    pickle.dump([neuronList,aba],f)
# In[2-2]
with open(dirName+'neuronList_and_aba.pkl','rb') as f: 
    [neuronList,aba] = pickle.load(f)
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
# ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')

# sns.despine(trim=True, bottom=True)
# ax.set_ylabel("Distance") 
# plt.show()
# fig = plt.gcf()
# # fig.savefig(dirName+regionNameColor[0]+'dendrogram.pdf')

# In[5]
cutTree = 120
dfT = aba_dist.T
dfT = dfT.reset_index(drop = True)
Z = hierarchy.linkage(dfT,  method='ward',
                      metric='euclidean', optimal_ordering=False)
fig = plt.figure(figsize=(3.5, 1.5), dpi=300)
ax = fig.add_subplot(1, 1, 1) 
ax.set_ylabel("Distance") 
color_list = ['r','g','b','c','m','y','chocolate','gold','lawngreen','dodgerblue','blueviolet','hotpink','gray']
hierarchy.set_link_color_palette(color_list)
dn = hierarchy.dendrogram(Z, labels=['']*(Z.shape[0]+1),color_threshold=cutTree,
                          above_threshold_color='k')
# fig.savefig(dirName+regionNameColor[0]+'_dendrogram.png')
fig.savefig((dirName+regionNameColor[0]+'_dendrogram_{:0>3d}cells.pdf'.format(len(neuronList))),format='pdf')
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

# # In[5-3]
# c_cent = (len(clusterTag)+3)//2
# cc = sns.diverging_palette(10,100, s=80, l=30, n=len(clusterTag)+3)
# cc.remove(cc[c_cent]);  cc.remove(cc[c_cent-1]);  cc.remove(cc[c_cent-1])
# c_cent = (len(clusterTag)*2+3)//2
# cc = sns.diverging_palette(10,100, s=80, l=30, n=len(clusterTag)*2+3)
# cc.remove(cc[c_cent]);  cc.remove(cc[c_cent-1]);  cc.remove(cc[c_cent-1])
# cc = cc[0::2]
# lut2 = dict(zip(cluster_.unique(),cc))
# c_cluster = cluster_.map(lut2)
lut2 = dict(zip(sorted(cluster_.unique()),color_list))
c_cluster = cluster_.map(lut2)
g = sns.clustermap(dfT, fmt="d", metric='euclidean', method='ward', cmap='plasma',
                   xticklabels=False, yticklabels=False, row_cluster=True, 
                   col_colors=c_cluster)

species = pd.Series(data = c_cluster)
lut = dict(sorted(zip(pd.Series(cluster_).unique(), species.unique())))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Cluster',
            bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
fig = g.fig
fig.savefig(dirName+regionNameColor[0]+'_clusterHeatmap_clusterLegend.pdf')
fig.savefig(dirName+regionNameColor[0]+'_clusterHeatmap_clusterLegend.png')

# In[6] show neuron
# import pickle
# with open('CA1_objs1.pkl','rb') as f:  # Python 3: open(..., 'rb')
#    df2,Z,score, cluster_, clusterTag, dirName,regionNameColor,neuronList = pickle.load(f)
# In[6-1]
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
                neuronvis.render.savepng((dirName+regionNameColor[0]+'_cluster_{:0>3d}_{:0>3d}cells_dorsal.png').\
                                         format(tag,len(clusterNeuronList)))
                neuronvis.render.setLookAt(eye=(0,0,20000),center=(0,0,0),up=(-1,0,0)) # right
                neuronvis.render.savepng((dirName+regionNameColor[0]+'_cluster_{:0>3d}_{:0>3d}cells_right.png').\
                                         format(tag,len(clusterNeuronList)))
                neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
                neuronvis.render.savepng((dirName+regionNameColor[0]+'_cluster_{:0>3d}_{:0>3d}cells_posterior.png').\
                                         format(tag,len(clusterNeuronList)))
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
            neuronvis.render.savepng((dirName+regionNameColor[0]+'_cluster_{:0>3d}_{:0>3d}cells_dorsal.png').\
                                     format(tag,len(clusterNeuronList)))
            neuronvis.render.setLookAt(eye=(0,0,20000),center=(0,0,0),up=(-1,0,0)) # right
            neuronvis.render.savepng((dirName+regionNameColor[0]+'_cluster_{:0>3d}_{:0>3d}cells_right.png').\
                                     format(tag,len(clusterNeuronList)))
            neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
            neuronvis.render.savepng((dirName+regionNameColor[0]+'_cluster_{:0>3d}_{:0>3d}cells_posterior.png').\
                                     format(tag,len(clusterNeuronList)))
            neuronvis.clear() 
            cellNum.append(len(clusterNeuronList))
            jj += 1
            break
neuronvis.render.closeWindow()

# # In[7] terminal distribution
# cellNum = [82, 66, 97]
# clusterTag = [0, 1, 2]
subbrUnique,parentbrUnique = pa.getTargetRegion(neuronList=neuronList,st_level=6,root='root',higherLevel=False)
dfAllMean1 = pd.DataFrame()
for tag in clusterTag:
    with open((dirName+regionNameColor[0]+'_neuronList_cluster_{:0>3d}_{:0>3d}cells.json').format(tag,cellNum[tag]), 'r') as result_file:
        neuronList_ = json.load(result_file)   
        print(len(neuronList_))
    df = pa.getTargetProperty(neuronList=neuronList_, prop_='terminal')  
    name_ = 'dfCluster '+'{:0>2d}'.format(tag)
    locals()[name_] = df   
    dfMean = np.mean(df,axis=1)
    dfMean = pd.DataFrame(dfMean)
    dfMean.columns = [name_[2:]]
    dfAllMean1[name_[2:]] = dfMean[name_[2:]]
dfAllMean1['Parent'] = pa.parentbrIpsi + pa.parentbrContra
dfAllMean1_ipsi = dfAllMean1.iloc[:len(pa.parentbrIpsi),:]
dfAllMean1_cotra = dfAllMean1.iloc[len(pa.parentbrIpsi):,:]
dfAllMean = pd.concat([dfAllMean1_cotra,dfAllMean1_ipsi],axis=0)
# dfAllMean = dfAllMean1.iloc[::-1]
# dfAllMean = dfAllMean.drop(regionNameColor[0]+'-ipsi',axis=0)
parent_ = dfAllMean.pop('Parent')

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
# ax.plot([0-0.5,dfAllMean.shape[1]-0.5],[dfAllMean.shape[0]/2-0.5,dfAllMean.shape[0]/2-0.5],'--')
ax.plot([0-0.5,dfAllMean.shape[1]-0.5],[dfAllMean.shape[0]/2,dfAllMean.shape[0]/2],'--')

# # In[7-2] br shade
layerName = []
# for ln in pa.parentbrUnique[::-1]:
for ln in pa.parentbrUnique:
    layerName.append(ln+'-contra')
# for ln in pa.parentbrUnique[::-1]:
for ln in pa.parentbrUnique:
    layerName.append(ln+'-ipsi')
# layerName_ = pa.parentbrIpsi + pa.parentbrContra
layerName_ = list(parent_)
fontsize = 10
ii = 0
ymin = 0 - 0.5
tx = ax.get_xlim()[1]*1.02

for ln in layerName[:len(pa.parentbrUnique)]:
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
    
for ln in layerName[len(pa.parentbrUnique):]:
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