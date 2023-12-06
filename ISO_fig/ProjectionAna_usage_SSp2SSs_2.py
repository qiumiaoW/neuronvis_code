# -*- coding: utf-8 -*-
"""
Created on Tue Aug 23 13:55:07 2022

@author: Xie
"""
import sys,os,inspect,copy
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")
import ProjectionAna as PA
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
from scipy.stats.stats import pearsonr
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from scipy.cluster import hierarchy
import Visual as nv
import json
pa_0 = PA.ProjectionAna()
import SwcLoader
import IONData
iondata = IONData.IONData()
import RenderEdges
re = RenderEdges.RenderEdges()
from tqdm import tqdm
from sklearn.decomposition import PCA
import NeuronListID as NLID
nlID = NLID.NeuronListID()
import nrrd
import BrainRegion as BR 
br = BR.BrainRegion()
br.praseJson()
_,FP = iondata.getAnnotation()
annotation, _ = nrrd.read(FP)
from tqdm import tqdm
import math
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats import multicomp
import plotly.express as pex


layer = [120, 400, 570, 850, 1200] # in micron, SS results employing ../neuronVis/LayerThickness.py
layerName = ['L1','L2/3','L4','L5','L6']

# In[0-0]
pa = copy.deepcopy(pa_0)
# regionNameColor = ['SS',[0,0,1]]
regionNameColor_s = pa.setSourceRegion('SSp',color = [1, 0, 1])
regionNameColor_t = pa.setTargetRegion('SSs',color = [0, 1, 0])
thresholdNum = 5 # terminal number
thresholdLength = 1 # in mm
thresholdCell = 10 # cell number
prop = 'terminal'
# In[0]
neuronList = pa.getNeuronList(checkSwc=False,side='ipsi',thresholdNum=thresholdNum,prop_=prop)
neuronList = nlID.listAddInfo(neuronList)
nL_123 = [];    nL_4 = [];      nL_5 = [];      nL_6 = [];      nL_wt = []
for n in neuronList:
    if n['mouseline']:
        if 'Cux2' in n['mouseline'] or 'Wfs1' in n['mouseline'] or 'PlexinD1' in n['mouseline']:
            nL_123.append(n)
        elif 'Rorb' in n['mouseline'] or 'Scnn1a' in n['mouseline']:
            nL_4.append(n)
        elif 'Rbp4' in n['mouseline'] or 'Tlx3' in n['mouseline']:
            nL_5.append(n)
        elif 'Ntsr1' in n['mouseline'] or 'Tle4' in n['mouseline']:
            nL_6.append(n)
        else:
            # print(n['mouseline'])
            nL_wt.append(n)
    else:
        nL_wt.append(n)
neuronList_=[]
neuronList_.extend(nL_123)
neuronList_.extend(nL_4)
neuronList_.extend(nL_5)
neuronList_.extend(nL_6)
# In[0-1]
# dirName = '../resource/SS_2_VIS/'
dirName = '../resource/'+regionNameColor_s[0]+'_2_'+regionNameColor_t[0]+'_20231018_path/rmIspiSS/'
if not os.path.exists(dirName):
    os.mkdir(dirName)

# # In[1] get route
# pa.getEndPosition(regionName='root',neuronList=neuronList,mirrorToRight=False)
# # In[1-1] get route
# routes_all = []
# neuronvis = nv.neuronVis((800,600))
# point = np.zeros(7); point[1] = 12
# for ends in tqdm(pa.endPosition[0:2]):
#     routes = []
#     for end in tqdm(ends):  
#         # regionID = pa.annotation[int(end.x/10),int(end.y/10),int(end.z/10)]
#         # regionName = br.getRegion(id=regionID)
#         edge0 = SwcLoader.Edge()
#         while end.parentIndex != -1:
#             point[2:5] = [end.x,end.y,end.z]
#             p = SwcLoader.Point(point)                          
#             edge0.addPoint(p)
#             end = end.parent 
#         newTree = SwcLoader.NeuronTree()
#         newTree.edges = [edge0]
#         newTree.rootAxonEdge = edge0
#         newTree.root = edge0.data[-1]
#         neuronvis.addNeuronTree(newTree,'temp',axonColor=[1,0,0],somaHide=False,somaColor=[0,0,1],axonHide=False)
#         routes.append(newTree)
#     routes_all.append(routes)
# neuronvis.render.setBackgroundColor([1,1,1])
# neuronvis.render.run()
# neuronvis.render.closeWindow()

# In[3] get arbor length data frame of all neurons
subbrUnique,parentbrUnique = pa.getTargetRegion(neuronList=neuronList,st_level=6,root='root',higherLevel=False)
df = pa.getTargetProperty(neuronList=neuronList, prop_='project')  
# In[3] 
ndf=(np.log2(df/1000+1))
# ndf = copy.deepcopy(df)
ndf[ndf<np.log2(thresholdLength+1)] = 0
# ndf = ndf.loc[~(ndf==0).all(axis=1), :]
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
# In[5]
cutTree = 30
nndf_ = copy.deepcopy(nndf)
nndf_[nndf_>0] = 1
nndf_.loc[regionNameColor_s[0][:2]+'-ipsi',:] = 0
parent_ = parent_[nndf_.sum(axis=1)>thresholdCell]
nndf = nndf.loc[nndf_.sum(axis=1)>thresholdCell,:]
# parent_ = parent_[~(nndf==0).all(axis=1)]
# nndf = nndf.loc[~(nndf==0).all(axis=1),:]

dfT = nndf.T
# dfT.loc[0:,regionNameColor_s[0][:2]+'-ipsi'] = 0
dfT = dfT.loc[~(dfT==0).all(axis=1), :]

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
fig.savefig((dirName+regionNameColor_s[0]+'clusterScore_{:0>3d}cells.pdf'.format(len(neuronList))),format='pdf')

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
    
dfT['Cluster'] = cluster
clusterTag = sorted(np.unique(cluster))
print(clusterTag)
cluster_ = dfT.pop("Cluster")

# # In[2]
lut1 = dict(zip(parent_.unique(), sns.color_palette("prism",len(parent_.unique()))))
c_parent = parent_.map(lut1)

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
fig.savefig(dirName+regionNameColor_s[0]+'clusterHeatmap_parentLegend.pdf',format='pdf')

species = pd.Series(data = c_cluster)
lut = dict(sorted(zip(pd.Series(cluster_).unique(), species.unique())))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Cluster',
            bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
fig = g.fig
fig.savefig(dirName+regionNameColor_s[0]+'clusterHeatmap_clusterLegend.pdf',format='pdf')

# # In[6] show neuron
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
                with open((dirName+regionNameColor_s[0]+'_neuronList_cluster_{:0>3d}_{:0>3d}cells.json').\
                          format(tag,len(clusterNeuronList)), 'w') as result_file:
                    json.dump(clusterNeuronList, result_file) 
                neuronvis.addNeuronByList(clusterNeuronList,mirrorToRight=True,
                                          color=colormap[colorIndex],somaColor=[(0.3,0.3,0.3)],dendriteHide=True)                
                colorIndex = (colorIndex+1) % len(colormap)
                neuronvis.addRegion(regionNameColor_s[0],regionNameColor_s[1])
                neuronvis.addRegion(regionNameColor_t[0],regionNameColor_t[1])
                neuronvis.render.setLineWidth(1)
                neuronvis.render.setBackgroundColor([1,1,1])
                neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
                neuronvis.render.savepng((dirName+regionNameColor_s[0]+'_cluster_{:0>3d}_{:0>3d}cells_dorsal_{}.png').\
                                          format(tag,len(clusterNeuronList),color_list[colorIndex]))
                neuronvis.render.setLookAt(eye=(0,0,20000),center=(0,0,0),up=(-1,0,0)) # right
                neuronvis.render.savepng((dirName+regionNameColor_s[0]+'_cluster_{:0>3d}_{:0>3d}cells_right_{}.png').\
                                          format(tag,len(clusterNeuronList),color_list[colorIndex]))
                neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
                neuronvis.render.savepng((dirName+regionNameColor_s[0]+'_cluster_{:0>3d}_{:0>3d}cells_posterior_{}.png').\
                                          format(tag,len(clusterNeuronList),color_list[colorIndex]))
                neuronvis.clear() 
                cellNum.append(len(clusterNeuronList))
        else:
            with open((dirName+regionNameColor_s[0]+'_neuronList_cluster_{:0>3d}_{:0>3d}cells.json').\
                      format(tag,len(clusterNeuronList)), 'w') as result_file:
                json.dump(clusterNeuronList, result_file)   
            neuronvis.addNeuronByList(clusterNeuronList,mirrorToRight=True,
                                      color=colormap[colorIndex],somaColor=[(0.3,0.3,0.3)],dendriteHide=True)                
            colorIndex = (colorIndex+1) % len(colormap)
            neuronvis.addRegion(regionNameColor_s[0],regionNameColor_s[1])
            neuronvis.addRegion(regionNameColor_t[0],regionNameColor_t[1])
            neuronvis.render.setLineWidth(1)
            neuronvis.render.setBackgroundColor([1,1,1])
            neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
            neuronvis.render.savepng((dirName+regionNameColor_s[0]+'_cluster_{:0>3d}_{:0>3d}cells_dorsal_{}.png').\
                                      format(tag,len(clusterNeuronList),color_list[colorIndex]))
            neuronvis.render.setLookAt(eye=(0,0,20000),center=(0,0,0),up=(-1,0,0)) # right
            neuronvis.render.savepng((dirName+regionNameColor_s[0]+'_cluster_{:0>3d}_{:0>3d}cells_right_{}.png').\
                                      format(tag,len(clusterNeuronList),color_list[colorIndex]))
            neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
            neuronvis.render.savepng((dirName+regionNameColor_s[0]+'_cluster_{:0>3d}_{:0>3d}cells_posterior_{}.png').\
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
    with open((dirName+regionNameColor_s[0]+'_neuronList_cluster_{:0>3d}_{:0>3d}cells.json').format(tag,cellNum[tag]), 'r') as result_file:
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
plt.savefig(dirName+regionNameColor_s[0]+'_terminalNum_scatter.pdf',format='pdf')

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
fig.write_image(dirName+regionNameColor_s[0]+'_cluster2terminal_sankey.pdf',format='pdf')

# # In[8] soma depth
# cellNum = [40, 70, 44, 213, 111, 59]
# clusterTag = [0, 1, 2, 3, 4, 5]
for tag in clusterTag[:]:
    with open((dirName+regionNameColor_s[0]+'_neuronList_cluster_{:0>3d}_{:0>3d}cells.json').format(tag,cellNum[tag]), 'r') as result_file:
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
    ax1.set_title('Somas in '+regionNameColor_s[0])
    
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