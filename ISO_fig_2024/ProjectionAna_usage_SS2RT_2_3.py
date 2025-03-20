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
from tqdm import tqdm
import BrainRegion as BR 
import RenderEdges
import IONData
re = RenderEdges.RenderEdges()
br = BR.BrainRegion()
br.praseJson()
iondata = IONData.IONData()
import NeuronProcess 
import pickle
from skimage import measure,io
import trimesh
import NeuronListID as NLID
nlID = NLID.NeuronListID()
import math
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats import multicomp
import scipy
import Flatmap
flatenPara = Flatmap.createSurfaceGraph()
import cv2
from scipy.stats import zscore
import time
from itertools import compress
import nrrd
from sklearn.decomposition import PCA
import Scene
import SankeyDiagram as sd
import KDEFlatmap as KF
from statsmodels.stats.multicomp import pairwise_tukeyhsd


def distance_(p1,p2):
    return ((p1.x-p2.x)**2+(p1.y-p2.y)**2+(p1.z-p2.z)**2)**0.5

layer = [120, 400, 570, 850, 1200] # in micron, SS results employing ../neuronVis/LayerThickness.py
layerName = ['L1','L2/3','L4','L5','L6']

regionColor_all_vs = [ [[0.8,0.3,0],[1,0.7,0.2]],[[0.0,0.6,0.0],[0.4,1,0.4]],[[0,0.3,0.8],[0.2,0.7,1]] ]
regionNameColor_all = [ ['SS',[1,0.5,0]],['VIS',[0.2,0.8,0.2]],['AUD',[0,0.5,1]] ]
regionNameColor = ['SS_VIS_AUD']

thresholdLen = 1000 # in um
ipsi = True
occupyRange = 20 # in um
thresholdNum = 5
thresholdNum_TH = 2
prop_ = 'terminal'
target_ = 'RT'

# In[0-0]
pa = copy.deepcopy(pa_0)
regionNameColor_s = pa.setSourceRegion('SS',color = [(1, 0, 1)])
neuronList_SS = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)
regionNameColor_t = pa.setTargetRegion('TH',color = [(0, 1, 0)])
neuronList_SS2TH = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)
regionNameColor_t = pa.setTargetRegion('RT',color = [(0, 1, 0)])
neuronList_SS2RT = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum_TH,prop_=prop_)

pa = copy.deepcopy(pa_0)
regionNameColor_s = pa.setSourceRegion('VIS',color = [(1, 0, 1)])
neuronList_VIS = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)
regionNameColor_t = pa.setTargetRegion('TH',color = [(0, 1, 0)])
neuronList_VIS2TH = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)
regionNameColor_t = pa.setTargetRegion('RT',color = [(0, 1, 0)])
neuronList_VIS2RT = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum_TH,prop_=prop_)

pa = copy.deepcopy(pa_0)
regionNameColor_s = pa.setSourceRegion('AUD',color = [(1, 0, 1)])
neuronList_AUD = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)
regionNameColor_t = pa.setTargetRegion('TH',color = [(0, 1, 0)])
neuronList_AUD2TH = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)
regionNameColor_t = pa.setTargetRegion('RT',color = [(0, 1, 0)])
neuronList_AUD2RT = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum_TH,prop_=prop_)
# In[0-1]
# dirName = '../resource/'+regionNameColor_s[0]+'_2_'+regionNameColor_t[0]+'_20230708/'
dirName = '../resource/2024_Ana_1/SS_VIS_AUD_2_TH_20241211/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
# with open((dirName+'neuronList_SS_VIS_AUD.pkl'), 'wb') as result_file:
#     pickle.dump((neuronList_SS,neuronList_SS2TH,neuronList_SS2RT,neuronList_VIS,neuronList_VIS2TH,neuronList_VIS2RT,
#                   neuronList_AUD,neuronList_AUD2TH,neuronList_AUD2RT), result_file) 
pa = copy.deepcopy(pa_0)

# In[7] get occupy volume in RT
with open(('../resource/2024_Ana_1/SS_VIS_AUD_2_TH_20240422/neuronList_SS_VIS_AUD.pkl'), 'rb') as result_file:
    neuronList_SS,neuronList_SS2TH,neuronList_SS2RT,neuronList_VIS,neuronList_VIS2TH,neuronList_VIS2RT,\
        neuronList_AUD,neuronList_AUD2TH,neuronList_AUD2RT = pickle.load(result_file)
        
dirName4 = dirName+'2RT/'
if not os.path.exists(dirName4):
    os.mkdir(dirName4)
    
dirName5 = dirName4 + 'keepMainBranch/'
if not os.path.exists(dirName5):
    os.mkdir(dirName5)

# regionList = pa.parentbrUnique
regionList = ['RT']

neuronList__ = neuronList_SS2RT + neuronList_VIS2RT + neuronList_AUD2RT

# In[7-1]
# regionColor = regionNameColor_t[1]
occupyVolume_ = []
axonLength_ = []
for regionName in tqdm(regionList):
    br1= br.getRegion(regionName)
    re.setRegion(regionName,[0.8,0.2,0.8])
    allBr = re.getRegionMask() # left mask only
    #In[5-0-0]
    occupyVolume = []
    axonLength = []
    for neuron in tqdm(neuronList__[:]):
        neuronTree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
        objName = dirName5+regionName+'_occupy_Volume_{}-{}.obj'.format(neuron['sampleid'], neuron['name'])
        neuronT = neuronTree
        neuronT.dendriteHide=True
        # NeuronProcess.CalculateBranchMaxDepth(neuronT)
        # maxDepthRatio = 0.5 # (0:1)
        # # deapthThres = neuronT.rootAxonEdge.maxDepth*maxDepthRatio
        # # deapthThres = 4 # other branch including 4 3,2,1,0
        # deapthThres = min([100,neuronT.rootAxonEdge.maxDepth*maxDepthRatio])
        # mainbranch=[]
        # otherBranch = []
        # # if neuronT.rootAxonEdge is None:
        # #     continue
        # for edge in neuronT.edges:
        #     if edge.maxDepth>deapthThres or edge.maxLength>neuronT.rootAxonEdge.maxLength*0.1:
        #         edge.order=0
        #         mainbranch.append(edge)
        #     else:
        #         otherBranch.append(edge)
        # newneuron=SwcLoader.NeuronTree()
        # if len(mainbranch):
        #     newneuron.edges= otherBranch
        #     newneuron.rootAxonEdge = neuronT.rootAxonEdge
        #     newneuron.root=neuronT.root
        #     newneuron.dendriteHide=True
        # neuronvis = nv.neuronVis((800,600))
        # neuronvis.addNeuronTree(newneuron,'otherBranch',[(0,1,0)],depthIntensity=False,somaHide=True)
        # neuronvis.addNeuronTree(neuronT,'neuron',[(1,0,0)],depthIntensity=False)
        # neuronvis.addRegion(regionName,regionColor)
        # neuronvis.render.setBackgroundColor([1,1,1])
        # neuronvis.render.setLineWidth(2)
        # neuronvis.render.setLookAt(eye=(0,-30000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
        # neuronvis.render.savepng((dirName+'mainBranch_{}_dorsal.png').format(objName.split('/')[-1]))
        # neuronvis.render.setLookAt(eye=(0,0,-30000),center=(0,0,0),up=(-1,0,0)) # left
        # neuronvis.render.savepng((dirName+'mainBranch_{}_left.png').format(objName.split('/')[-1]))
        # neuronvis.render.setLookAt(eye=(30000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
        # neuronvis.render.savepng((dirName+'mainBranch_{}_posterior.png').format(objName.split('/')[-1]))
        # # neuronvis.render.run()
        # neuronvis.render.closeWindow()
        axonInLen_ = 0
        rootz = int(neuronT.root.z/10)
        if allBr.shape[2]>rootz:
            somaSide = 'left'
        else:
            somaSide = 'right'
        for edge in neuronT.edges:
            pointsin = []
            axonInLen = 0
            for point in edge.data:
                # z=int(point.z/10) # left
                # z=allBr.shape[2]*2-int(point.z/10) # right
                if ipsi:
                    z=int(point.z/10) if allBr.shape[2]>rootz else allBr.shape[2]*2-int(point.z/10) # ipsi
                else:
                    z=int(point.z/10) if allBr.shape[2]<rootz else allBr.shape[2]*2-int(point.z/10) # contra
                if int(point.x/10) >= allBr.shape[0] or int(point.y/10) >= allBr.shape[1] or z >= allBr.shape[2] or point.type == 3:
                    continue 
                if allBr[int(point.x/10),int(point.y/10),z]:
                    if pointsin != []:
                        axonInLen += distance_(pointsin[-1],point)
                    pointsin.append(point)
            axonInLen_ += axonInLen
        if axonInLen_ > 0*1000:
            axonLength.append(axonInLen_)
        else:
            axonLength.append(0)
            occupyVolume.append(0)
            continue

        newNeuron1 = NeuronProcess.UpSampleFromNeuronTree(neuronT,space=10)
        v,mask = NeuronProcess.getOccupyVolume(newNeuron1,br1,occupyRange=occupyRange,ipsi=ipsi,somaSide=somaSide)
        occupyVolume.append(v)
        # # mask[mask==1] = 255
        # # nrrd.write(dirName+regionName+'_occupy_Volume_{}-{}.nrrd'.format(neuron['sampleid'], neuron['name']),mask)
        # verts,faces,_,_ = measure.marching_cubes(mask,0,method='lorensen',spacing=(10,10,10))
        # mesh = trimesh.Trimesh(vertices=verts,faces=faces)
        # mesh.export(objName)
        #In[5-0-2]
    occupyVolume_.append(occupyVolume)
    axonLength_.append(axonLength)
with open((dirName5+'occupyVolume_axonLength_regionList.pkl'), 'wb') as result_file:
    pickle.dump((occupyVolume_,axonLength_,regionList), result_file) 
# In[7-1]
with open(('../resource/2024_Ana_1/SS_VIS_AUD_2_TH_20240422/2RT/keepMainBranch/occupyVolume_axonLength_regionList.pkl'), 'rb') as result_file:
    occupyVolume_,axonLength_,regionList = pickle.load(result_file)
    
# In[7-2]
with open(('../resource/2024_Ana_1/CT_list_740.pkl'), 'rb') as result_file:
    CT_list = pickle.load(result_file)
with open(('../resource/2024_Ana_1/PT_list_786.pkl'), 'rb') as result_file:
    PT_list = pickle.load(result_file)

CT_id = nlID.list2ID(CT_list)
PT_id = nlID.list2ID(PT_list)

# def CT_PT(nL_,CT_id=CT_id,PT_id=PT_id,nlID=nlID):
#     CT_ = []
#     PT_ = []
#     Other_ = []
#     for n in nL_:
#         id_ = nlID.list2ID([n])
#         if id_[0] in CT_id:
#             CT_.append(n)
#         elif id_[0] in PT_id:
#             PT_.append(n)
#         else:
#             Other_.append(n)
#     return CT_, PT_, Other_

neuronList_ID = []
cell_type = []
scenelist = []
for n in neuronList__:
    id_ = nlID.list2ID([n])[0]
    neuronList_ID.append(id_)
    if id_ in CT_id:
        n['type'] = 'CT'
        cell_type.append(0)
    elif id_ in PT_id:
        n['type'] = 'PT'
        cell_type.append(1)
    else:
        if id_ in ['221531037.swc','221366050.swc']:  # manually inspected
            n['type'] = 'PT'
            cell_type.append(1)
        else:
            n['type'] = 'CT'
            cell_type.append(0)
        # print(n['type'])
        # cell_type.append(n['type'])
        # dic={}
        # dic['sampleid']=n['sampleid']
        # dic['name']=n['name']
        # dic['mirror']=0
        # scenelist.append(dic)
    
# neuronarray = np.array(scenelist)
# Scene.createScene(neuronarray, dirName4+'type_doubtful_{}.nv'.format(len(scenelist)))
dataframe = pd.DataFrame()
dataframe['ID'] = neuronList_ID
# In[7-2-0]
ii = 0 # in regionList
occupyVolume = occupyVolume_[ii]
axonLength = axonLength_[ii]
axonDensity = np.asarray(axonLength) / np.asarray(occupyVolume)
axonDensity[np.isinf(axonDensity)] = None

dataframe['Volume'] = occupyVolume
dataframe['Length'] = axonLength
dataframe['Density'] = axonDensity
dataframe.replace(0, np.nan, inplace=True)

data = pd.DataFrame()
data['Volume'] = dataframe['Volume']*1e-9
data['Length'] = dataframe['Length']*1e-3 # in 1e3 um
data['Density'] = dataframe['Density'] # in mm^-2

# In[7-2-1]
fig1 = plt.figure(figsize=(3,2))
ax1 = fig1.add_subplot(1, 1, 1)  
ax1 = sns.kdeplot(data=data[:len(neuronList_SS2RT)],x='Volume',shade='',cumulative=True
                  ,color=regionNameColor_all[0][1],label=regionNameColor_all[0][0])
ax1 = sns.kdeplot(data=data[len(neuronList_SS2RT):len(neuronList_SS2RT+neuronList_VIS2RT)],x='Volume',shade='',cumulative=True
                  ,color=regionNameColor_all[1][1],label=regionNameColor_all[1][0])
ax1 = sns.kdeplot(data=data[len(neuronList_SS2RT+neuronList_VIS2RT):],x='Volume',shade='',cumulative=True
                  ,color=regionNameColor_all[2][1],label=regionNameColor_all[2][0])

# ax1.set_xlabel("Volume ($\mu$m$^3$)")
ax1.set_xlabel("Volume (mm$^3$)")
ax1.set_ylabel("Cumulative probability")
# ax1.set_xlim([0,0.035])
ax1.set_ylim([0,1.1])
# ax1.invert_yaxis()    
ax1.set_title(('{}').format(regionList[ii]))
plt.legend()
plt.savefig((dirName5+regionList[ii]+'_occupy_Volume_SS_VIS_AUD.pdf'),format='pdf')

# In[7-2-2]
fig1 = plt.figure(figsize=(3,2))
ax1 = fig1.add_subplot(1, 1, 1)  
ax1 = sns.kdeplot(data=data[:len(neuronList_SS2RT)],x='Density',shade='',cumulative=True
                  ,color=regionNameColor_all[0][1],label=regionNameColor_all[0][0])
ax1 = sns.kdeplot(data=data[len(neuronList_SS2RT):len(neuronList_SS2RT+neuronList_VIS2RT)],x='Density',shade='',cumulative=True
                  ,color=regionNameColor_all[1][1],label=regionNameColor_all[1][0])
ax1 = sns.kdeplot(data=data[len(neuronList_SS2RT+neuronList_VIS2RT):],x='Density',shade='',cumulative=True
                  ,color=regionNameColor_all[2][1],label=regionNameColor_all[2][0])

# ax1.set_xlabel("Volume ($\mu$m$^3$)")
ax1.set_xlabel("Axon density (mm/mm$^3$)")
ax1.set_ylabel("Cumulative probability")
# ax1.set_xlim([0,0.035])
ax1.set_ylim([0,1.1])
# ax1.invert_yaxis()    
ax1.set_title(('{}').format(regionList[ii]))
plt.legend()
plt.savefig((dirName5+regionList[ii]+'_axon_density_SS_VIS_AUD.pdf'),format='pdf')

# In[7-2-3]
fig1 = plt.figure(figsize=(3,2))
ax1 = fig1.add_subplot(1, 1, 1)  
ax1 = sns.kdeplot(data=data[:len(neuronList_SS2RT)],x='Length',shade='',cumulative=True
                  ,color=regionNameColor_all[0][1],label=regionNameColor_all[0][0])
ax1 = sns.kdeplot(data=data[len(neuronList_SS2RT):len(neuronList_SS2RT+neuronList_VIS2RT)],x='Length',shade='',cumulative=True
                  ,color=regionNameColor_all[1][1],label=regionNameColor_all[1][0])
ax1 = sns.kdeplot(data=data[len(neuronList_SS2RT+neuronList_VIS2RT):],x='Length',shade='',cumulative=True
                  ,color=regionNameColor_all[2][1],label=regionNameColor_all[2][0])

# ax1.set_xlabel("Volume ($\mu$m$^3$)")
ax1.set_xlabel("Axon length (mm)")
ax1.set_ylabel("Cumulative probability")
# ax1.set_xlim([0,0.035])
ax1.set_ylim([0,1.1])
# ax1.invert_yaxis()    
ax1.set_title(('{}').format(regionList[ii]))
plt.legend()
plt.savefig((dirName5+regionList[ii]+'_axon_length_SS_VIS_AUD.pdf'),format='pdf')

# In[7-3] cluster
data = data.set_index(pd.Index(neuronList_ID))
dfT = zscore(data)
cutTree = 13 # 11 for VIS
Z = hierarchy.linkage(dfT,  method='ward',
                      metric='euclidean', optimal_ordering=False)
fig = plt.figure(figsize=(3.5, 1.5), dpi=300)
ax = fig.add_subplot(1, 1, 1) 
ax.set_ylabel("Distance") 
# color_list = ['r','g','b','c','m','y','chocolate','gold','lawngreen','dodgerblue','blueviolet','hotpink','gray']
color_list = ['darkmagenta','darkgreen','darkcyan','darkred','magenta','limegreen','cyan','red']
hierarchy.set_link_color_palette(color_list)
dn = hierarchy.dendrogram(Z, labels=['']*(Z.shape[0]+1),color_threshold=cutTree,
                          above_threshold_color='k')
# fig.savefig(dirName+regionNameColor[0]+'_dendrogram.png')
# fig.savefig((dirName5+regionNameColor[0]+'_dendrogram.pdf'),format='pdf')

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
    if color_list_dic.get(i) or color_list_dic.get(i) == 0:
        cluster.append(color_list_dic.get(i)+1) 
    else:
        cluster.append(-1)
cluster_n = []
for c in cluster:
    if c < 0:
        cluster_n.append(np.asarray(cluster).max()+1)
    else:
        cluster_n.append(c)
dfT['Module'] = cluster_n
clusterTag = sorted(np.unique(cluster_n))
print(clusterTag)
cluster_ = dfT.pop("Module")

modality = [0]*len(neuronList_SS2RT)+[1]*len(neuronList_VIS2RT)+[2]*len(neuronList_AUD2RT)
dfT['Modality'] = modality
Modality_ = dfT.pop("Modality")

cmap= sns.light_palette([0,0,1],reverse=True,n_colors=10)
# cmap2=sns.dark_palette('white',reverse=False,n_colors=25)
# cmap3=sns.dark_palette('white',reverse=True,n_colors=25)
cmap4=sns.light_palette([1,0,0],reverse=False,n_colors=40)
# cmap.extend(cmap2)
# cmap.extend(cmap3)
cmap.extend(cmap4)

lut2 = dict(zip(sorted(cluster_.unique()),color_list))
c_cluster = cluster_.map(lut2)

lut3 = dict(zip([0,1,2],['darkorange','limegreen','dodgerblue']))
c_modality = Modality_.map(lut3)

g = sns.clustermap(dfT.T, fmt="d", metric='euclidean', method='ward', cmap=cmap,
                   xticklabels=False, yticklabels=True, row_cluster=False, vmin=-1,vmax=4,
                   col_colors=[c_cluster,c_modality])

species = pd.Series(data = c_cluster)
lut = dict(sorted(zip(pd.Series(cluster_).unique(), species.unique())))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Module',
            bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
fig = g.fig
# fig.savefig(dirName5+regionNameColor[0]+'_clusterHeatmap_clusterLegend.pdf')

species = pd.Series(data = c_modality)
lut = dict(sorted(zip(pd.Series(Modality_).unique(), species.unique())))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Modality',
            bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
fig = g.fig
# fig.savefig(dirName5+regionNameColor[0]+'_clusterHeatmap_modalityLegend.pdf')

# In[7-3-1] resort
dfT = zscore(data)
dfT_clustered = g.data2d
column_ = dfT_clustered.T.index
dfT['Module'] = cluster_n
dfT['Modality'] = modality
dfT['Type'] = cell_type
dfT_ = dfT.T[column_]

dfT_2 = copy.deepcopy(dfT_)
dfT_2 = dfT_2.sort_values(by=['Length','Volume','Density'],ascending=False,axis = 1)
dfT_2 = dfT_2.sort_values(by=['Module','Modality'],ascending=True,axis = 1)


dfT_1 = copy.deepcopy(dfT_)
# dfT_1 = dfT_1.sort_values(by=['Module','Modality','Type'],ascending=True,axis = 1)
dfT_1 = dfT_1.sort_values(by=['Module','Modality'],ascending=True,axis = 1)
dfT_1T = dfT_1.T
cluster_ = dfT_1T.pop('Module')
Modality_ = dfT_1T.pop('Modality')
Type_ = dfT_1T.pop('Type')

lut2 = dict(zip(sorted(cluster_.unique()),color_list))
c_cluster = cluster_.map(lut2)
lut3 = dict(zip([0,1,2],['darkorange','limegreen','dodgerblue']))
c_modality = Modality_.map(lut3)
lut4 = dict(zip([0,1],['k','gray']))
c_type = Type_.map(lut4)
# g = sns.clustermap(dfT_1T.T, fmt="d", metric='euclidean', method='ward', cmap=cmap,
#                    xticklabels=False, yticklabels=True, row_cluster=False, vmin=-1,vmax=4,
#                    col_colors=[c_cluster,c_modality,c_type],col_cluster=False)
g = sns.clustermap(dfT_1T.T, fmt="d", metric='euclidean', method='ward', cmap=cmap,
                   xticklabels=False, yticklabels=True, row_cluster=False, vmin=-1,vmax=4,
                   col_colors=[c_cluster,c_modality],col_cluster=False)
fig = g.fig
# fig.savefig(dirName5+regionNameColor[0]+'_clusterHeatmap_noLegend.pdf')

# In[7-3-2] example
dfT_2T = dfT_2.T
ii = 0
modality_all = dfT_2T['Modality']
nID_ex = [dfT_2T.index[0],dfT_2T.index[1]]
for nID in dfT_2T.index:
    modality__ = dfT_2T['Modality'][nID]
    if ii>0 and modality__ != modality_all[ii-1]:
        nID_ex.append(nID)
        print(modality_all[ii-1],modality__)
    if ii>1 and modality__ == modality_all[ii-1] and modality__ != modality_all[ii-2]:
        nID_ex.append(nID)
        print(modality_all[ii-2],modality_all[ii-1],modality__)
    ii += 1

nL_ex = nlID.ID2List(nID_ex,sampleidRange=[0,6],neuronidRange=[7,10])
nL_ex = nlID.listAddInfo(nL_ex)

regionName_1 = regionList[0]
re.setRegion(regionName=regionName_1,regionColor=[0.5,0.5,0.5])
re.getRegionMask()

# In[7-3-3] show example
dirName6 = dirName5 + 'example_neuron/'
if not os.path.exists(dirName6):
    os.mkdir(dirName6)

neuronvis = nv.neuronVis((1200,900),renderModel=0) 
neuronvis.addRegion(re.regionName,re.regionColor)
ii = 0
for neuron in tqdm(nL_ex):
    pngName = nID_ex[ii]
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    edges = re.tree2edges(tree,side='right',mirrorSomaTo='right')
    if 'SS' in neuron['region']:
        color_ = regionNameColor_all[0][1]
    elif 'VIS' in neuron['region']:
        color_ = regionNameColor_all[1][1]
    else:
        color_ = regionNameColor_all[2][1]
    if edges:   
        re.buildTree(edges,somaHide=True)
        neuronvis = re.renderTree(lineWidth=3,color=color_,
                               backgroundColor=[1,1,1],clearRoot=True,clearRegion=False,axis_=False,
                               neuronvis=neuronvis,clip=[0,0,1,-5700.0])
        # re.render3D()
        re.save3View(dirName6, pngName)
        neuronvis.clear(regions=False)
    ii += 1
    time.sleep(10)
neuronvis.render.closeWindow()

# In[7-3-4]
neuronList___ = [neuronList_SS2RT,neuronList_VIS2RT,neuronList_AUD2RT]
# regionName_1 = regionList[0]
# re.setRegion(regionName=regionName_1,regionColor=[0.5,0.5,0.5])
# re.getRegionMask()
neuronvis = nv.neuronVis((1200,900),renderModel=0) 
neuronvis.addRegion(re.regionName,re.regionColor)
for ii in range(3)[0:]:
    pngName = '{}_2_'.format(regionNameColor_all[ii][0])+re.regionName    
    for neuron in tqdm(neuronList___[ii]):
        # pngName = neuronList_ID[ii]
        tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
        edges = re.tree2edges(tree,side='right',mirrorSomaTo='right')
        if edges:   
            re.buildTree(edges,somaHide=True)
            neuronvis = re.renderTree(lineWidth=1,color=regionNameColor_all[ii][1],somaColor=1-np.array(regionNameColor_all[ii][1]),
                                   backgroundColor=[1,1,1],clearRoot=True,clearRegion=False,axis_=False,
                                   neuronvis=neuronvis,clip=[0,0,1,-5700.0])
            # re.render3D()
            # re.save3View(dirName, pngName)
            # neuronvis.render.closeWindow()        
    re.save3View(dirName5,pngName,dist=10000)
    # re.addAxis()
    # re.render3D()
    # neuronvis.render.savepng(dirName5+'manual_'+pngName+'.png')
    neuronvis.clear(regions=False)
neuronvis.render.closeWindow()

# In[7-3-5]
neuronvis = nv.neuronVis((1200,900),renderModel=0) 
neuronvis.addRegion(re.regionName,re.regionColor)
pngName = '{}_2_'.format(regionNameColor[0])+re.regionName 
for ii in range(3)[0:]:   
    for neuron in tqdm(neuronList___[ii]):
        # pngName = neuronList_ID[ii]
        tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
        edges = re.tree2edges(tree,side='right',mirrorSomaTo='right')
        if edges:   
            re.buildTree(edges,somaHide=True)
            neuronvis = re.renderTree(lineWidth=1,color=regionNameColor_all[ii][1],somaColor=1-np.array(regionNameColor_all[ii][1]),
                                   backgroundColor=[1,1,1],clearRoot=True,clearRegion=False,axis_=False,
                                   neuronvis=neuronvis,clip=[0,0,1,-5700.0])
            # re.render3D()
            # re.save3View(dirName, pngName)
            # neuronvis.render.closeWindow()        
re.save3View(dirName5,pngName,dist=10000)
neuronvis.render.closeWindow()

# In[7-4] bar
dfT_2T = dfT_2.T
neuronList__ID = dfT_2T.index
neuronList__n = nlID.ID2List(neuronList__ID)
neuronList__n = nlID.listAddInfo(neuronList__n)
df_ = pd.DataFrame(neuronList__n)
level = [];     layer = []
for region_ in df_['region']:
    if 'SSp' in region_ or 'VISp' in region_ or 'AUDp' in region_ \
        and 'VISpm' not in region_ and 'VISpo' not in region_ and 'AUDpo' not in region_:
        level.append(0)
    else:
        level.append(1)
    if '5' in region_:
        layer.append(5)
    elif '6' in region_:
        layer.append(6)
    else:
        layer.append(np.nan)

dfT_2T['Level'] = level
dfT_2T['Layer'] = layer

with open((dirName5+'dfT_2T.pkl'), 'wb') as result_file:
    pickle.dump((dfT_2T,neuronList__n), result_file) 

# In[7-4-1] bar
data_pct = dfT_2T.groupby('Module')['Type'].value_counts(normalize=True).mul(100).rename('Percent').reset_index()
data_pct = data_pct.T.sort_values(by=['Module','Type','Percent'],ascending=True,axis = 1).T

fig1 = plt.figure(figsize=(2,2))
bottom = np.zeros(len(cluster_.unique()))
for ii in data_pct.index:
    ser_ = data_pct.loc[ii]
    if ii%2 == 0:
        colorInd = int(ser_['Module']-1)
    else:
        colorInd = int(ser_['Module']-1+4)
    plt.bar(ser_['Module'],ser_['Percent'],bottom=bottom[int(ser_['Module'])-1],color=color_list[colorInd],label=ser_['Type'])
    bottom[int(ser_['Module'])-1] += ser_['Percent']
    
plt.legend(title='CT vs PT')
plt.ylabel("Percentage (%)")
plt.xticks(ticks=cluster_.unique(),labels=["Cluster 1","Cluster 2","Cluster 3","Cluster 4"],rotation=45)
fig1.savefig(dirName5+'type_precentage_in_each_cluster.pdf')

# In[7-4-2] bar
data_pct = dfT_2T.groupby('Module')['Layer'].value_counts(normalize=True).mul(100).rename('Percent').reset_index()
data_pct = data_pct.T.sort_values(by=['Module','Layer','Percent'],ascending=[True,False,False],axis = 1).T
data_pct = data_pct.reset_index()
fig1 = plt.figure(figsize=(2,2))
bottom = np.zeros(len(cluster_.unique()))
for ii in data_pct.index:
    ser_ = data_pct.loc[ii]
    if ii%2 == 0:
        colorInd = int(ser_['Module']-1)
    else:
        colorInd = int(ser_['Module']-1+4)
    plt.bar(ser_['Module'],ser_['Percent'],bottom=bottom[int(ser_['Module'])-1],color=color_list[colorInd],label=ser_['Layer'])
    bottom[int(ser_['Module'])-1] += ser_['Percent']
    
plt.legend(title='6 vs 5')
plt.ylabel("Percentage (%)")
plt.xticks(ticks=cluster_.unique(),labels=["Cluster 1","Cluster 2","Cluster 3","Cluster 4"],rotation=45)
fig1.savefig(dirName5+'layer_precentage_in_each_cluster.pdf')

# In[7-4-3] bar
data_pct = dfT_2T.groupby('Module')['Modality'].value_counts(normalize=True).mul(100).rename('Percent').reset_index()
data_pct = data_pct.T.sort_values(by=['Module','Modality','Percent'],ascending=[True,True,True],axis = 1).T
data_pct = data_pct.reset_index()
fig1 = plt.figure(figsize=(2,2))
bottom = np.zeros(len(cluster_.unique()))
for ii in data_pct.index:
    ser_ = data_pct.loc[ii]
    colorInd = int(ser_['Modality'])
    plt.bar(ser_['Module'],ser_['Percent'],bottom=bottom[int(ser_['Module'])-1],color=regionNameColor_all[colorInd][1],label=ser_['Modality'])
    bottom[int(ser_['Module'])-1] += ser_['Percent']
    
plt.legend(title='SS vs VIS vs AUD')
plt.ylabel("Percentage (%)")
plt.xticks(ticks=cluster_.unique(),labels=["Cluster 1","Cluster 2","Cluster 3","Cluster 4"],rotation=45)
fig1.savefig(dirName5+'modality_precentage_in_each_cluster.pdf')

# In[7-4-4] bar
data_pct = dfT_2T.groupby('Module')['Level'].value_counts(normalize=True).mul(100).rename('Percent').reset_index()
data_pct = data_pct.T.sort_values(by=['Module','Level','Percent'],ascending=[True,True,True],axis = 1).T
data_pct = data_pct.reset_index()
fig1 = plt.figure(figsize=(2,2))
bottom = np.zeros(len(cluster_.unique()))
for ii in data_pct.index:
    ser_ = data_pct.loc[ii]
    if ii%2 == 0:
        colorInd = int(ser_['Module']-1)
    else:
        colorInd = int(ser_['Module']-1+4)
    plt.bar(ser_['Module'],ser_['Percent'],bottom=bottom[int(ser_['Module'])-1],color=color_list[colorInd],label=ser_['Level'])
    bottom[int(ser_['Module'])-1] += ser_['Percent']
    
plt.legend(title='P vs H')
plt.ylabel("Percentage (%)")
plt.xticks(ticks=cluster_.unique(),labels=["Cluster 1","Cluster 2","Cluster 3","Cluster 4"],rotation=45)
fig1.savefig(dirName5+'level_precentage_in_each_cluster.pdf')

# In[9-0] co-projection analysis
with open((dirName5+'dfT_2T.pkl'), 'rb') as result_file:
    dfT_2T,neuronList__n = pickle.load(result_file)

cluster_all = dfT_2T['Module']
cluster_id = np.array(sorted(cluster_all.unique())).astype(np.uint8)
modality_all = dfT_2T['Modality']
modality_id = np.array(sorted(modality_all.unique())).astype(np.uint8)

nL_m_cluster = []
for m_ in modality_id:
    nL_c = []
    for c_ in cluster_id:
        nL_m = []
        ind_ = 0
        for n in neuronList__n:
            if dfT_2T['Modality'][ind_]==m_:
                if dfT_2T['Module'][ind_]==c_:
                    nL_m.append(n)
            ind_ +=1        
        nL_c.append(nL_m)
    nL_m_cluster.append(nL_c)
    

# In[9-1] get brain areas
ii = 1
nL_ = nL_m_cluster[ii]
nL__ = sum(nL_,[])
# _ = pa.getProjectionPercentage(neuronList=nL__,brainRegion=[],st_level=8,root='TH',higherLevel=True,prop_='terminal',thresholdNum_=0.5,thresholdNum=thresholdNum_TH)
# brainRegion = ['RT','PF','PO','VAL','VP','VM','PoT','MG','LD','CL','Eth','LP'] # for SS
brainRegion = ['RT','LD','LP','LGv','LGd','VAL','VP','MG','AV','CL','PO','POL','SGN'] # for VIS
# brainRegion = ['RT','PIL','POL','SGN','MG','PoT','PP','LGd','VP','LP'] # for AUD
perc_i = [];    perc_c = []
df1_all = []
for nL in nL_:
    p_i,p_c,br_ = pa.getProjectionPercentage(neuronList=nL,brainRegion=brainRegion,prop_='terminal',thresholdNum_=1,thresholdNum=thresholdNum_TH,sort_br=False)
    perc_i.append(p_i)
    perc_c.append(p_c)
    df1_all.append(pa.df1)
    
with open((dirName5+regionNameColor_all[ii][0]+'_2_RT_cluster_projection_percentage_df1.pkl'), 'wb') as f:
    pickle.dump((perc_i,perc_c,br_,pa.parentbr_,df1_all), f)
    
# In[9-2] dot_bar plot
with open((dirName5+regionNameColor_all[ii][0]+'_2_RT_cluster_projection_percentage_df1.pkl'), 'rb') as f:
    perc_i,perc_c,br_,pa.parentbr_,df1_all = pickle.load(f)
    
color_list = ['darkmagenta','darkgreen','darkcyan','darkred','magenta','limegreen','cyan','red']
for ii in range(3):
    with open((dirName5+regionNameColor_all[ii][0]+'_2_RT_cluster_projection_percentage_df1.pkl'), 'rb') as f:
        perc_i,perc_c,br_,parentbr_,df1_all = pickle.load(f)
    
    xTicks = [0,1,2,3]
    arr_ = np.ones(len(br_))
    xLabel = ['Cluster 1','Cluster 2','Cluster 3','Cluster 4']
    yTicks = list(range(len(br_)))
    
    fig = plt.figure(figsize=(3, 3))
    ax = fig.add_subplot(1, 1, 1) 
    for kk in range(len(xTicks)):
        if len(perc_i[kk]) > 0:
            scatter_ = plt.scatter((xTicks[kk]-0.3)*arr_, yTicks, s=perc_i[kk]*1, c=color_list[kk])
            # plt.scatter((xTicks[kk]+0.3)*arr_, yTicks, s=perc_c[kk]*1, c=color_list[kk])
            for jj in range(len(br_)):
                # scatter_ = plt.scatter(xTicks[kk]-0.3, yTicks[jj], s=perc_i[kk][jj]*1, c=regionColor_all_vs[ii][kk])
                # plt.scatter(xTicks[kk]+0.3, yTicks[jj], s=perc_c[kk][jj]*1, c=regionColor_all_vs[ii][kk])
                if perc_i[kk][jj] != 0:
                    plt.hlines(yTicks[jj], xTicks[kk]-0.3, xTicks[kk], linestyles='solid', linewidth=perc_i[kk][jj]*0.05, color=color_list[kk])
                
                # if perc_c[kk][jj] != 0:
                #     plt.hlines(yTicks[jj], xTicks[kk], xTicks[kk]+0.3, linestyles='solid', linewidth=perc_c[kk][jj]*0.05, color=color_list[kk])
                plt.text(-0.5,yTicks[jj], br_[jj], ha='right', va='center', fontsize=10)
        plt.vlines(xTicks[kk], -0.5, len(br_)-0.5, color=color_list[kk], linestyles='-', zorder=0, linewidth=2.0)
        plt.text(xTicks[kk],-0.5, xLabel[kk], ha='center', va='bottom', fontsize=10)
    plt.xlim([xTicks[0]-0.5, xTicks[-1]+0.5])
    plt.ylim([-0.5, 13.5])
    ax.invert_yaxis()
    plt.xticks([])
    plt.yticks([])
    plt.box(False)
    # plt.legend(*scatter_.legend_elements("sizes",2), loc="best", title="Percentage (%)")
    # plt.savefig((dirName5+regionNameColor_all[ii][0]+'_2_RT_cluster_projection_percentage.pdf'),format='pdf' )

# In[9-3] fisher_exact_test
thresholdNum_ = 1
thresholdNum = thresholdNum_TH

cmap= sns.light_palette([0,0,1],reverse=True,n_colors=1)
cmap4=sns.light_palette([1,0,0],reverse=False,n_colors=4)
cmap.extend(cmap4[1:])

for ii in range(3):
    with open((dirName5+regionNameColor_all[ii][0]+'_2_RT_cluster_projection_percentage_df1.pkl'), 'rb') as f:
        perc_i,perc_c,br_,parentbr_,df1_all = pickle.load(f)
        
    df1_all_ = []
    for df1_0 in df1_all:
        if not isinstance(df1_0, pd.DataFrame):
            df1_0 = pd.DataFrame()
        df1_all_.append(df1_0)
    
    p__ = []
    for jj in range(len(df1_all)):
        df1_0 = copy.deepcopy(df1_all_[jj])
        df1_other = copy.deepcopy(pd.concat(df1_all_[:jj]+df1_all_[jj+1:],axis=1))
        
        df_out_ = pd.DataFrame()
        if df1_0.shape[1] > 2:
            for df1_0_rm0 in [df1_0, df1_other]:
                df1_0_rm0[df1_0_rm0<=thresholdNum] = 0
                df1_0_rm0[df1_0_rm0>thresholdNum] = 1
                df1_0_rm0 = df1_0_rm0.iloc[0:int(df1_0_rm0.shape[0]/2)] # ipsi
                num_ser = df1_0_rm0.T.sum()
                df_out = pd.DataFrame(num_ser)
                df_out['no'] = df1_0_rm0.shape[1]-num_ser
                df_out_ = pd.concat([df_out_,df_out],axis=1)
        else:
            df_out_ = pd.DataFrame()
        p_ = []
        br__ = []
        for br_ in df_out_.index:
            ser = df_out_.T[br_]
            data = np.array([ser[:2],ser[2:]])
            odds_ratio, p_value = scipy.stats.fisher_exact(data)
            # chi2, p_value, dof, expected = scipy.stats.chi2_contingency(data)
            p_.append(p_value)
            br__.append(br_[:-5])
        p__.append(p_)
    p__ = pd.DataFrame(p__)
    p__[p__>0.05] = 1
    p__[p__<=0.001] = 4
    p__[p__<=0.01] = 3
    p__[p__<=0.05] = 2
    p__ = p__.set_index(pd.Index(['Cluster 1', 'Cluster 2', 'Cluster 3', 'Cluster 4']))
    p__ = p__.T.set_index(pd.Index(br__))
    fig1 = plt.figure(figsize=(1.5,0.2+0.18*p__.shape[0]))
    g = sns.heatmap(p__, fmt="d", cmap=cmap,vmin=1,vmax=4,linewidths=0.5,
                    xticklabels=True, yticklabels=True)
    fig1.savefig(dirName5+regionNameColor_all[ii][0]+'_fisher_exact_test.pdf',format='pdf')

# In[9-4] chi2_test
thresholdNum_ = 1
thresholdNum = thresholdNum_TH

cmap= sns.light_palette([0,0,1],reverse=True,n_colors=1)
cmap4=sns.light_palette([1,0,0],reverse=False,n_colors=4)
cmap.extend(cmap4[1:])

for ii in range(3):
    with open((dirName5+regionNameColor_all[ii][0]+'_2_RT_cluster_projection_percentage_df1.pkl'), 'rb') as f:
        perc_i,perc_c,br_,parentbr_,df1_all = pickle.load(f)
        
    df1_all_ = []
    for df1_0 in df1_all:
        if not isinstance(df1_0, pd.DataFrame):
            df1_0 = pd.DataFrame()
        df1_all_.append(df1_0)
    
    p__ = []
    df_out_ = pd.DataFrame()
    for jj in range(len(df1_all)):
        df1_0 = copy.deepcopy(df1_all_[jj])
        if df1_0.shape[1] > 2:
            df1_0_rm0 = df1_0
            df1_0_rm0[df1_0_rm0<=thresholdNum] = 0
            df1_0_rm0[df1_0_rm0>thresholdNum] = 1
            df1_0_rm0 = df1_0_rm0.iloc[0:int(df1_0_rm0.shape[0]/2)] # ipsi
            num_ser = df1_0_rm0.T.sum()
            df_out = pd.DataFrame(num_ser)
            df_out['no'] = df1_0_rm0.shape[1] - num_ser
            df_out_ = pd.concat([df_out_,df_out],axis=1)
        else:
            # df_out_ = pd.DataFrame()
            pass
    p_ = []
    br__ = []
    p_t = []
    groupsPair = []
    for br_ in df_out_.index:
        ser = df_out_.T[br_]
        data = np.array(ser)
        data = data.reshape(-1,2)
        # chi2, p_value, dof, expected = scipy.stats.chi2_contingency(data)
        
        group_ = ['A', 'A', 'B', 'B', 'C', 'C','D','D']
        Category_ = ['Yes', 'No', 'Yes', 'No', 'Yes', 'No', 'Yes', 'No']
        Count_ = list(ser)
        dic_ = {
            'Group': group_[:len(Count_)],
            'Category': Category_[:len(Count_)],
            'Count': Count_
            }
        df = pd.DataFrame(dic_)
        tukey = pairwise_tukeyhsd(df['Count'], df['Group'], alpha=0.05)
        # print(tukey.summary())
        p_t.append(tukey.pvalues)
        groupsPair.append(tukey.groupsunique)
        
        p_.append(p_value)
        br__.append(br_[:-5])
    # p__.append(p_) # chi2 test
    p__.append(np.array(p_t))
    
    p__ = np.array(p__)[0,:,:]
    p__ = pd.DataFrame(p__)
    p__[p__==0] = 1
    p__[p__>0.05] = 1
    p__[p__<=0.001] = 4
    p__[p__<=0.01] = 3
    p__[p__<=0.05] = 2
    p__.columns = ['1 vs 2', '1 vs 3', '1 vs 4', '2 vs 3','2 vs 4','3 vs 4'][:p__.shape[1]]
    p__ = p__.set_index(pd.Index(br__))
    fig1 = plt.figure(figsize=(1.5,0.2+0.18*p__.shape[0]))
    g = sns.heatmap(p__, fmt="d", cmap=cmap,vmin=1,vmax=4,linewidths=0.5,
                    xticklabels=True, yticklabels=True)
    fig1.savefig(dirName5+regionNameColor_all[ii][0]+'_pairwise_tukeyhsd_test.pdf',format='pdf')

# In[8] co-projection analysis
st_ = 8
higherLevel = True
dirName5_1 = dirName5+'st_level{}_{}'.format(st_,higherLevel)+'/'
if not os.path.exists(dirName5_1):
    os.mkdir(dirName5_1)
pa = copy.deepcopy(pa_0)
pa.getTargetRegion(neuronList=neuronList__n, st_level=st_,root='TH',higherLevel=higherLevel)
df1 = pa.getTargetProperty(neuronList=neuronList__n, prop_=prop_)

# In[8-0]
df1_0 = copy.deepcopy(df1)
df1['Parent'] = pa.parentbrIpsi + pa.parentbrContra
parent_ = df1.pop('Parent')
df1_0[df1_0<thresholdNum_TH] = 0
df1_0_rm0 = df1_0[(df1_0.T != 0).any()]
# df1_0_rm0[df1_0_rm0<thresholdNum_TH] = 0
parent__ = parent_[(df1_0.T != 0).any()]

# In[8-1] heat map
rgb = sns.color_palette("tab10",1+len(parent__.unique()))
if len(rgb) > 3:
    rgb.pop(3)
# rgb = sns.color_palette("tab20",2+len(parent__.unique()))
# if len(rgb) > 7:
#     rgb.pop(7)
#     rgb.pop(6)
# elif len(rgb) == 7:
#     rgb.pop(6)
lut1 = dict(zip(parent__.unique(),rgb ))
c_parent = parent__.map(lut1)
g = sns.clustermap(df1_0_rm0, fmt="d", metric='euclidean', method='ward', cmap='Reds',vmax=50,
                    xticklabels=False, yticklabels=True, row_cluster=False,col_cluster=False,
                    row_colors=c_parent,col_colors=[c_cluster,c_modality])
species = pd.Series(data = c_parent)
lut = dict(zip(pd.Series(parent__).unique(), species.unique()))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Parent',
            bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
fig = g.fig
fig.savefig(dirName5_1+regionNameColor[0]+('_heatmap_parentLegend_{}neurons.pdf').format(len(neuronList__n)),format='pdf')

# In[8-2] sankey
df1_0_rm0[df1_0_rm0>0] = 1

modality_all = dfT_2T['Modality']
cluster_all = dfT_2T['Module']

df1_0_rm0_all = []
parent___all = []
ii = 1
column__ = []
for nID in df1_0_rm0.T.index:
    try:
        modality_all[ii]
        if modality_all[ii] == modality_all[ii-1]:
            column__.append(nID)
        else:
            column__.append(nID)
            df1_0_rm0_clusterModality = df1_0_rm0[column__]
            
            df_rm0 = df1_0_rm0_clusterModality[(df1_0_rm0_clusterModality.T != 0).any()]
            parent___ = parent__[(df1_0_rm0_clusterModality.T != 0).any()]
            
            df1_0_rm0_all.append(df_rm0)
            parent___all.append(parent___)
            column__ = []
    except:
        column__.append(nID)
        df1_0_rm0_clusterModality = df1_0_rm0[column__]
        
        df_rm0 = df1_0_rm0_clusterModality[(df1_0_rm0_clusterModality.T != 0).any()]
        parent___ = parent__[(df1_0_rm0_clusterModality.T != 0).any()]
        
        df1_0_rm0_all.append(df_rm0)
        parent___all.append(parent___)
        column__ = []
    ii += 1
    
    if not column__:
        m_ = int( modality_all[ii-2] )
        c_ = int( cluster_all[ii-2])
        num_ser = df_rm0.T.sum()
        num_ser = num_ser/num_ser.max()*100
        dataSum = pd.DataFrame(num_ser)
        dataSumT = dataSum.T
        dataSumT.set_index(pd.Index(['Percentage (%)']),inplace=True)
        dataSum = dataSumT.T
        dataSum['Parent area'] = parent___
        dataSum['Brain area'] = dataSum.index
        dataSum['Soma area'] = regionNameColor_all[m_][0]
        dataSum = dataSum[dataSum['Percentage (%)']>=5]
        dataSum = dataSum.sort_values(by=['Soma area','Percentage (%)','Parent area','Brain area'],ascending=False,axis = 0)
        SD = sd.SankeyDiagram()
        SD.getNodes(dataSum,notValue=[3,2,1])
        SD.getLinkes(notValue=[3,1,2],value=0)
        pic = SD.pic(title=regionNameColor_all[m_][0]+' ({} neurons) projecting to RT_subTH'.format(df_rm0.shape[1]))
        pic.render(dirName5_1+'cluster{}_'.format(c_)+regionNameColor_all[m_][0]+\
                   '_st{}_{}neurons_projection_percentage_sankey.html'.format(st_,df_rm0.shape[1]))
    
# In[8-3] show terminal
# with open((dirName5+'dfT_2T.pkl'), 'rb') as result_file:
#     dfT_2T,neuronList__n = pickle.load(result_file)

target__ = 'TH'
dirName5_2 = dirName5+'slice_terminal_in_{}/'.format(target__)
if not os.path.exists(dirName5_2):
    os.mkdir(dirName5_2)

nrrdContext = nrrd.read('../resource/average_template_10_8bit.nrrd')
average_template = nrrdContext[0]

# In[8-3-1] load mask of brain region 
pa = copy.deepcopy(pa_0)
regionNameColor_t = pa.setTargetRegion(target__,color = [(0, 1, 0)])
APList = np.asarray(range(-30,10,2))/10 # in mm
regi = regionNameColor_t[0]
br1= br.getRegion(regi)
br1.annotation()
regiMask = br1.readdata.astype(np.uint8) # left mask only
print('Region(left) mask of:',regi)

# In[8-3-2]
neuronList_all = [neuronList_SS2RT, neuronList_VIS2RT, neuronList_AUD2RT]
for kk in range(3)[:]:
    endP = pa.getEndPosition(neuronList=neuronList_all[kk])
    
    # # In[2-4]
    xyz = []
    for points in endP:
        for p in points:
            xyz.append(list(np.asarray(p.xyz)/10))
    # fig = plt.figure(figsize=(1.5, 3), dpi=300)
    ii = 1
    for AP in APList:
        x = int( (-1000*AP + 5472)/10 )
        slice_ = average_template[x,:,:]
        regiMask_ = regiMask[x,:,:]
        # regiMask_ = regiMask.sum(1).astype(np.uint8)
        regiMask_[regiMask_>0] = 255
            
        kernel = np.ones((2,2),np.uint8)
        regiMask_ = cv2.morphologyEx(regiMask_,cv2.MORPH_CLOSE,kernel)
        regiEdge_ = cv2.Canny(regiMask_,0,255)
        cv2.imshow('raw', regiMask_)
        cv2.imshow('Canny', regiEdge_)
        edgeP = []
        for ii in range(regiEdge_.shape[0]):
            for jj in range(regiEdge_.shape[1]):
                if regiEdge_[ii,jj] == 255:
                    edgeP.append([ii,jj])
        edgeP = np.asarray(edgeP)
        # # In[1-4] show template and edge
        if edgeP != []:
            fig = plt.figure()
            ax = plt.imshow(slice_,cmap='gray',vmin=0,vmax=255,zorder=0)
            plt.scatter(edgeP[:,1],edgeP[:,0],s=0.01,c=[(1,1,1)],zorder=2)
        else:
            continue
        xyz_ = []
        for p in xyz:
            if p[0]-10 < x < p[0]+10:
                # if p[2] < 570:
                p[2] = 1140 - p[2]
                xyz_.append(p)
               
        if xyz_ != []:
            plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor_all[kk][1],marker=',',zorder=1)
            
        # xyz_ = []
        # for p in xyz1:
        #     if p[0]-10 < x < p[0]+10:
        #         # if p[2] < 570:
        #         p[2] = 1140 - p[2]
        #         xyz_.append(p)
               
        # if xyz_ != []:
        #     # plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor_s[1],marker=',',zorder=1)
        #     plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=[1,1,0],marker=',',zorder=1)
        plt.box(on=False)
        plt.xticks(ticks=[])
        plt.yticks(ticks=[])
        plt.title('{} '.format(len(neuronList_all[kk]))+regionNameColor_all[kk][0]+' neurons projecting to {} \nBregma {:.2f} mm'.format(target__,AP),fontsize=20)
        ii += 1
        fig.savefig(dirName5_2+regionNameColor_all[kk][0]+'2{}_slice_AP_{:.2f}_mm_{}neurons.pdf'.format(target__,AP,len(neuronList_all[kk])))
        fig.savefig(dirName5_2+regionNameColor_all[kk][0]+'2{}_slice_AP_{:.2f}_mm_{}neurons.png'.format(target__,AP,len(neuronList_all[kk])))

# In[8-3-3] load mask of brain region 
c_set = [[0, 0, 0], [0.7, 0.7, 0], [1, 0, 1], [0, 1, 0], [1, 0, 0], [0, 0 ,1], [0, 1, 1]]
regi_all = ['TH','RT','VP','PO','VAL','PF']
# regi_all = ['TH','RT','LP','LD','LGd','LGv']
# regi_all = ['TH','RT','SGN','POL','PoT','PIL','MG']
kk = 0
fig = plt.figure()
ax1 = fig.add_subplot(1, 1, 1)
ax1.invert_yaxis()
ax1.set_aspect('equal')
plt.box(on=False)
plt.xticks(ticks=[])
plt.yticks(ticks=[])
name = ''
for regi in regi_all[0:]:    
    br1= br.getRegion(regi)
    br1.annotation()
    regiMask = br1.readdata.astype(np.uint8) # left mask only
    print('Region(left) mask of:',regi)
    
    # regiMask_ = regiMask.sum(1).astype(np.uint8) # dorsal
    regiMask_ = regiMask.sum(0).astype(np.uint8) # posterior
    regiMask_[regiMask_>0] = 255
        
    kernel = np.ones((2,2),np.uint8)
    regiMask_ = cv2.morphologyEx(regiMask_,cv2.MORPH_CLOSE,kernel)
    regiEdge_ = cv2.Canny(regiMask_,0,255)
    cv2.imshow('raw', regiMask_)
    cv2.imshow('Canny', regiEdge_)
    edgeP = []
    for ii in range(regiEdge_.shape[0]):
        for jj in range(regiEdge_.shape[1]):
            if regiEdge_[ii,jj] == 255:
                edgeP.append([ii,jj])
    edgeP = np.asarray(edgeP)
    if edgeP != []:
        ax1.scatter(edgeP[:,1],edgeP[:,0],s=1,c=c_set[kk],zorder=len(c_set)-kk)
        font = {'color': c_set[kk],'size': 10,'zorder':len(c_set)-kk+len(c_set)}
        plt.text(np.array(edgeP[:,1]).mean(), np.array(edgeP[:,0]).mean(), regi,fontdict=font)
        name = name+'_'+regi
    else:
        continue
    kk += 1
fig.savefig(dirName5+'edge_posterior{}.pdf'.format(name))

# In[8-4] show soma positon
dirName5_3 = dirName5+'somaP_analysis/'
if not os.path.exists(dirName5_3):
    os.mkdir(dirName5_3)
    
with open((dirName5+'dfT_2T.pkl'), 'rb') as result_file:
    dfT_2T,neuronList__n = pickle.load(result_file)

cluster_all = dfT_2T['Module']
cluster_id = sorted(cluster_all.unique())

nL_cluster = []
for c_ in cluster_id:
    nL_ = []
    ind_ = 0
    for T_F in list(dfT_2T['Module']==c_):
        if T_F:
            nL_.append(neuronList__n[ind_])
        ind_ += 1
    nL_cluster.append(nL_)

# In[8-4-1]show soma in flatmap
img0 = io.imread('../resource/flatmapedge2.png')

modality_all = dfT_2T['Modality']
modality_id = sorted(modality_all.unique())

pa = copy.deepcopy(pa_0)

for c_ in cluster_id[1:]:
    c_ = int(c_)
    nL_ = nL_cluster[c_-1]
    pa.getSomaPosition(neuronList=nL_,st_level=11)
    somaDepth = pa.getSomaDepth()
    somaPosition = pa.somaPosition
    somaRegion = pa.somaRegion
    somaOut = pa.pointOut20    
    nList_ = pa.nList
    
    somaP_ = [];    somaP_flattened = []
    jj = 0
    for p in somaOut:
        somaP_.append(somaPosition[jj].xyz)
        somaP_flattened.append(Flatmap.map2Flatmap(flatenPara,np.array(p)*2,findNearest=True))
        jj += 1
    
    with open((dirName5_3+'somaP_flattened_cluster{}.pkl').format(c_), 'wb') as f:
        pickle.dump((somaP_, somaP_flattened, somaDepth, nList_, somaRegion, somaOut), f)
    
    flatmapedge = copy.deepcopy(img0)
    
    fig = plt.figure(figsize=(1, 3))
    ax1 = fig.add_subplot(1, 1, 1)
    for ii in modality_id:
        ii = int(ii)
        depth_ = []
        kk = 0
        for regi_ in somaRegion:
            if regionNameColor_all[ii][0] in regi_:
                cv2.circle(flatmapedge, (int(somaP_flattened[kk][0]), int(somaP_flattened[kk][1])),5,np.array(regionNameColor_all[ii][1])*255,-1)
                depth_.append(somaDepth[kk])
            kk += 1
        data = pd.DataFrame(depth_, columns=['Depth'])
        ax1 = sns.kdeplot( data=data,y='Depth',shade=None,color=regionNameColor_all[ii][1]
                          ,label=('With RT collateral ({} {} neurons)').format(len(depth_),regionNameColor_all[ii][0]) )
    ax1.set_ylabel("Depth ($\mu$m)")  
    ax1.set_ylim([0,1250])
    ax1.invert_yaxis()    
    # ax1.set_xlim([-0.001,0.008])
    ax1.set_title('Cluster {}'.format(c_))
    ax1.legend()
    fig.savefig(dirName5_3+'kdeplot_soma_depth_cluster{}.pdf'.format(c_),format='pdf')
        
    fig1 = plt.figure()
    plt.imshow(flatmapedge)
    plt.box(on=False)
    plt.xticks(ticks=[])
    plt.yticks(ticks=[])
    plt.savefig((dirName5_3+'soma_flatmap_cluster{}.pdf').format(c_),format='pdf' )

# In[8-4-2] ked flamap
cmap_ = ['darkorange','limegreen','dodgerblue']
kf = KF.KDEFlatmap()
mask_SS = kf.getMask(label=kf.SS_label)
mask_VIS = kf.getMask(label=kf.VIS_label)
mask_AUD = kf.getMask(label=kf.AUD_label)
mask_all = [mask_SS,mask_VIS,mask_AUD]

for c_ in cluster_id[0:]:
    c_ = int(c_)
    
    flattened_position_total = []
    flattened_position = []
    name = []
    for ii in range(3)[0:3]:
        with open('../resource/2024_Ana_1/flattened_somaP_{}.pkl'.format(regionNameColor_all[ii][0]), 'rb') as f:
            flattened_position_total_,_ = pickle.load(f)
        flattened_position_total.append(flattened_position_total_)
        name.append(regionNameColor_all[ii][0])
        with open((dirName5_3+'somaP_flattened_cluster{}.pkl').format(c_), 'rb') as f:
            somaP_, somaP_flattened, somaDepth, nList_, somaRegion, somaOut = pickle.load(f)
        somaP_f = []
        kk = 0
        for regi_ in somaRegion:
            if regionNameColor_all[ii][0] in regi_:
                somaP_f.append(somaP_flattened[kk])
            kk += 1
        if somaP_f:
            flattened_position.append(somaP_f)
                    
    fileName = 'Cluster{}'.format(c_)
    kf.kde_flatmap(flattened_position,flattened_position_total,mask_all,name,dirName5_3,fileName,cmap=cmap_,r_=10,kdeThresh=0.001)

# In[8-4-3] soma region bar
colors = ['darkred','r','lightcoral','orange','gold','darkgreen','limegreen','cyan','b']

# In[8-4-3-0] get sub region name
color_dic_all = []
for ii in range(3)[0:]:
    br_ = regionNameColor_all[ii][0]
    subbr = br.getRegion(br_).children
    subbrList = []
    for child in subbr:
        if not ('1' in child.name or '2' in child.name or '4' in child.name or '5' in child.name or '6' in child.name):
            subbrList.append(child.name)
    if not subbrList:
        subbrList.append(br_)
    
    subbrList_ = []
    for subbr_ in subbrList:
        subbr = br.getRegion(subbr_).children
        for child in subbr:
            if not ('1' in child.name or '2' in child.name or '4' in child.name or '5' in child.name or '6' in child.name):
                subbrList_.append(child.name)
        subbrList_.append(subbr_)
    
    subbrList_ = sorted(subbrList_)
    subbrList_.remove(br_+'p')
    if ii > 0:
        subbrList__ = [br_+'p']
        subbrList__.extend(subbrList_)
    else:
        subbrList__ = subbrList_
    
    color_dic = []
    jj = 0
    for area in subbrList__:
        dic_ = {}
        dic_['Area'] = area
        dic_['Color'] = colors[jj]
        color_dic.append(dic_)
        jj += 1
    color_dic_all.append(color_dic)

color_dic_all_ = [item for sublist in color_dic_all for item in sublist]
# In[8-4-4] soma region bar
# pa.getSomaPosition(neuronList=neuronList__n,st_level=9)
# ii = 0
# r__ = []
# for r_ in pa.somaRegion:
#     if regionNameColor_all[0][0] not in r_ or regionNameColor_all[1][0] not in r_ or regionNameColor_all[2][0] not in r_:
#         s = neuronList__n[ii]['region']
#         positions = [index for index, char in enumerate(s) if char.isdigit()]
#         r__.append(s[:positions[0]])
#     else:
#         r__.append(r_)
#     ii += 1

r__ = []
for n_ in neuronList__n:
    s = n_['region']
    positions = [index for index, char in enumerate(s) if char.isdigit()]
    r__.append(s[:positions[0]])

dfT_2T['Area'] = r__

data_pct = dfT_2T.groupby('Module')['Area'].value_counts(normalize=True).mul(100).rename('Percent').reset_index()
data_pct = data_pct.T.sort_values(by=['Module','Area'],ascending=True,axis = 1).T
data_pct.to_csv(dirName5_3+'somaPropotionOfEachSubArea_clusters.csv')

# In[8-4-4-1] soma region bar
areas = data_pct['Area']
bottom = np.zeros(4)
for ii in range(3)[0:]:
    column_ = []
    jj = 0
    for area in areas:
        if regionNameColor_all[ii][0] in area:
            column_.append(data_pct.index[jj])
        jj += 1
    df_ = data_pct.T[column_].T
    
    # bottom = np.zeros(4)
    fig1 = plt.figure(figsize=(2,3))
    for ind_ in df_.index:
        ser_ = df_.loc[ind_]        
        color = next((item for item in color_dic_all_ if item['Area'] == ser_['Area']), None)['Color']
        plt.bar(ser_['Module'],ser_['Percent'],bottom=bottom[int(ser_['Module'])-1],color=color,label=ser_['Area'])
        bottom[int(ser_['Module'])-1] += ser_['Percent']
        
    plt.legend(title=regionNameColor_all[ii][0]+' to RT')
    plt.ylabel("Percentage (%)")
    plt.xticks(ticks=[1,2,3,4],labels=["Cluster 1","Cluster 2","Cluster 3","Cluster 4"],rotation=45)
    plt.xlim([0.4, 4.6])
    plt.ylim([0, 110])
    fig1.savefig(dirName5_3+regionNameColor_all[ii][0]+'_cluster_precentage_1.pdf')


# In[7-5] relationship with the classification
with open(('../resource/2024_Ana_1/CT_classification.pkl'), 'rb') as result_file:
    CT_classi = pickle.load(result_file)
with open(('../resource/2024_Ana_1/PT_classification.pkl'), 'rb') as result_file:
    PT_classi = pickle.load(result_file)

# In[7-5-1]
nL__ = []
for c_ in tqdm(CT_classi):
    nID = CT_classi[c_]
    nL_ = nlID.ID2List(nID,sampleidRange=[0,6],neuronidRange=[6,9])
    nL_ = nlID.listAddInfo( nL_,neuronType='CT',classi=c_[:3]+'{:0>2d}'.format(eval(c_[3:])) )
    nL__.extend(nL_)
for c_ in tqdm(PT_classi):
    nID = PT_classi[c_]
    nL_ = nlID.ID2List(nID,sampleidRange=[0,6],neuronidRange=[6,9])
    nL_ = nlID.listAddInfo( nL_,neuronType='PT',classi=c_[:3]+'{:0>2d}'.format(eval(c_[3:])) )
    nL__.extend(nL_)

# In[7-5-2]
nType = []
classification = []
scenelist_CT = []
scenelist_PT = []
scenelist = []
nID = dfT_1T.index
neurons = nlID.ID2List(nID,sampleidRange=[0,6],neuronidRange=[7,10])
jj = 0
for n in tqdm(neurons):
    ii = 0
    for ns in nL__:
        if n['sampleid'] == ns['sampleid'] and n['name'] == ns['name']:
            nType.append(ns['newType'])
            classification.append(ns['classification'])
            # if cell_type[jj] == 0 and ns['newType'] == 'PT':
            #     dic={}
            #     dic['sampleid']=n['sampleid']
            #     dic['name']=n['name']
            #     dic['mirror']=0
            #     scenelist_CT.append(dic)
            # elif cell_type[jj] == 1 and ns['newType'] == 'CT':
            #     dic={}
            #     dic['sampleid']=n['sampleid']
            #     dic['name']=n['name']
            #     dic['mirror']=0
            #     scenelist_PT.append(dic)
            break
        ii += 1
        if ii >= len(nL__):
            nType.append('')
            classification.append(0)
            dic={}
            dic['sampleid']=n['sampleid']
            dic['name']=n['name']
            dic['mirror']=0
            scenelist.append(dic)
    jj += 1
    
# neuronarray = np.array(scenelist_CT)
# Scene.createScene(neuronarray, dirName5+'CT_doubtful_{}.nv'.format(len(scenelist_CT)))
# neuronarray = np.array(scenelist_PT)
# Scene.createScene(neuronarray, dirName5+'PT_doubtful_{}.nv'.format(len(scenelist_PT)))
# neuronarray = np.array(scenelist)
# Scene.createScene(neuronarray, dirName5+'2RT_doubtful_{}.nv'.format(len(scenelist)))

dfT_1T = dfT_1.T
dfT_1T['nType'] = nType
dfT_1T['Classification'] = classification

# # In[7-5-3]
# neurons = neuronList_SS2TH + neuronList_VIS2TH + neuronList_AUD2TH
# scenelist = []
# for n in tqdm(neurons):
#     ii = 0
#     for ns in nL__:
#         if n['sampleid'] == ns['sampleid'] and n['name'] == ns['name']:
#             break
#         ii += 1
#         if ii >= len(nL__):
#             nType.append('')
#             classification.append(0)
#             dic={}
#             dic['sampleid']=n['sampleid']
#             dic['name']=n['name']
#             dic['mirror']=0
#             scenelist.append(dic)
# neuronarray = np.array(scenelist)
# Scene.createScene(neuronarray, dirName5+'2TH_doubtful_{}.nv'.format(len(scenelist)))

with open((dirName5+'dfT_1T.pkl'), 'wb') as result_file:
    pickle.dump(dfT_1T, result_file) 
    
# In[7-5-4] bar plot
with open((dirName5+'dfT_1T.pkl'), 'rb') as result_file:
    dfT_1T = pickle.load(result_file) 

colors = ["#8B4513", "#A0522D", "#D2691E", "#8B4513", "#A52A2A",
        "#FF0000", "#DC143C", "#B22222", "#FF6347",
        "#FFA500", "#FF8C00", "#FF4500", "#FF7F50", "#FF6F00", "#FF6700", "#FFA07A",
        "#008000", "#006400", "#32CD32", "#00FF00", "#228B22", "#7FFF00", "#00FA9A", "#2E8B57",
        "#00FFFF", "#00CED1", "#20B2AA", "#48D1CC", "#AFEEEE", "#40E0D0",
        "#0000FF", "#0000CD", "#4169E1", "#1E90FF", "#6495ED", "#87CEEB", "#4682B4", "#5F9EA0",
        "#800080", "#8A2BE2", "#9370DB", "#9932CC", "#BA55D3", "#FF00FF", "#FF1493", "#FF69B4", "#EE82EE",
        "#808080", "#A9A9A9", "#D3D3D3", "#696969", "#BEBEBE", "#778899"
]
data_ = copy.deepcopy(dfT_1T)
data_ = data_.loc[data_['Classification'] != 0]
data_pct = data_.groupby('Module')['Classification'].value_counts(normalize=True).mul(100).rename('Percent').reset_index()
data_pct = data_pct.T.sort_values(by=['Classification','Module'],ascending=True,axis = 1).T

fig1 = plt.figure(figsize=(2,3))
# sns.barplot(x='Module', y='Percent', hue='Classification', data=data_pct, palette="hsv")
# plt.ylabel("Percentage (%)")
# fig1.savefig(dirName5+'classi_precentage.pdf')
df_ = data_pct.T.sort_values(by=['Module','Classification'],ascending=True,axis = 1).T
df_.to_csv(dirName5+'relationshipWithTheClassification_clusters.csv')

bottom = np.zeros(len(cluster_.unique()))
for ii in df_.index:
    ser_ = df_.loc[ii]
    if 'CT' in ser_['Classification']:
        colorInd = int(ser_['Classification'][-2:])-1+4
    else:
        colorInd = int(ser_['Classification'][-2:])+12-1+4
    plt.bar(ser_['Module'],ser_['Percent'],bottom=bottom[int(ser_['Module'])-1],color=colors[colorInd],label=ser_['Classification'])
    bottom[int(ser_['Module'])-1] += ser_['Percent']
    
plt.legend(title='Classification')
plt.ylabel("Percentage (%)")
plt.xticks(ticks=cluster_.unique(),labels=["Cluster 1","Cluster 2","Cluster 3","Cluster 4"])
fig1.savefig(dirName5+'classi_precentage_1.pdf')

# In[7-5-5] bar plot
# data_ = copy.deepcopy(dfT_1T)
# data_ = data_.loc[data_['Classification'] != 0]
data_pct = data_.groupby('nType')['Classification'].value_counts(normalize=True).mul(100).rename('Percent').reset_index()
data_pct = data_pct.T.sort_values(by=['Classification','nType'],ascending=True,axis = 1).T

fig1 = plt.figure(figsize=(2,3))
# sns.barplot(x='nType', y='Percent', hue='Classification', data=data_pct, palette="hsv")
# plt.ylabel("Percentage (%)")
# fig1.savefig(dirName5+'type_precentage.pdf')
df_ = data_pct.T.sort_values(by=['nType','Classification'],ascending=True,axis = 1).T
df_.to_csv(dirName5+'relationshipWithTheClassification_CT_PT.csv')

bottom = np.zeros(2)
for ii in df_.index:
    ser_ = df_.loc[ii]
    if 'CT' in ser_['Classification']:
        colorInd = int(ser_['Classification'][-2:])-1+4
        xTick = 1
    else:
        colorInd = int(ser_['Classification'][-2:])+12-1+4
        xTick = 2
    plt.bar(xTick,ser_['Percent'],bottom=bottom[int(xTick)-1],color=colors[colorInd],label=ser_['Classification'])
    bottom[xTick-1] += ser_['Percent']
    
plt.legend(title='Classification')
plt.ylabel("Percentage (%)")
plt.xticks(ticks=[1,2],labels=["CT","PT"])
fig1.savefig(dirName5+'type_precentage_1.pdf')

# In[7-5-6] example
dirName6 = dirName5 + 'all_neurons/'
if not os.path.exists(dirName6):
    os.mkdir(dirName6)

dist = 15000
colormap = [[0, 0, 0],[1, 0, 1], [0, 0.7, 0], [0, 0, 1],[1, 1, 0], [0, 1, 1], [1, 0, 0],
            [0.3, 0, 0],  [0, 0.3, 0], [0, 0, 0.3],[0.3, 0.3, 0], [0, 0.3, 0.3], [0.3, 0, 0.3]]
regionList = ['TH']
regionList.extend(['RT'])

re0 = copy.deepcopy(re)
re0.setRegion(regionList[0],colormap[0])
_ = re0.getRegionMask(dilateRadius=[])
# re1 = copy.deepcopy(re)
# re1.setRegion(regionList[1],colormap[1])
# _ = re1.getRegionMask(dilateRadius=(5,5,5),iterations=10) # dilate Radiusxiterationsx10 um
re2 = copy.deepcopy(re)
re2.setRegion(regionList[1],colormap[1])
_ = re2.getRegionMask(dilateRadius=[])
re_all = [re0, re2]

# In[5-0-2]
neuronvis = nv.neuronVis((800,600))
neuronvis.addRegion('RT',[(0,1,1)])
neuronvis.addRegion('TH',[(0.5,0.5,0.5)])

for nID_ in data_.index[0:]:
    ser_ = data_.loc[nID_]
    tree = iondata.getNeuronTreeByID(nID_[:6], nID_[7:])
    newNeuron1 = NeuronProcess.UpSampleFromNeuronTree(tree,space=5)
    for ii in range(len(regionList)-1,-1,-1):
        re_ = re_all[ii]
        edges = re_.tree2edges(newNeuron1)
        clip_ = []
        if edges:   
            re_.buildTree(edges,somaHide=True)
            neuronvis = re_.renderTree(lineWidth=3,color=colormap[ii],somaColor=[1,1,1],
                                           backgroundColor=[1,1,1],clearRoot=False,axis_=False,
                                           neuronvis=neuronvis,clip=clip_)
    
    neuronvis.addNeuronByID(nID_[:6], nID_[7:],somaColor=regionNameColor_all[int(ser_['Modality'])][1]
                            ,axonColor=[0.5,0.5,0.5],somaHide=False,mirrorToRight=True
                            ,axonHide=False,dendriteHide=True)
    
    # neuronvis.render.setLookAt(eye=(0,-1*dist,0),center=(0,0,0),up=(-1,0,0)) # dorsal
    # neuronvis.render.savepng(dirName6+'cluster'+str(ser_['Module'])+'_'+ser_['Classification']+'_'+'dorsal_'+nID_+'.png')
    # neuronvis.render.run()
    pngN = 'cluster'+str(ser_['Module'])+'_'+ser_['Classification']+'_'+'dorsal_'+nID_+'.png'
    re.save3View(dirName6, pngName=pngN, dist=dist, neuronvis=neuronvis)
    neuronvis.clear(root=False,neurons=True,regions=False)
neuronvis.render.closeWindow()

# In[7-4] CT vs PT
SS_ = data[:len(neuronList_SS2RT)]
VIS_ = data[len(neuronList_SS2RT):len(neuronList_SS2RT+neuronList_VIS2RT)]
AUD_ = data[len(neuronList_SS2RT+neuronList_VIS2RT):]

SS_['Type'] = nType[:len(neuronList_SS2RT)]
VIS_['Type'] = nType[len(neuronList_SS2RT):len(neuronList_SS2RT+neuronList_VIS2RT)]
AUD_['Type'] = nType[len(neuronList_SS2RT+neuronList_VIS2RT):]

Type_SS = SS_.pop('Type')
Type_VIS = VIS_.pop('Type')
Type_AUD = AUD_.pop('Type')

df_all = [SS_, VIS_, AUD_]
Type_all = [Type_SS, Type_VIS, Type_AUD]

CT_all = [];    PT_all = []
CT_mean = [];   CT_sem = []
PT_mean = [];   PT_sem = []
ii = 0
for df_ in df_all:
    CT_ = df_[Type_all[ii]=='CT']
    PT_ = df_[Type_all[ii]=='PT']
    
    CT_all.append(CT_)
    PT_all.append(PT_)
    
    CT_mean.append(CT_.mean(axis=0))
    CT_sem.append(CT_.std(axis=0)/math.sqrt(CT_.shape[0]))
    
    PT_mean.append(PT_.mean(axis=0))
    PT_sem.append(PT_.std(axis=0)/math.sqrt(PT_.shape[0]))
    ii += 1

CT_mean_df = pd.DataFrame(CT_mean)
CT_mean_df = CT_mean_df.set_index(pd.Index(['SS','VIS','AUD']))
CT_sem_df = pd.DataFrame(CT_sem)
CT_sem_df = CT_sem_df.set_index(pd.Index(['SS','VIS','AUD']))

PT_mean_df = pd.DataFrame(PT_mean)
PT_mean_df = PT_mean_df.set_index(pd.Index(['SS','VIS','AUD']))
PT_sem_df = pd.DataFrame(PT_sem)
PT_sem_df = PT_sem_df.set_index(pd.Index(['SS','VIS','AUD']))

# In[7-4-1]
ylabel = ['Volume (mm$^3$)','Length (mm)','Density (mm/mm$^3$)']
jj = 0
for prop_axon in ['Volume','Length','Density']:
    figsize = (3, 2)
    xLabel = ['SS', 'VIS','AUD']
    bar_width = 0.4
    fig1 = plt.figure(figsize=figsize)
    ax1 = fig1.add_subplot(1, 1, 1)  
    xtick=np.asarray(range(len(xLabel)))
    ax1.bar(x=xtick,width=bar_width,height=np.asanyarray(CT_mean_df[prop_axon]),label='CT',color='k')
    ax1.bar(x=xtick+bar_width,width=bar_width,height=np.asanyarray(PT_mean_df[prop_axon]),label='PT',color='gray')
    plt.xticks(xtick+bar_width/2, xLabel,rotation=0)
    # plt.ylim(0,70)
    plt.ylabel(ylabel[jj])
    plt.legend()
    
    plt.errorbar(x=xtick,y=np.asanyarray(CT_mean_df[prop_axon]),yerr=np.asanyarray(CT_sem_df[prop_axon]),
                 fmt='+',ms=0,ecolor='k',color='k',elinewidth=1,capsize=2,capthick=1)
    plt.errorbar(x=xtick+bar_width,y=np.asanyarray(PT_mean_df[prop_axon]),yerr=np.asanyarray(PT_sem_df[prop_axon]),
                 fmt='+',ms=0,ecolor='gray',color='gray',elinewidth=1,capsize=2,capthick=1)
    
    plt.savefig(dirName5+'barGraph_{}_CTvsPT_SS_VIS_AUD_1.pdf'.format(prop_axon),format='pdf')
    
    p_anova = []    
    for ii in range(len(xLabel)):
        data0 = pd.DataFrame()
        data0['weight'] = CT_all[ii][prop_axon]
        data0['group'] = 'CT'
        data1 = pd.DataFrame()
        data1['weight'] = PT_all[ii][prop_axon]
        data1['group'] = 'PT'
        data = pd.concat([data0,data1],axis=0)
        model = ols('weight ~ C(group)', data=data).fit()
        anova_results = sm.stats.anova_lm(model, typ=2)
        p_anova.append(anova_results.iloc[0,-1])
            
    res = pd.DataFrame()
    res['p_ANOVA'] = p_anova
    res = res.set_index(pd.Index(xLabel))    
    res.to_csv(dirName5+'barGraph_{}_CTvsPT_SS_VIS_AUD_pValue_1.csv'.format(prop_axon),sep=',',index=True,header=True)    
    jj += 1

# In[2] show terminal
dirName = '../resource/2024_Ana_1/SS_VIS_AUD_2_RT_20241105/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
dirName_raw = dirName
with open(('../resource/2024_Ana_1/SS_VIS_AUD_2_TH_20240422/neuronList_SS_VIS_AUD.pkl'), 'rb') as result_file:
    neuronList_SS,neuronList_SS2TH,neuronList_SS2RT,neuronList_VIS,neuronList_VIS2TH,neuronList_VIS2RT,\
        neuronList_AUD,neuronList_AUD2TH,neuronList_AUD2RT = pickle.load(result_file)

# In[2-1]
dirName1 = dirName+'slice/'
if not os.path.exists(dirName1):
    os.mkdir(dirName1)

nrrdContext = nrrd.read('../resource/average_template_10_8bit.nrrd')
average_template = nrrdContext[0]

# In[2-2] load mask of brain region 
pa = copy.deepcopy(pa_0)
regionNameColor_t = pa.setTargetRegion('RT',color = [(0, 1, 0)])
APList = np.asarray(range(-30,10,2))/10 # in mm
regi = regionNameColor_t[0]
br1= br.getRegion(regi)
br1.annotation()
regiMask = br1.readdata.astype(np.uint8) # left mask only
print('Region(left) mask of:',regi)

# In[2-3]
neuronList_all = [neuronList_SS2RT, neuronList_VIS2RT, neuronList_AUD2RT]
for kk in range(3)[2:3]:
    endP = pa.getEndPosition(neuronList=neuronList_all[kk])
    
    # # In[2-4]
    xyz = []
    for points in endP:
        for p in points:
            xyz.append(list(np.asarray(p.xyz)/10))
    # fig = plt.figure(figsize=(1.5, 3), dpi=300)
    ii = 1
    for AP in APList:
        x = int( (-1000*AP + 5472)/10 )
        slice_ = average_template[x,:,:]
        regiMask_ = regiMask[x,:,:]
        # regiMask_ = regiMask.sum(1).astype(np.uint8)
        regiMask_[regiMask_>0] = 255
            
        kernel = np.ones((2,2),np.uint8)
        regiMask_ = cv2.morphologyEx(regiMask_,cv2.MORPH_CLOSE,kernel)
        regiEdge_ = cv2.Canny(regiMask_,0,255)
        cv2.imshow('raw', regiMask_)
        cv2.imshow('Canny', regiEdge_)
        edgeP = []
        for ii in range(regiEdge_.shape[0]):
            for jj in range(regiEdge_.shape[1]):
                if regiEdge_[ii,jj] == 255:
                    edgeP.append([ii,jj])
        edgeP = np.asarray(edgeP)
        # # In[1-4] show template and edge
        if edgeP != []:
            fig = plt.figure()
            ax = plt.imshow(slice_,cmap='gray',vmin=0,vmax=255,zorder=0)
            plt.scatter(edgeP[:,1],edgeP[:,0],s=0.01,c=[(1,1,1)],zorder=2)
        else:
            continue
        xyz_ = []
        for p in xyz:
            if p[0]-10 < x < p[0]+10:
                # if p[2] < 570:
                p[2] = 1140 - p[2]
                xyz_.append(p)
               
        if xyz_ != []:
            plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor_all[kk][1],marker=',',zorder=1)
            
        # xyz_ = []
        # for p in xyz1:
        #     if p[0]-10 < x < p[0]+10:
        #         # if p[2] < 570:
        #         p[2] = 1140 - p[2]
        #         xyz_.append(p)
               
        # if xyz_ != []:
        #     # plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor_s[1],marker=',',zorder=1)
        #     plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=[1,1,0],marker=',',zorder=1)
        plt.box(on=False)
        plt.xticks(ticks=[])
        plt.yticks(ticks=[])
        plt.title('Bregma {:.2f} mm'.format(AP),fontsize=20)
        ii += 1
        fig.savefig(dirName1+regionNameColor_all[kk][0]+'2RT_slice_AP_{:.2f}_mm_2.pdf'.format(AP))
        fig.savefig(dirName1+regionNameColor_all[kk][0]+'2RT_slice_AP_{:.2f}_mm_2.png'.format(AP))

# In[3] topology
# In[3-1] get centroids in RT and soma positions
pa = copy.deepcopy(pa_0)
regionNameColor_t = pa.setTargetRegion('RT',color = [(0, 1, 0)])
neuronList_all = [neuronList_SS2RT, neuronList_VIS2RT, neuronList_AUD2RT]

for kk in [2]:
    dirName = copy.deepcopy(dirName_raw)
    regionName_1 = 'RT'
    dirName = dirName+regionNameColor_all[kk][0]+'2'+regionName_1+'/'
    if not os.path.exists(dirName):
        os.mkdir(dirName)
    dirName_raw1 = dirName
    regionNameColor_s = pa.setSourceRegion(regionNameColor_all[kk][0],regionNameColor_all[kk][1])
    centroidList = pa.getArborCentroid(neuronList=neuronList_all[kk],regionName=regionNameColor_t[0],ipsi=True)
    neuronList = pa.nList_
    somaP = np.asarray(pa.somaP_)
    centroid = np.asarray(pa.centroid)
    somaP[somaP[:,2]<5700,2] = 11400 - somaP[somaP[:,2]<5700,2]
    centroid[centroid[:,2]<5700,2] = 11400 - centroid[centroid[:,2]<5700,2]
    
    # # In[3-2] show soma
    temp0 = centroid[:,0]-np.min(centroid[:,0])
    temp1 = centroid[:,1]-np.min(centroid[:,1])
    temp2 = centroid[:,2]-np.min(centroid[:,2])
    colorSet = np.asarray([temp0/np.max(temp0),temp1/np.max(temp1),temp2/np.max(temp2)]).T
    colorSet[:,1][colorSet[:,0]<0.8] = colorSet[:,1][colorSet[:,0]<0.8]*2
    colorSet[:,1][colorSet[:,1]>0.8] = 0.8
    
    # # In[3-2-1]
    # pngName = regionNameColor_s[0]+'_right_soma_colorCodedByRT_{:0>3d}cells'.format(colorSet.shape[0])
    # neuronvis = nv.neuronVis((800,600))
    # neuronvis.addRegion(regionNameColor_s[0]+'p',[(0.5,0.5,0.5)])
    # neuronvis.addRegion(regionNameColor_s[0],[(0.5,0.5,0.5)])
    # ii = 0
    # for neuron in tqdm(neuronList[:]):
    #     neuronvis.addNeuronByID(neuron['sampleid'], neuron['name'],somaColor=colorSet[ii],axonColor=colorSet[ii],
    #                             somaHide=False,mirrorToRight=True,axonHide=True,dendriteHide=True)
    #     ii += 1
    # neuronvis.render.setBackgroundColor([1,1,1])        
    # neuronvis.clear(root=True,neurons=False,regions=False)
    # neuronvis.render.setClip(enable=True,clipplane=[0,0,1,-5700.0])
    # re.save3View(dirName,pngName,15000,neuronvis)
    # # neuronvis.render.run()
    # # neuronvis.render.savepng(dirName+pngName+'_manual.png')
    # neuronvis.render.closeWindow()
    
    # # # In[3-3] show axon in RT
    # pngName = regionNameColor_s[0]+'_right_colorCodedByRT_{:0>3d}cells'.format(colorSet.shape[0])
    # re.setRegion(regionName=regionName_1,regionColor=[0.8,0.8,0.8])
    # re.getRegionMask()
    # ii = 0
    # for neuron in tqdm(neuronList[:]):
    #     # pngName = neuronList_ID[ii]
    #     tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    #     edges = re.tree2edges(tree,side='right',mirrorSomaTo='right')
    #     if edges:   
    #         re.buildTree(edges,somaHide=True)
    #         if ii == 0:
    #             neuronvis = re.renderTree(lineWidth=2,color=colorSet[ii],somaColor=[1,1,1],
    #                                    backgroundColor=[1,1,1],clearRoot=True,axis_=False,neuronvis=[])
    #         else:
    #             neuronvis = re.renderTree(lineWidth=1,color=colorSet[ii],somaColor=[1,1,1],
    #                                    backgroundColor=[1,1,1],clearRoot=True,axis_=False,neuronvis=neuronvis)
    #         # re.render3D()
    #         # re.save3View(dirName, pngName)
    #         # neuronvis.render.closeWindow()
    #     ii += 1
    # neuronvis.render.setClip(enable=True,clipplane=[0,0,1,-5700.0])
    # re.save3View(dirName,pngName)
    # # re.render3D()
    # # neuronvis.render.savepng(dirName+pngName+'_manual.png')
    # neuronvis.render.closeWindow()
    
    # # In[3-4] PCA
    # compS = 1 # PC1
    # compC = 1 # PC1
    for compS in [1,2]:
        for compC in [1,2]:
            model_=PCA(n_components=2)
            somaP_1 = model_.fit_transform(somaP)
            centroid_1 = model_.fit_transform(centroid)
            
            fig = plt.figure()
            ax = fig.add_subplot(1, 1, 1)  
            ax.set_xlabel("PC{} of soma position".format(compS))
            ax.set_ylabel("PC{} of axon centroid".format(compC))
            for ii in range(somaP_1.shape[0]):
                ax.scatter(somaP_1[ii][compS-1],centroid_1[ii][compC-1],c=colorSet[ii])
            r_value, p_value = pearsonr(somaP_1[:,compS-1].reshape(somaP_1.shape[0]), centroid_1[:,compC-1].reshape(centroid_1.shape[0]))
            ax.set_title(('r = {:.2f}, p = {:.4f}').format(r_value, p_value))
            fig.savefig((dirName+'somaP_C{}_vs_centroid_C{}_{:d}neuronds.pdf').format(compS,compC,len(somaP)),format='pdf')
    
    # # In[3-4-1] PCA regi in VP/PO/VAL/PF  LD/LP/LGd/LGv  MG/SGN/PIL/PoT
    for regi in ['VP','PO','VAL','LP','LD','LGd','MG','SGN','PIL'][3*kk:3*kk+3]:
        dirName = copy.deepcopy(dirName_raw1)
        dirName = dirName+regi+'/'
        if not os.path.exists(dirName):
            os.mkdir(dirName)
            
        pa.getArborCentroid(neuronList=neuronList,regionName=regi,ipsi=True)
        neuronList1 = pa.nList_
        centroid1 = np.asarray(pa.centroid)
        centroid1[centroid1[:,2]<5700,2] = 11400 - centroid1[centroid1[:,2]<5700,2]
        colorSet1 = [];     centroid2 = [];     somaP2 = []
        ii = 0
        for n in neuronList:
            if n in neuronList1:
                colorSet1.append(colorSet[ii])
                centroid2.append(centroid[ii])
                somaP2.append(somaP[ii])
            ii += 1
                
        for compS in [1,2]:
            for compC in [1,2]:
                model_=PCA(n_components=2)
                somaP_1 = model_.fit_transform(centroid1)
                centroid_1 = model_.fit_transform(centroid2)
                
                fig = plt.figure()
                ax = fig.add_subplot(1, 1, 1)  
                ax.set_xlabel("PC{} of axon centroids in {}".format(compS,regi))
                ax.set_ylabel("PC{} of axon centroids in RT".format(compC))
                for ii in range(somaP_1.shape[0]):
                    ax.scatter(somaP_1[ii][compS-1],centroid_1[ii][compC-1],c=colorSet1[ii])
                r_value, p_value = pearsonr(somaP_1[:,compS-1].reshape(somaP_1.shape[0]), centroid_1[:,compC-1].reshape(centroid_1.shape[0]))
                ax.set_title(('r = {:.2f}, p = {:.4f}').format(r_value, p_value))
                fig.savefig((dirName+'{}_centroid_C{}_vs_RT_centroid_C{}_{:d}neuronds.pdf').format(regi,compS,compC,len(neuronList1)),format='pdf')
        
        for compS in [1,2]:
            for compC in [1,2]:
                model_=PCA(n_components=2)
                somaP_1 = model_.fit_transform(somaP2)
                centroid_1 = model_.fit_transform(centroid1)
                
                fig = plt.figure()
                ax = fig.add_subplot(1, 1, 1)  
                ax.set_xlabel("PC{} of soma positions in {}".format(compS,regionNameColor_all[kk][0]))
                ax.set_ylabel("PC{} of axon centroids in {}".format(compC,regi))
                for ii in range(somaP_1.shape[0]):
                    ax.scatter(somaP_1[ii][compS-1],centroid_1[ii][compC-1],c=colorSet1[ii])
                r_value, p_value = pearsonr(somaP_1[:,compS-1].reshape(somaP_1.shape[0]), centroid_1[:,compC-1].reshape(centroid_1.shape[0]))
                ax.set_title(('r = {:.2f}, p = {:.4f}').format(r_value, p_value))
                fig.savefig((dirName+'{}_somaPosition_C{}_vs_{}_centroid_C{}_{:d}neuronds.pdf').format(regionNameColor_all[kk][0],compS,regi,compC,len(neuronList1)),format='pdf')

# In[3-5] topology (regionName_1) VP/PO/VAL/PF vs RT  LD/LP/LGv/LGd  LAT/PIL/PoT/MG
for regionName_1 in ['LGv','LGd']:
    dirName = copy.deepcopy(dirName_raw1)
    dirName = dirName+regionName_1+'/'
    if not os.path.exists(dirName):
        os.mkdir(dirName)
        
    regionNameColor_t1 = pa.setTargetRegion(regionName_1,color = [(1, 1, 0)])
    neuronList1 = pa.getNeuronList(neuronList=neuronList,checkSwc=False,side='onlyipsi',thresholdNum=thresholdNum_TH,prop_=prop_)
    colorSet1 = [];     centroid1 = []
    ii = 0
    for n in neuronList:
        if n in neuronList1:
            colorSet1.append(colorSet[ii])
            centroid1.append(centroid[ii])
        ii += 1
    
    # # In[5-1] show axon in regionName_1
    re.setRegion(regionName=regionName_1,regionColor=[0.8,0.8,0.8])
    pngName = re.regionName+'_right_colorCodedByRT_{:0>3d}cells'.format(colorSet.shape[0])
    re.getRegionMask()
    ii = 0
    for neuron in tqdm(neuronList1[:]):
        # pngName = neuronList_ID[ii]
        tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
        edges = re.tree2edges(tree,side='right',mirrorSomaTo='right')
        if edges:   
            re.buildTree(edges,somaHide=True)
            if ii == 0:
                neuronvis = re.renderTree(lineWidth=2,color=colorSet1[ii],somaColor=[1,1,1],
                                       backgroundColor=[1,1,1],clearRoot=True,axis_=False,neuronvis=[])
            else:
                neuronvis = re.renderTree(lineWidth=1,color=colorSet1[ii],somaColor=[1,1,1],
                                       backgroundColor=[1,1,1],clearRoot=True,axis_=False,neuronvis=neuronvis)
            # re.render3D()
            # re.save3View(dirName, pngName)
            # neuronvis.render.closeWindow()
        ii += 1
    neuronvis.render.setClip(enable=True,clipplane=[0,0,1,-5700.0])
    re.save3View(dirName,pngName)
    # re.render3D()
    # neuronvis.render.savepng(dirName+pngName+'_manual.png')
    neuronvis.render.closeWindow()






















