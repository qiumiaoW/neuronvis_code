# -*- coding: utf-8 -*-
"""
Created on Mon Apr 17 10:28:39 2023

@author: Xie
"""
import sys,os,inspect,copy
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
import json
from tqdm import tqdm
import IONData
import BrainRegion as BR 
import nrrd
from skimage import measure
from mayavi import mlab
from sklearn.cluster import KMeans
import random
import ProjectionAna as PA
pa_0 = PA.ProjectionAna()
from tqdm import tqdm
import pickle
import RenderEdges
re = RenderEdges.RenderEdges()
import time
from scipy.cluster import hierarchy
import seaborn as sns
from matplotlib.patches import Patch
import trimesh
import Visual as nv
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats import multicomp
import math
import Flatmap
import cv2


pa = copy.deepcopy(pa_0)
pieceNum = 20
regionNameColor = ['PTLp', [1.0,0.5,0.5]]
br = BR.BrainRegion()
br.praseJson()
br1= br.getRegion(regionNameColor[0])
br1.annotation()
maskBr = br1.readdata.astype(np.uint8) # only left brain region
iondata = IONData.IONData()
def distance_(p1,p2):
    return ((p1.x-p2.x)**2+(p1.y-p2.y)**2+(p1.z-p2.z)**2)**0.5

# In[0] Load brain region mask and isocortex boundary
dirName = '../resource/'+regionNameColor[0]+'_construction_20230417/'
if not os.path.exists(dirName):
    os.mkdir(dirName)

_,boundaryPath=iondata.getFileFromServer('isocortex_boundary_10.nrrd')
boundary,_ = nrrd.read(boundaryPath,index_order='F')

# In[1] Get superficial part from the surface
# maskUp = maskBr + boundary[:,:,0:570].astype(np.uint8)
# maskUp[np.where(maskUp==1)] = 0
# maskUp[np.where(maskUp==2)] = 1
# maskUp[np.where(maskUp>1)] = 0
# maskUp20 = maskUp[0::2,0::2,0::2]
# x,y,z = np.where(maskUp20==1)
# # x,y,z = np.where(maskUp==1)
# A =  np.hstack((x.reshape(-1,1),y.reshape(-1,1),z.reshape(-1,1)))

# vertsUp, facesUp, _, _ = measure.marching_cubes(maskUp20,0,method='lorensen')
# mlab.triangular_mesh([vert[0] for vert in vertsUp],
#                         [vert[1] for vert in vertsUp],
#                         [vert[2] for vert in vertsUp],
#                         facesUp,color = (1,0,0))

pa = copy.deepcopy(pa_0)
maskBr20 = maskBr[0::2,0::2,0::2]
xBr,yBr,zBr = np.where(maskBr20==1)
# points_ = []
# for ii in tqdm(range(len(xBr))):
#     points_.append([xBr[ii],yBr[ii],zBr[ii]])
# pa.p2d(points_,micron=20)

# with open((dirName+'pointOut20.json'), 'w') as f:
#     json.dump(pa.pointOut20, f)
with open((dirName+'pointOut20.json'), 'r') as f:
    pointOut20 = json.load(f)

# In[3] Kmeans cluster
# up = np.asarray(pointOut20).astype(np.uint8)
up = []
points_ = []
points_rm = []
ii = 0
for p in tqdm(pointOut20):
    if np.asarray(p).sum() != 0:
        p =[int(p[0]),int(p[1]),int(p[2])]
        up.append(p)
        points_.append([xBr[ii],yBr[ii],zBr[ii]])
    else:
        points_rm.append([xBr[ii],yBr[ii],zBr[ii]])
    ii += 1

# pa.p2d(points_rm,micron=20)

up = np.asarray(up)
kmeans = KMeans(n_clusters=pieceNum).fit(up)
clusterLabel = kmeans.labels_
clusterLabel_ = sorted(set(clusterLabel))

# In[3-1] creat the clustered mask
maskCluster = np.zeros(maskBr20.shape).astype(np.uint8)
for c in clusterLabel_:
    cluster_ = up[clusterLabel==c]
    maskCluster[cluster_[:,0],cluster_[:,1],cluster_[:,2]] = c+1
maskCluster = maskCluster.astype(np.uint8)

maskCluster_ = np.zeros(maskBr20.shape).astype(np.uint8)
ii = 0
for p in tqdm(points_):
    maskCluster_[p[0],p[1],p[2]] = maskCluster[up[ii,0],up[ii,1],up[ii,2]]
    ii += 1

# for p in tqdm(points_rm):
#     maskCluster_[p[0],p[1],p[2]] = 50
# In[3-2] save the clustered mask
maskCluster = maskCluster.astype(np.uint8)
nrrd.write((dirName+regionNameColor[0]+'_{:0>3d}pieces.nrrd').format(pieceNum),maskCluster_)

# In[4] show cluster
with open((dirName+'color_cluster.pkl'), 'rb') as f:
     [colormap,clusterLabel_,clusterLabel] = pickle.load(f)
# colormap = [[1, 0, 0], [0, 1, 0], [0, 0, 1],[1, 1, 0], [0, 1, 1], [1, 0, 1],
#             [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5],[0.5, 0.5, 0], [0, 0.5, 0.5], [0.5, 0, 0.5]]
fig = plt.figure()
ax = fig.add_subplot(111, projection = '3d')
ii = 0
# random.shuffle(colormap)
# random.shuffle(clusterLabel_)
for c in clusterLabel_:
    # cluster_ = up[clusterLabel==c] # for pieces
    cluster_ = np.asarray(points_)[clusterLabel==c] # for blocks
    # pieceMask = np.zeros(maskUp20.shape).astype(np.uint8)
    # pieceMask[cluster_] = 1
    # verts, faces, _, _ = measure.marching_cubes(pieceMask, 0,method='lorensen')
    # mlab.triangular_mesh([vert[0] for vert in verts],
    #                         [vert[1] for vert in verts],
    #                         [vert[2] for vert in verts],
    #                         faces,color = (1,0,0))
    ax.scatter(cluster_[:,0],cluster_[:,1],cluster_[:,2],',',s=2,c=colormap[ii])
    if ii >= 11:
        ii = 0
    else:
        ii += 1
ax.axis('off')
# fig.savefig((dirName+regionNameColor[0]+'_{:0>3d}pieces.pdf').format(pieceNum),format='pdf')
# fig.savefig((dirName+regionNameColor[0]+'_{:0>3d}pieces.png').format(pieceNum))
# with open((dirName+'color_cluster.pkl'), 'wb') as f:
#     pickle.dump([colormap,clusterLabel_,clusterLabel], f)
# fig.savefig((dirName+regionNameColor[0]+'_{:0>3d}blocks.pdf').format(pieceNum),format='pdf')
# fig.savefig((dirName+regionNameColor[0]+'_{:0>3d}blocks.png').format(pieceNum))

# In[0] multi sources projections to PTLp
# pa_0 = PA.ProjectionAna()
regionNameColor_t = pa_0.setTargetRegion('PTLp',color=[0, 0, 1])
pa0 = copy.deepcopy(pa_0)
pa1 = copy.deepcopy(pa_0)
pa2 = copy.deepcopy(pa_0)
regionNameColor_s0 = pa0.setSourceRegion('SS',color=[1.0,0.5,1.0])
regionNameColor_s1 = pa1.setSourceRegion('VIS',color=[0.5,1.0,0.5])
regionNameColor_s2 = pa2.setSourceRegion('AUD',color=[0.5,0.5,1.0])
prop_ = 'project'
threshold_ = 0
side_ = 'ipsi'
brMicron = 20
ipsi = True
thresholdLen = 0
# In[0_1]
neuronList0 = pa0.getNeuronList(checkSwc=False,side=side_,thresholdNum=threshold_,prop_=prop_)
neuronList1 = pa1.getNeuronList(checkSwc=False,side=side_,thresholdNum=threshold_,prop_=prop_)
neuronList2 = pa2.getNeuronList(checkSwc=False,side=side_,thresholdNum=threshold_,prop_=prop_)
# In[0-2]
dirName = '../resource/multiProjection2PTLp_20240320/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
# with open((dirName+'neuronList0_1_2.json'), 'w') as f:
#     json.dump([neuronList0,neuronList1,neuronList2], f)
with open((dirName+'neuronList0_1_2.json'), 'r') as f:
    [neuronList0,neuronList1,neuronList2] = json.load(f)

# In[5]
pa0.getSomaPosition()
somaP0 = pa0.somaPosition
pa1.getSomaPosition()
somaP1 = pa1.somaPosition
pa2.getSomaPosition()
somaP2 = pa2.somaPosition
# In[5-1]
xyz0 = []
for p in somaP0:
    xyz0.append(p.xyz)
xyz1 = []
for p in somaP1:
    xyz1.append(p.xyz)
xyz2 = []
for p in somaP2:
    xyz2.append(p.xyz)

# with open((dirName+'somaXYZ0_1_2.pkl'), 'wb') as f:
#     pickle.dump([xyz0,xyz1,xyz2], f)
with open((dirName+'somaXYZ0_1_2.pkl'), 'rb') as f:
    xyz0,xyz1,xyz2 = pickle.load(f)
# In[5-2]
flatenPara = Flatmap.createSurfaceGraph()

pa0.p2d(xyz0)
position = pa0.pointOut20
flattened_position0=[]
for p in position:
    flattened_position0.append(Flatmap.map2Flatmap(flatenPara,np.array(p)*2,findNearest=True))

pa1.p2d(xyz1)
position = pa1.pointOut20
flattened_position1=[]
for p in position:
    flattened_position1.append(Flatmap.map2Flatmap(flatenPara,np.array(p)*2,findNearest=True))

pa2.p2d(xyz2)
position = pa2.pointOut20
flattened_position2=[]
for p in position:
    flattened_position2.append(Flatmap.map2Flatmap(flatenPara,np.array(p)*2,findNearest=True))

# In[5-3]
flatmapedge=cv2.imread('../resource/flatmapedge2.png',1) # 20 um
for p in flattened_position0:
    cv2.circle(flatmapedge, (int(p[0]), int(p[1])),3,[255,127,255],-1)
for p in flattened_position1:
    cv2.circle(flatmapedge, (int(p[0]), int(p[1])),3,[127,255,127],-1)
for p in flattened_position2:
    cv2.circle(flatmapedge, (int(p[0]), int(p[1])),3,[127,127,255],-1)
fig1 = plt.figure()
plt.imshow(flatmapedge)
plt.box(on=False)
plt.xticks(ticks=[])
plt.yticks(ticks=[])
plt.savefig( (dirName+'soma_flatmap.pdf'),format='pdf' )


# In[1] axon length
maskCluster = nrrd.read('../resource/PTLp_construction_20230417/PTLp_020pieces.nrrd')[0]

pa.getSubRegionId(regionNameColor_t[0])
regionList = []
for id in pa.subRegionID:
    res = br.getRegion(id=id)
    if regionNameColor_t[0] in res.name:
        continue
    regionList.append(res.name)
# layerList = ['1','2/3','4','5','6a','6b']
layerList = ['1','2/3','4','5','6']

# In[1-1]
neuronList = neuronList0
region = 'SS'

with open('../resource/multiProjection2PTLp_20230601/allBr_all.pkl', 'rb') as f:
    allBr_all = pickle.load(f)
startT = time.time()
axonLength_all = []
axonLength_all_norm = []
# allBr_all = []
for c in tqdm(range(pieceNum)):
    # allBr_ = np.zeros(maskCluster.shape).astype(np.uint8)
    # allBr_[maskCluster==c+1] = c+1
    axonLength_layer = []    
    axonLength_layer_norm = []
    jj = 0
    for layer in tqdm(layerList):
        # maskBr_ = np.zeros(maskBr.shape).astype(np.uint8)
        # for regi in regionList:
        #     if layer in regi:
        #         pa.getSubRegionId(regi)
        #         br1= br.getRegion(regi)
        #         br1.annotation()
        #         maskBr_ += br1.readdata.astype(np.uint8) # only left brain region
        # allBr = allBr_*maskBr_[0::2,0::2,0::2]
        # allBr_all.append(allBr)
        allBr = allBr_all[c*len(layerList)+jj]
        allBr[allBr>0] = 1
        jj += 1
        axonLength = []
        for neuron in neuronList[:]:
            if allBr.max():
                neuronT = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
                axonInLen_ = 0
                rootz = int(neuronT.root.z/brMicron)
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
                            z=int(point.z/brMicron) if allBr.shape[2]>rootz else allBr.shape[2]*2-int(point.z/brMicron) # ipsi
                        else:
                            z=int(point.z/brMicron) if allBr.shape[2]<rootz else allBr.shape[2]*2-int(point.z/brMicron) # contra
                        if int(point.x/brMicron) >= allBr.shape[0] or int(point.y/brMicron) >= allBr.shape[1] or z >= allBr.shape[2] or point.type == 3:
                            continue 
                        if allBr[int(point.x/brMicron),int(point.y/brMicron),z]:
                            if pointsin != []:
                                axonInLen += distance_(pointsin[-1],point)
                            pointsin.append(point)
                    axonInLen_ += axonInLen
            else:
                axonInLen_ = 0
                print('c =',c,'  layer =',layer)
            if axonInLen_ > thresholdLen*1000:
                axonLength.append(axonInLen_)
            else:
                axonLength.append(0)
        axonLength_layer.append(axonLength)
        axonLength_layer_norm.append(axonLength/allBr.sum()) # normalized by block volume
    axonLength_all.append(axonLength_layer)
    axonLength_all_norm.append(axonLength_layer_norm)
endT = time.time()
print('\nNeuron Num.:',len(neuronList),'='*5,'Time:',endT - startT)

fn = (dirName+'axonLength_all_{}_{:0>3d}_neurons.pkl').format(region,len(neuronList))
with open(fn, 'wb') as f:
    pickle.dump([axonLength_all, axonLength_all_norm], f)

# with open(dirName+'allBr_all.pkl', 'wb') as f:
#     pickle.dump(allBr_all, f)

# In[2] cluster
with open(('../resource/multiProjection2PTLp_20230601/axonLength_all_SS_715_neurons.pkl'), 'rb') as f:
     axonLength_all, axonLength_all_norm = pickle.load(f)
mat = np.asarray(axonLength_all)
mat_ = mat.reshape(mat.shape[0]*mat.shape[1],mat.shape[2])
mat_ = mat.sum(1) # column, combine layers
mat__ = np.mean(mat_,axis=1)
mat_all = copy.deepcopy(mat__)
with open(('../resource/multiProjection2PTLp_20230601/axonLength_all_VIS_379_neurons.pkl'), 'rb') as f:
     axonLength_all, axonLength_all_norm = pickle.load(f)
mat = np.asarray(axonLength_all)
mat_ = mat.reshape(mat.shape[0]*mat.shape[1],mat.shape[2])
mat_ = mat.sum(1)
mat__ = np.mean(mat_,axis=1)
mat_all = np.vstack((mat_all,mat__))
with open(('../resource/multiProjection2PTLp_20230601/axonLength_all_AUD_198_neurons.pkl'), 'rb') as f:
     axonLength_all, axonLength_all_norm = pickle.load(f)
mat = np.asarray(axonLength_all)
mat_ = mat.reshape(mat.shape[0]*mat.shape[1],mat.shape[2])
mat_ = mat.sum(1)
mat__ = np.mean(mat_,axis=1)
mat_all = np.vstack((mat_all,mat__))
df = pd.DataFrame(mat_all)
# layerList_ = ['Layer 1','Layer 2/3','Layer 4','Layer 5','Layer 6a','Layer 6b']
# df.columns = layerList_
# df.index = range(pieceNum)
df.index = ['SS', 'VIS', 'AUD']
# ndf=(np.log2(df/1000+1))
ndf = copy.deepcopy(df)

# In[2-0]
dirName = '../resource/multiProjection2PTLp_rawAxonLength_20230708_1125_column/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
# In[2-1]
cutTree = 500 # 11 for VIS
dfT = ndf.T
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
fig.savefig((dirName+regionNameColor[0]+'_dendrogram.pdf'),format='pdf')

# In[2-2]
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
        cluster.append(color_list_dic.get(i)) 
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

lut2 = dict(zip(sorted(cluster_.unique()),color_list))
c_cluster = cluster_.map(lut2)
g = sns.clustermap(dfT.T, fmt="d", metric='euclidean', method='ward', cmap='plasma',
                   xticklabels=True, yticklabels=True, row_cluster=False, 
                   col_colors=c_cluster)

species = pd.Series(data = c_cluster)
lut = dict(sorted(zip(pd.Series(cluster_).unique(), species.unique())))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Module',
            bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
fig = g.fig
fig.savefig(dirName+regionNameColor[0]+'_clusterHeatmap_clusterLegend.pdf')
# fig.savefig(dirName+regionNameColor[0]+'_clusterHeatmap_clusterLegend.png')

# with open(dirName+'cluster_.pkl', 'wb') as f:
#     pickle.dump(cluster_, f)
# In[2-3] Quantification of axon length in each module
# dfT['Module'] = cluster_n
# dfT_ = dfT.sort_values(by='Module',ascending=True,axis = 0)
# dfT__mean = pd.DataFrame()
# dfT__se = pd.DataFrame()
# for mod in sorted(cluster_.unique())[:]:
#     dfT_temp = dfT_.loc[dfT_['Module']==mod]
#     dfT__mean['Module_{}'.format(mod)] = np.mean(dfT_temp)
#     dfT__se['Module_{}'.format(mod)] = np.mean(dfT_temp)/(dfT_temp.shape[0]**0.5)
# dfT__mean = dfT__mean.drop("Module",axis=0)
# dfT__se = dfT__se.drop("Module",axis=0)
# # In[2-3-1] bar plot
# figsize = (2, 3)
# fig1 = plt.figure(figsize=figsize)
# ax1 = fig1.add_subplot(1, 1, 1)  
# bar_width = 0.3
# ytick=np.asarray(range(len(dfT__mean.columns)))
# ax1.barh(y=ytick,width=np.asanyarray(dfT__mean.T['SS']),height=bar_width,label=regionNameColor_s0[0],color=regionNameColor_s0[1])
# ax1.barh(y=ytick+bar_width,width=np.asanyarray(dfT__mean.T['VIS']),height=bar_width,label=regionNameColor_s1[0],color=regionNameColor_s1[1])
# ax1.barh(y=ytick+2*bar_width,width=np.asanyarray(dfT__mean.T['AUD']),height=bar_width,label=regionNameColor_s2[0],color=regionNameColor_s2[1])
# ax1.invert_yaxis()
# plt.yticks(ticks=ytick+bar_width,labels=dfT__mean.columns)
# plt.xlabel('Mean axon length ($\mu$m)')
# plt.legend()

# plt.errorbar(y=ytick,x=np.asanyarray(dfT__mean.T['SS']),xerr=np.asanyarray(dfT__se.T['SS']),
#              fmt='+',ms=0,ecolor=regionNameColor_s0[1],color=regionNameColor_s0[1],elinewidth=1,capsize=2,capthick=1)
# plt.errorbar(y=ytick+bar_width,x=np.asanyarray(dfT__mean.T['VIS']),xerr=np.asanyarray(dfT__se.T['VIS']),
#              fmt='+',ms=0,ecolor=regionNameColor_s1[1],color=regionNameColor_s1[1],elinewidth=1,capsize=2,capthick=1)
# plt.errorbar(y=ytick+2*bar_width,x=np.asanyarray(dfT__mean.T['AUD']),xerr=np.asanyarray(dfT__se.T['AUD']),
#              fmt='+',ms=0,ecolor=regionNameColor_s2[1],color=regionNameColor_s2[1],elinewidth=1,capsize=2,capthick=1)

# plt.savefig(dirName+'barGraph_projection_length_in_each_module.pdf',format='pdf')

# # In[3-2] 2 way ANOVA
# data0 = pd.DataFrame()
# data0['Length'] = pd.concat([dfT_['SS'],dfT_['VIS'],dfT_['AUD']],axis=0)
# data0['Region'] = ['SS']*dfT_.shape[0]+['VIS']*dfT_.shape[0]+['AUD']*dfT_.shape[0]
# data0['Module'] = pd.concat([dfT_['Module'],dfT_['Module'],dfT_['Module']],axis=0)
# model = ols('Length~Region+Module+Region:Module',data=data0).fit()
# anova_results = sm.stats.anova_lm(model)
# print(anova_results)
# mc = multicomp.MultiComparison(data0['Length'],data0['Module'])
# tukeyhsd_results = mc.tukeyhsd()
# print(tukeyhsd_results)
# mc = multicomp.MultiComparison(data0['Length'],data0['Region'])
# tukeyhsd_results = mc.tukeyhsd()
# print(tukeyhsd_results)

# In[4-1] Quantification of axon length of each neuron in each module 
neuronList = neuronList0 + neuronList1 + neuronList2
axonLength_mod = []
axonLength_mod_norm = []
for mod in tqdm(sorted(cluster_.unique())[:]):
    module_0mask = np.zeros(maskCluster.shape).astype(np.uint8)
    for c in range(pieceNum):
        module_0mask_ = np.zeros(maskCluster.shape).astype(np.uint8)
        if cluster_[c] == mod:
            module_0mask_[maskCluster==c+1] = 1
            module_0mask += module_0mask_
        # for jj in range(len(layerList)):
        #     if cluster_[c*len(layerList)+jj] == mod:
        #         module_0mask += allBr_all[c*len(layerList)+jj]    
    module_mask = np.zeros(maskCluster.shape).astype(np.uint8)
    module_mask[module_0mask!=0] = 1
    
    axonLength = []
    for neuron in tqdm(neuronList[:]):
        if module_mask.max():
            neuronT = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
            axonInLen_ = 0
            rootz = int(neuronT.root.z/brMicron)
            if module_mask.shape[2]>rootz:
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
                        z=int(point.z/brMicron) if module_mask.shape[2]>rootz else module_mask.shape[2]*2-int(point.z/brMicron) # ipsi
                    else:
                        z=int(point.z/brMicron) if module_mask.shape[2]<rootz else module_mask.shape[2]*2-int(point.z/brMicron) # contra
                    if int(point.x/brMicron) >= module_mask.shape[0] or int(point.y/brMicron) >= module_mask.shape[1] or z >= module_mask.shape[2] or point.type == 3:
                        continue 
                    if module_mask[int(point.x/brMicron),int(point.y/brMicron),z]:
                        if pointsin != []:
                            axonInLen += distance_(pointsin[-1],point)
                        pointsin.append(point)
                axonInLen_ += axonInLen
        else:
            axonInLen_ = 0
        if axonInLen_ > thresholdLen*1000:
            axonLength.append(axonInLen_)
        else:
            axonLength.append(0)
    axonLength_mod.append(axonLength)
    axonLength_mod_norm.append(axonLength/module_mask.sum()) # normalized by block volume

# In[4-2]
Length_ = [];   Region_ = [];   Module_ = []
for mod in sorted(cluster_.unique())[:]:
    # Length_.extend( axonLength_mod_norm[mod] ) 
    Length_.extend( axonLength_mod_norm[mod]*1000/8 ) # mm/mm^3
    Region_.extend( ['SS']*len(neuronList0)+['VIS']*len(neuronList1)+['AUD']*len(neuronList2) )
    Module_.extend( ['Module_{}'.format(mod)]*len(axonLength_mod[0]) )

data0 = pd.DataFrame()    
data0['Length'] = Length_
data0['Region'] = Region_
data0['Module'] = Module_

data0_SS = data0.loc[data0['Region']=='SS']
data0_VIS = data0.loc[data0['Region']=='VIS']
data0_AUD = data0.loc[data0['Region']=='AUD']
SS_mean = [];   SS_sem = []
VIS_mean = [];   VIS_sem = []
AUD_mean = [];   AUD_sem = []
for mod in sorted(cluster_.unique())[:]:
    SS_mean.append( data0_SS.loc[data0_SS['Module']=='Module_{}'.format(mod)]['Length'].mean() )
    SS_sem.append( data0_SS.loc[data0_SS['Module']=='Module_{}'.format(mod)]['Length'].std()/math.sqrt(len(neuronList0)) )
    VIS_mean.append( data0_VIS.loc[data0_VIS['Module']=='Module_{}'.format(mod)]['Length'].mean() )
    VIS_sem.append( data0_VIS.loc[data0_VIS['Module']=='Module_{}'.format(mod)]['Length'].std()/math.sqrt(len(neuronList1)) )
    AUD_mean.append( data0_AUD.loc[data0_AUD['Module']=='Module_{}'.format(mod)]['Length'].mean() )
    AUD_sem.append( data0_AUD.loc[data0_AUD['Module']=='Module_{}'.format(mod)]['Length'].std()/math.sqrt(len(neuronList2)) )

# In[4-3]
figsize = (2, 2)
fig1 = plt.figure(figsize=figsize)
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.3
ytick=np.asarray(range(len(cluster_.unique())))
ax1.barh(y=ytick,width=np.asanyarray(SS_mean),height=bar_width,label=regionNameColor_s0[0],color=regionNameColor_s0[1])
ax1.barh(y=ytick+bar_width,width=np.asanyarray(VIS_mean),height=bar_width,label=regionNameColor_s1[0],color=regionNameColor_s1[1])
ax1.barh(y=ytick+2*bar_width,width=np.asanyarray(AUD_mean),height=bar_width,label=regionNameColor_s2[0],color=regionNameColor_s2[1])
ax1.invert_yaxis()
plt.yticks(ticks=ytick+bar_width,labels=sorted(data0['Module'].unique()))
# plt.xlabel('Mean axon length ($\mu$m)')
plt.xlabel('Normalized mean axon length (mm/mm$^3$)')
plt.legend()

plt.errorbar(y=ytick,x=np.asanyarray(SS_mean),xerr=np.asanyarray(SS_sem),
             fmt='+',ms=0,ecolor=regionNameColor_s0[1],color=regionNameColor_s0[1],elinewidth=1,capsize=2,capthick=1)
plt.errorbar(y=ytick+bar_width,x=np.asanyarray(VIS_mean),xerr=np.asanyarray(VIS_sem),
             fmt='+',ms=0,ecolor=regionNameColor_s1[1],color=regionNameColor_s1[1],elinewidth=1,capsize=2,capthick=1)
plt.errorbar(y=ytick+2*bar_width,x=np.asanyarray(AUD_mean),xerr=np.asanyarray(AUD_sem),
             fmt='+',ms=0,ecolor=regionNameColor_s2[1],color=regionNameColor_s2[1],elinewidth=1,capsize=2,capthick=1)

plt.savefig(dirName+'barGraph_projection_length_in_each_module.pdf',format='pdf')

# In[4-4] 2 way ANOVA
model = ols('Length~Region+Module+Region:Module',data=data0).fit()
anova_results = sm.stats.anova_lm(model)
print(anova_results)
mc = multicomp.MultiComparison(data0['Length'],data0['Module'])
tukeyhsd_results = mc.tukeyhsd()
print(tukeyhsd_results)
mc = multicomp.MultiComparison(data0['Length'],data0['Region'])
tukeyhsd_results = mc.tukeyhsd()
print(tukeyhsd_results)

# In[4-5] 1 way ANOVA
p_anova = [];       p_AUD_SS = [];      p_AUD_VIS = [];     p_SS_VIS = []
for mod in sorted(cluster_.unique())[:]:
    data0_mod = data0.loc[data0['Module']=='Module_{}'.format(mod)]
    model = ols('Length~C(Region)',data=data0_mod).fit()
    anova_results = sm.stats.anova_lm(model,typ=2)
    # print(anova_results)
    mc = multicomp.MultiComparison(data0_mod['Length'],data0_mod['Region'])
    tukeyhsd_results = mc.tukeyhsd()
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
# res = res.set_index(pd.Index(pa.subbrUnique_))
res = res.set_index(pd.Index(sorted(cluster_.unique())))

res.to_csv(dirName+'barGraph_projection_length_in_each_module_pValue.csv',sep=',',index=True,header=True)
    
# In[3] creat modules
# with open(dirName+'cluster_.pkl', 'rb') as f:
#     cluster_ = pickle.load(f)
# module_ = []
# for mod in clusterTag:
#     module = []
#     for ii in cluster_.index:
#         if mod == cluster_[ii]:
#             module.append(ii)
#     module_.append(module)

for mod in sorted(cluster_.unique())[:]:
    module_0mask = np.zeros(maskCluster.shape).astype(np.uint8)
    for c in range(pieceNum):
        module_0mask_ = np.zeros(maskCluster.shape).astype(np.uint8)
        if cluster_[c] == mod:
            module_0mask_[maskCluster==c+1] = 1
            module_0mask += module_0mask_
        # for jj in range(len(layerList)):
        #     if cluster_[c*len(layerList)+jj] == mod:
        #         module_0mask += allBr_all[c*len(layerList)+jj]
                
    # # In[3-1] save nrrd and obj
    moduleName = 'module_{}'.format(mod)
    module_mask = np.zeros(maskCluster.shape).astype(np.uint8)
    module_mask[module_0mask!=0] = 1
    # # module_mask[module_1mask!=0] = 2
    # # module_mask[module_2mask!=0] = 3
    nrrd.write((dirName+regionNameColor[0]+'_{}.nrrd').format(moduleName),module_mask)
    # module_mask = nrrd.read(dirName+'PTLp_module_0.nrrd')[0] # 20 um
    
    # module_mask = module_mask.repeat(2, axis = 0).repeat(2, axis = 1).repeat(2, axis = 2) # 10 um
    verts,faces,_,_ = measure.marching_cubes(module_mask,0,method='lorensen',spacing=(10,10,10))
    mesh = trimesh.Trimesh(vertices=verts*2,faces=faces) # *2: up sample
    mesh.export((dirName+regionNameColor[0]+'_{}.obj').format(moduleName)) # 10 um
    
    # # In[3-2] show obj in neuronvis
    neuronvis = nv.neuronVis((1200,900))
    # neuronvis.addRegion('VISa1',[0,0,0])
    # neuronvis.addRegion('VISa2/3',[0,0,0])
    # neuronvis.addRegion('VISa5',[0,0,0])
    neuronvis.addRegion('VISa',[0,0,0])
    neuronvis.addRegion('VISrl',[0,0,0])
    neuronvis.addRegion(regionFileName=(dirName+'PTLp_{}.obj').format(moduleName),color=matplotlib.colors.to_rgb(color_list[mod]))
    neuronvis.render.setBackgroundColor([1,1,1])        
    neuronvis.clear(root=True,neurons=False,regions=False)
    neuronvis.render.setClip(enable=True,clipplane=[0,0,-1,5700.0])
    re.save3View(dirName, moduleName,dist=15000,neuronvis=neuronvis)
    neuronvis.render.run()
    neuronvis.render.savepng(dirName+moduleName+'_manual_0.png')
    neuronvis.render.closeWindow()
# In[3-3] show obj in neuronvis
neuronvis = nv.neuronVis((1200,900),renderModel=0)
# neuronvis.addRegion('VISa1',[0,0,0])
neuronvis.addRegion('VISa2/3',[0,0,0])
neuronvis.addRegion('VISa5',[0,0,0])
neuronvis.addRegion('VISa',[0,0,0])
neuronvis.addRegion('VISrl',[0,0,0])
for mod in sorted(cluster_.unique()):
    moduleName = 'module_{}'.format(mod)
    neuronvis.addRegion(regionFileName=(dirName+'PTLp_{}.obj').format(moduleName),color=colormap[mod])
neuronvis.render.setBackgroundColor([1,1,1])        
neuronvis.clear(root=True,neurons=False,regions=False)
neuronvis.render.setClip(enable=True,clipplane=[0,0,-1,5700.0])
re.save3View(dirName,'PTLp_module_all',dist=15000,neuronvis=neuronvis)
neuronvis.render.run()
neuronvis.render.savepng(dirName+'PTLp_module_all_manual_1.png')
neuronvis.render.closeWindow()

# In[4] example neurons
dirName_ = dirName+'example/'
if not os.path.exists(dirName_):
    os.mkdir(dirName_)
# regionNameColor_t = pa_0.setTargetRegion('VISa2/3',color=[0, 0, 1])
regionNameColor_t = pa_0.setTargetRegion('PTLp',color=[0, 0, 1])
pa0 = copy.deepcopy(pa_0)
pa1 = copy.deepcopy(pa_0)
pa2 = copy.deepcopy(pa_0)
regionNameColor_s0 = pa0.setSourceRegion('SS',color=[0.7, 0, 0.7])
regionNameColor_s1 = pa1.setSourceRegion('VIS',color=[0, 0.7, 0])
regionNameColor_s2 = pa2.setSourceRegion('AUD',color=[0, 0, 0.7])
prop_ = 'project'
threshold_ = 5000
side_ = 'ipsi'
brMicron = 20
ipsi = True
thresholdLen = 0
# In[4_1]
neuronList0 = pa0.getNeuronList(checkSwc=False,side=side_,thresholdNum=threshold_,prop_=prop_)
neuronList1 = pa1.getNeuronList(checkSwc=False,side=side_,thresholdNum=threshold_,prop_=prop_)
neuronList2 = pa2.getNeuronList(checkSwc=False,side=side_,thresholdNum=threshold_,prop_=prop_)

# In[4_2] show obj in neuronvis
# mod = 0
mod = 'all'
moduleName = 'module_{}'.format(mod)
# module_mask = nrrd.read(dirName+'PTLp_{}.nrrd'.format(moduleName))[0] # 20 um
# re.allBr = module_mask.repeat(2, axis = 0).repeat(2, axis = 1).repeat(2, axis = 2) # 10 um
# re.regionName = 'VISa'
# re.regionColor = [0,0,1]
re.setRegion('PTLp',[0,0,0])
re.getRegionMask()
neuronvis = nv.neuronVis((1200,900),renderModel=0)
neuronvis.addRegion('VISrl',[0,0,0])
# neuronvis.addRegion('VISa5',[0,0,0])
neuronvis.addRegion('VISa',[0,0,0])
# neuronvis.addRegion('SS',[0,0,0])
# neuronvis.addRegion('VIS',[0,0,0])
# neuronvis.addRegion('AUD',[0,0,0])
# neuronvis.addRegion(regionFileName=(dirName+'PTLp_{}.obj').format(moduleName),color=colormap[mod])
neuronvis.addRegion(re.regionName,color=re.regionColor)
neuronvis.render.setBackgroundColor([1,1,1])
ii = 1
neuron0 = neuronList0[ii]
neuron0['sampleid'] = '221072'
neuron0['name'] = '272.swc'
print(neuron0)
tree = iondata.getNeuronTreeByID(neuron0['sampleid'], neuron0['name'])
edges = re.tree2edges(tree,side='right')
if edges:   
    re.buildTree(edges,somaHide=True)
    neuronvis = re.renderTree(lineWidth=2,color=regionNameColor_s0[1],somaColor=[1,1,1],
                               backgroundColor=[1,1,1],clearRoot=True,clearRegion=False,neuronvis=neuronvis,clip=[0,0,1,-5700.0])
# neuronvis.addNeuronByID(neuron0['sampleid'], neuron0['name'],color=[1, 0.8, 1],mirrorToRight=True,dendriteHide=True)
ii = 31
neuron1 = neuronList1[ii]
neuron1['sampleid'] = '221057'
neuron1['name'] = '084.swc'
print(neuron1)
tree = iondata.getNeuronTreeByID(neuron1['sampleid'], neuron1['name'])
edges = re.tree2edges(tree,side='right')
if edges:   
    re.buildTree(edges,somaHide=True)
    neuronvis = re.renderTree(lineWidth=2,color=regionNameColor_s1[1],somaColor=[1,1,1],
                                backgroundColor=[1,1,1],clearRoot=True,clearRegion=False,neuronvis=neuronvis,clip=[0,0,1,-5700.0])
# neuronvis.addNeuronByID(neuron1['sampleid'], neuron1['name'],color=[0.8,1,0.8],mirrorToRight=True,dendriteHide=True)
ii = 17
neuron2 = neuronList2[ii]
neuron2['sampleid'] = '221479'
neuron2['name'] = '180.swc'
print(neuron2)
tree = iondata.getNeuronTreeByID(neuron2['sampleid'], neuron2['name'])
edges = re.tree2edges(tree,side='right')
if edges:   
    re.buildTree(edges,somaHide=True)
    neuronvis = re.renderTree(lineWidth=2,color=regionNameColor_s2[1],somaColor=[1,1,1],
                                backgroundColor=[1,1,1],clearRoot=True,clearRegion=False,neuronvis=neuronvis,clip=[0,0,1,-5700.0])
# neuronvis.addNeuronByID(neuron2['sampleid'], neuron2['name'],color=[0.8,0.8,1],mirrorToRight=True,dendriteHide=True)
# neuronvis.render.setLineWidth(1)
# pngName = neuron0['sampleid']+neuron0['name'][:-4]+'_'+neuron1['sampleid']+neuron1['name'][:-4]+'_'+neuron2['sampleid']+neuron2['name'][:-4]
pngName = moduleName+'_'+neuron0['sampleid']+neuron0['name'][:-4]+'_'+neuron1['sampleid']+neuron1['name'][:-4]+'_'+neuron2['sampleid']+neuron2['name'][:-4]
re.save3View(dirName_,pngName,dist=10000,neuronvis=neuronvis)
neuronvis.render.run()
neuronvis.render.savepng(dirName_+pngName+'_manual.png')
neuronvis.render.closeWindow()