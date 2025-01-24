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
flatenPara = Flatmap.createSurfaceGraph()
import cv2
from skimage import draw, io, filters
import KDEFlatmap as KF
from scipy.stats import zscore
import NeuronProcess
from scipy.stats import mannwhitneyu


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

layer = [120, 400, 570, 850, 1200] # in micron, SS results employing ../neuronVis/LayerThickness.py
layerName = ['L1','L2/3','L4','L5','L6']

regionColor_all_vs = [ [[0.8,0.3,0],[1,0.7,0.2]],[[0.0,0.6,0.0],[0.4,1,0.4]],[[0,0.3,0.8],[0.2,0.7,1]] ]
regionNameColor_all = [ ['SS',[1,0.5,0]],['VIS',[0.2,0.8,0.2]],['AUD',[0,0.5,1]] ]
cmap = ['darkorange','limegreen','dodgerblue']
regionName = 'SS_VIS_AUD'
thresholdNum = 5
prop_ = 'terminal'
pa = copy.deepcopy(pa_0)
# In[0] Load brain region mask and isocortex boundary
dirName = '../resource/2024_Ana_1/'+regionNameColor[0]+'_construction_20240617/'
if not os.path.exists(dirName):
    os.mkdir(dirName)

# In[1] Get superficial part from the surface
_,boundaryPath=iondata.getFileFromServer('isocortex_boundary_10.nrrd')
boundary,_ = nrrd.read(boundaryPath,index_order='F')

# In[1-1] 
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

# In[2] Kmeans cluster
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

# In[2-1] creat the clustered mask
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

# In[2-2] save the clustered mask
nrrd.write((dirName+regionNameColor[0]+'_{:0>3d}pieces.nrrd').format(pieceNum),maskCluster_)

# In[2-3] show cluster
kf = KF.KDEFlatmap()
mask_PTLp = kf.getMask(label=kf.PTLp_label)
# mask_PTLp_ = cv2.resize(mask_PTLp,[75,75])
# In[2-3-1]
with open((dirName+'color_cluster.pkl'), 'rb') as f:
     [colormap,clusterLabel_,clusterLabel] = pickle.load(f)
# colormap = [[1, 0, 0], [0, 1, 0], [0, 0, 1],[1, 1, 0], [0, 1, 1], [1, 0, 1],
#             [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5],[0.5, 0.5, 0], [0, 0.5, 0.5], [0.5, 0, 0.5]]
fig = plt.figure()
# ax = fig.add_subplot(111, projection = '3d')
ii = 0
jj = 0
# random.shuffle(colormap)
# random.shuffle(clusterLabel_)
flattened_position_all = []
with open((dirName+'flattened_position_all.pkl'), 'rb') as f:
    flattened_position_all = pickle.load(f)
for c in tqdm(clusterLabel_):
    cluster_ = up[clusterLabel==c] # for pieces
    # flattened_position = []
    # for p in tqdm(cluster_):
    #     flattened_position.append(Flatmap.map2Flatmap(flatenPara,np.array(p)*2,findNearest=True))
    flattened_position = flattened_position_all[jj]
    # cluster_ = np.asarray(points_)[clusterLabel==c] # for blocks
    # pieceMask = np.zeros(maskUp20.shape).astype(np.uint8)
    # pieceMask[cluster_] = 1
    # verts, faces, _, _ = measure.marching_cubes(pieceMask, 0,method='lorensen')
    # mlab.triangular_mesh([vert[0] for vert in verts],
    #                         [vert[1] for vert in verts],
    #                         [vert[2] for vert in verts],
    #                         faces,color = (1,0,0))
    # ax.scatter(cluster_[:,0],cluster_[:,1],cluster_[:,2],',',s=2,c=colormap[ii])
    p_ = np.array(flattened_position)
    plt.scatter(p_[:,0],p_[:,1],s=12,c=colormap[ii])
    flattened_position_all.append(flattened_position)
    if ii >= 11:
        ii = 0
    else:
        ii += 1
    jj += 1
plt.axis('off')

tmp = np.zeros((1500,1500,4))
for ii in range(3):
    tmp[...,ii] = 1-mask_PTLp
tmp[...,3][mask_PTLp==0] = 1
plt.imshow(tmp,cmap='gray',zorder=1)

plt.ylim([800,980])
plt.xlim([650,900])
plt.gca().invert_yaxis()
# ax.view_init(elev=-120, azim=0)
fig.savefig((dirName+regionNameColor[0]+'_{:0>3d}pieces.pdf').format(pieceNum),format='pdf')
fig.savefig((dirName+regionNameColor[0]+'_{:0>3d}pieces.png').format(pieceNum))
# with open((dirName+'color_cluster.pkl'), 'wb') as f:
#     pickle.dump([colormap,clusterLabel_,clusterLabel], f)
# fig.savefig((dirName+regionNameColor[0]+'_{:0>3d}blocks.pdf').format(pieceNum),format='pdf')
# fig.savefig((dirName+regionNameColor[0]+'_{:0>3d}blocks.png').format(pieceNum))
# with open((dirName+'flattened_position_all.pkl'), 'wb') as f:
#     pickle.dump(flattened_position_all, f)

# In[3] multi sources projections to PTLp
# pa_0 = PA.ProjectionAna()
regionNameColor_t = pa_0.setTargetRegion('PTLp',color=[0, 0, 1])
pa0 = copy.deepcopy(pa_0)
pa1 = copy.deepcopy(pa_0)
pa2 = copy.deepcopy(pa_0)
regionNameColor_s0 = pa0.setSourceRegion('SS',color=[1.0,0.5,1.0])
regionNameColor_s1 = pa1.setSourceRegion('VIS',color=[0.5,1.0,0.5])
regionNameColor_s2 = pa2.setSourceRegion('AUD',color=[0.5,0.5,1.0])
prop_ = prop_
threshold_ = thresholdNum
side_ = 'ipsi'
brMicron = 20
ipsi = True
thresholdLen = 0

# In[3_1]
neuronList0 = pa0.getNeuronList(checkSwc=False,side=side_,thresholdNum=threshold_,prop_=prop_)
neuronList1 = pa1.getNeuronList(checkSwc=False,side=side_,thresholdNum=threshold_,prop_=prop_)
neuronList2 = pa2.getNeuronList(checkSwc=False,side=side_,thresholdNum=threshold_,prop_=prop_)

# In[3-2]
# dirName = '../resource/multiProjection2PTLp_20240320/'
# if not os.path.exists(dirName):
#     os.mkdir(dirName)
with open((dirName+'neuronList0_1_2.json'), 'w') as f:
    json.dump([neuronList0,neuronList1,neuronList2], f)
# with open((dirName+'neuronList0_1_2.json'), 'r') as f:
#     [neuronList0,neuronList1,neuronList2] = json.load(f)

# In[4] show soma position
pa0.getSomaPosition()
somaP0 = pa0.somaPosition
pa1.getSomaPosition()
somaP1 = pa1.somaPosition
pa2.getSomaPosition()
somaP2 = pa2.somaPosition

# In[4-1]
xyz0 = []
for p in somaP0:
    xyz0.append(p.xyz)
xyz1 = []
for p in somaP1:
    xyz1.append(p.xyz)
xyz2 = []
for p in somaP2:
    xyz2.append(p.xyz)

with open((dirName+'somaXYZ0_1_2.pkl'), 'wb') as f:
    pickle.dump([xyz0,xyz1,xyz2], f)
# with open((dirName+'somaXYZ0_1_2.pkl'), 'rb') as f:
#     xyz0,xyz1,xyz2 = pickle.load(f)
# In[4-2]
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

# In[4-3]
flatmapedge=cv2.imread('../resource/flatmapedge2.png',1) # 20 um
for p in flattened_position0:
    cv2.circle(flatmapedge, (int(p[0]), int(p[1])),5,np.array(regionNameColor_all[0][1])*255,-1)
for p in flattened_position1:
    cv2.circle(flatmapedge, (int(p[0]), int(p[1])),5,np.array(regionNameColor_all[1][1])*255,-1)
for p in flattened_position2:
    cv2.circle(flatmapedge, (int(p[0]), int(p[1])),5,np.array(regionNameColor_all[2][1])*255,-1)
fig1 = plt.figure()
plt.imshow(flatmapedge)
plt.box(on=False)
plt.xticks(ticks=[])
plt.yticks(ticks=[])
plt.savefig( (dirName+'soma_flatmap.pdf'),format='pdf' )

# In[4-4] ked flamap
kf = KF.KDEFlatmap()
mask_SS = kf.getMask(label=kf.SS_label)
mask_VIS = kf.getMask(label=kf.VIS_label)
mask_AUD = kf.getMask(label=kf.AUD_label)
mask_all = [mask_SS,mask_VIS,mask_AUD]

flattened_position = [flattened_position0,flattened_position1,flattened_position2]

flattened_position_total = []
name = []
for ii in range(3)[0:3]:
    with open(dirName+'flattened_somaP_{}.pkl'.format(regionNameColor_all[ii][0]), 'rb') as f:
        flattened_position_total_,_ = pickle.load(f)
    with open(dirName+'flattened_somaP_{}.pkl'.format(regionNameColor_all[ii][0]), 'wb') as f:
        pickle.dump([flattened_position_total_,flattened_position[ii]],f)
    flattened_position_total.append(flattened_position_total_)
    name.append(regionNameColor_all[ii][0])
    
kf.kde_flatmap(flattened_position,flattened_position_total,mask_all,name,dirName,cmap=cmap,r_=10,kdeThresh=0.001)

# In[5] terminal distribution
endP0 = pa0.getEndPosition()
endP1 = pa1.getEndPosition()
endP2 = pa2.getEndPosition()

# In[5-1]
xyz0 = []
for points in endP0:
    xyz0_ = []
    for p in points:
        if p.z > 5700: # right
            p.xyz[2] = 11400 - p.xyz[2] # mirror to left
            xyz0_.append(p.xyz) # ipsi
    xyz0.append(xyz0_)
xyz1 = []
for points in endP1:
    xyz1_ = []
    for p in points:
        if p.z > 5700: # right
            p.xyz[2] = 11400 - p.xyz[2] # mirror to left
            xyz1_.append(p.xyz) # ipsi
    xyz1.append(xyz1_)
xyz2 = []
for points in endP2:
    xyz2_ = []
    for p in points:
        if p.z > 5700: # right
            p.xyz[2] = 11400 - p.xyz[2] # mirror to left
            xyz2_.append(p.xyz) # ipsi
    xyz2.append(xyz2_)

with open((dirName+'endXYZ0_1_2.pkl'), 'wb') as f:
    pickle.dump([xyz0,xyz1,xyz2], f)
    
# In[5-2]
with open((dirName+'endXYZ0_1_2.pkl'), 'rb') as f:
    xyz0,xyz1,xyz2 = pickle.load(f)
maskCluster_ = nrrd.read('../resource/2024_Ana_1/PTLp_construction_20240617/PTLp_020pieces.nrrd')[0]

maskCluster__ = copy.deepcopy(maskCluster_.astype(int))
for ii in tqdm( range(1,maskCluster_.shape[0]-1) ):
    for jj in range(1,maskCluster_.shape[1]-1):
        for kk in range(1,maskCluster_.shape[2]-1):
            arr = maskCluster_[ii-1:ii+2,jj-1:jj+2,kk-1:kk+2]
            if maskCluster_[ii,jj,kk] == 0 and arr.sum() != 0:
                maskCluster__[ii,jj,kk] = arr.max()

maskBr20 = maskBr[0::2,0::2,0::2]
maskCluster__ = maskCluster__ * maskBr20

# nrrd.write((dirName+regionNameColor[0]+'_{:0>3d}pieces_maskCluster__.nrrd').format(pieceNum),maskCluster__)

# mask_all = np.zeros(maskCluster.shape).astype(np.uint8)
# for c in tqdm(range(pieceNum)):
#     mask_ = np.zeros(maskCluster.shape).astype(np.uint8)
#     mask_[maskCluster_==c+1] = 1
#     mask__ = scipy.ndimage.binary_fill_holes(mask_)
#     mask__ = mask__.astype('uint8')
#     mask__[mask__ == 1] = c+1
#     mask_all += mask__

# In[5-3]
df_1_ = pd.DataFrame()
df_1_all = []
for xyz__ in [xyz0,xyz1,xyz2]:
    arr = np.zeros( (pieceNum+1,len(xyz__)) )
    df_1 = pd.DataFrame(arr)
    ii = 0
    for xyz_ in xyz__:
        for xyz in xyz_:
            x=int(xyz[0]/brMicron)
            y=int(xyz[1]/brMicron)
            z=int(xyz[2]/brMicron)
            c = maskCluster__[x,y,z] - 1
            if c >= 0:
                df_1.iloc[c,ii] += 1
            else:
                df_1.iloc[-1,ii] += 1
        ii += 1
    df_1_all.append(df_1)
    df_1 = df_1.mean(axis=1)
    df_1_ = pd.concat([df_1_,df_1],axis=1)

name = []
for ii in range(3)[0:3]:
    name.append(regionNameColor_all[ii][0])
df_1_.columns = name
dfT = df_1_.drop(pieceNum)

# In[6] cluster
dirName1 = dirName + 'moduleAna/'
if not os.path.exists(dirName1):
    os.mkdir(dirName1)
    
# In[6-1]
cutTree = 3 # 11 for VIS
dfT = zscore(dfT)
Z = hierarchy.linkage(dfT,  method='ward',
                      metric='euclidean', optimal_ordering=False)
fig = plt.figure(figsize=(3.5, 1.5), dpi=300)
ax = fig.add_subplot(1, 1, 1) 
ax.set_ylabel("Distance") 
# color_list = ['r','g','b','c','m','y','chocolate','gold','lawngreen','dodgerblue','blueviolet','hotpink','gray']
color_list = ['darkmagenta','darkgreen','darkcyan','darkred','olive','darkblue','deeppink']
hierarchy.set_link_color_palette(color_list)
dn = hierarchy.dendrogram(Z, labels=['']*(Z.shape[0]+1),color_threshold=cutTree,
                          above_threshold_color='k')
# fig.savefig((dirName1+regionNameColor[0]+'_dendrogram.pdf'),format='pdf')

# In[6-2]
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

cmap= sns.light_palette([0,0,1],reverse=True,n_colors=15)
# cmap2=sns.dark_palette('white',reverse=False,n_colors=25)
# cmap3=sns.dark_palette('white',reverse=True,n_colors=25)
cmap4=sns.light_palette([1,0,0],reverse=False,n_colors=25)
# cmap.extend(cmap2)
# cmap.extend(cmap3)
cmap.extend(cmap4)

lut2 = dict(zip(sorted(cluster_.unique()),color_list))
c_cluster = cluster_.map(lut2)
g = sns.clustermap(dfT.T, fmt="d", metric='euclidean', method='ward', cmap=cmap,
                   xticklabels=False, yticklabels=True, row_cluster=False, vmin=-1.5,vmax=2.5,
                   col_colors=c_cluster)

species = pd.Series(data = c_cluster)
lut = dict(sorted(zip(pd.Series(cluster_).unique(), species.unique())))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Module',
            bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
fig = g.fig
# fig.savefig(dirName1+regionNameColor[0]+'_clusterHeatmap_clusterLegend.pdf',format='pdf')

# with open(dirName+'cluster_.pkl', 'wb') as f:
#     pickle.dump(cluster_, f)

# In[7] Quantification of terminal density of each neuron in each module 
df__ = pd.DataFrame(cluster_)
cluster_set = sorted( np.unique(cluster_) )
arr = np.zeros( (len(cluster_set),len(df_1_all)) )
df_1_mean = pd.DataFrame(arr)
df_1_sem = copy.deepcopy(df_1_mean)
df_1_module_all = pd.DataFrame()
cellNum_all = []
for ii in range(3)[0:3]:
    df_1 = df_1_all[ii]
    df_1 = df_1.drop(pieceNum)
    cellNum = df_1.shape[1]
    cellNum_all.append(cellNum)
    arr = np.zeros( (len(cluster_set),cellNum) )
    df_1_module = pd.DataFrame(arr)
    for c in cluster_set:
        pixelNum = 0
        for c_ in list(df__[cluster_ == c].index):
            pixelNum += np.sum( (maskCluster__ == c_+1)*1 )
        df_1_module.iloc[c-1,:] = pd.DataFrame( df_1[cluster_ == c].sum(axis=0) ).T
        df_ = pd.DataFrame( df_1[cluster_ == c].sum(axis=0) ).T
        df_ = df_/pixelNum * (10**9/brMicron**3) # /mm^3
        df_1_mean.iloc[c-1,ii] = df_.mean(axis=1)
        df_1_sem.iloc[c-1,ii] = df_.sem(axis=1) # std/math.sqrt(cellNum)
    df_1_module_all = pd.concat([df_1_module_all,df_1_module],axis=1)
df_1_mean.columns = name

# In[7-1] 
SS_mean = df_1_mean.iloc[:,0]
VIS_mean = df_1_mean.iloc[:,1]
AUD_mean = df_1_mean.iloc[:,2]
SS_sem = df_1_sem.iloc[:,0]
VIS_sem = df_1_sem.iloc[:,1]
AUD_sem = df_1_sem.iloc[:,2]

figsize = (2, 2)
fig1 = plt.figure(figsize=figsize)
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.3
ytick=np.asarray(range(len(cluster_set)))
ax1.barh(y=ytick,width=np.asanyarray(SS_mean),height=bar_width,label=regionNameColor_all[0][0],color=regionNameColor_all[0][1])
ax1.barh(y=ytick+bar_width,width=np.asanyarray(VIS_mean),height=bar_width,label=regionNameColor_all[1][0],color=regionNameColor_all[1][1])
ax1.barh(y=ytick+2*bar_width,width=np.asanyarray(AUD_mean),height=bar_width,label=regionNameColor_all[2][0],color=regionNameColor_all[2][1])
ax1.invert_yaxis()
plt.yticks(ticks=ytick+bar_width,labels=['Module '+str(cluster_set[ii]) for ii in range(len(cluster_set))])
# plt.xlabel('Mean axon length ($\mu$m)')
plt.xlabel('Mean density of terminals (/mm$^3$)')
plt.legend()

plt.errorbar(y=ytick,x=np.asanyarray(SS_mean),xerr=np.asanyarray(SS_sem),
             fmt='+',ms=0,ecolor=regionNameColor_all[0][1],color=regionNameColor_all[0][1],elinewidth=1,capsize=2,capthick=1)
plt.errorbar(y=ytick+bar_width,x=np.asanyarray(VIS_mean),xerr=np.asanyarray(VIS_sem),
             fmt='+',ms=0,ecolor=regionNameColor_all[1][1],color=regionNameColor_all[1][1],elinewidth=1,capsize=2,capthick=1)
plt.errorbar(y=ytick+2*bar_width,x=np.asanyarray(AUD_mean),xerr=np.asanyarray(AUD_sem),
             fmt='+',ms=0,ecolor=regionNameColor_all[2][1],color=regionNameColor_all[2][1],elinewidth=1,capsize=2,capthick=1)

plt.savefig(dirName1+'barGraph_terminal_density_in_each_module.pdf',format='pdf')

# In[7-2] 1 way ANOVA
p_anova = [];       p_AUD_SS = [];      p_AUD_VIS = [];     p_SS_VIS = []
for mod in cluster_set[:]:
    data0_mod = pd.DataFrame(df_1_module_all.iloc[mod-1])
    data0_mod.columns = ['Num']
    data0_mod['Region'] = [regionNameColor_all[0][0]]*cellNum_all[0]+\
        [regionNameColor_all[1][0]]*cellNum_all[1]+[regionNameColor_all[2][0]]*cellNum_all[2]
    model = ols('Num~C(Region)',data=data0_mod).fit()
    anova_results = sm.stats.anova_lm(model,typ=2)
    # print(anova_results)
    mc = multicomp.MultiComparison(data0_mod['Num'],data0_mod['Region'])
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
res = res.set_index(pd.Index(cluster_set))

res.to_csv(dirName1+'barGraph_terminal_density_in_each_module_pValue.csv',sep=',',index=True,header=True)

# In[8] creat modules
# with open(dirName+'cluster_.pkl', 'rb') as f:
#     cluster_ = pickle.load(f)
# module_ = []
# for mod in clusterTag:
#     module = []
#     for ii in cluster_.index:
#         if mod == cluster_[ii]:
#             module.append(ii)
#     module_.append(module)

df_1 = df_1_all[0]
df_1 = df_1.drop(pieceNum)
for mod in sorted(cluster_.unique())[:]:
    module_mask = np.zeros(maskCluster__.shape).astype(np.uint8)
    for c_ in list(df__[cluster_ == mod].index):
        module_mask[maskCluster__ == c_+1] = 1
                
    # # In[3-1] save nrrd and obj
    moduleName = 'module_{}'.format(mod)
    nrrd.write((dirName1+regionNameColor[0]+'_{}.nrrd').format(moduleName),module_mask)
    # module_mask = nrrd.read(dirName1+'PTLp_module_0.nrrd')[0] # 20 um
    
    # module_mask = module_mask.repeat(2, axis = 0).repeat(2, axis = 1).repeat(2, axis = 2) # 10 um
    verts,faces,_,_ = measure.marching_cubes(module_mask,0,method='lorensen',spacing=(10,10,10))
    mesh = trimesh.Trimesh(vertices=verts*2,faces=faces) # *2: up sample
    mesh.export((dirName1+regionNameColor[0]+'_{}.obj').format(moduleName)) # 10 um
    
    # # In[3-2] show obj in neuronvis
    neuronvis = nv.neuronVis((1200,900))
    # neuronvis.addRegion('VISa1',[0,0,0])
    # neuronvis.addRegion('VISa2/3',[0,0,0])
    # neuronvis.addRegion('VISa5',[0,0,0])
    neuronvis.addRegion('VISa',[0,0,0])
    neuronvis.addRegion('VISrl',[0,0,0])
    neuronvis.addRegion(regionFileName=(dirName1+'PTLp_{}.obj').format(moduleName),color=matplotlib.colors.to_rgb(color_list[mod]))
    neuronvis.render.setBackgroundColor([1,1,1])        
    neuronvis.clear(root=True,neurons=False,regions=False)
    neuronvis.render.setClip(enable=True,clipplane=[0,0,-1,5700.0])
    re.save3View(dirName1, moduleName,dist=15000,neuronvis=neuronvis)
    neuronvis.render.run()
    neuronvis.render.savepng(dirName1+'manual_'+moduleName+'.png')
    neuronvis.render.closeWindow()
    
# In[8-1] show obj in neuronvis
neuronvis = nv.neuronVis((1200,900),renderModel=0)
# neuronvis.addRegion('VISa1',[0,0,0])
neuronvis.addRegion('VISa2/3',[0,0,0])
neuronvis.addRegion('VISa5',[0,0,0])
neuronvis.addRegion('VISa',[0,0,0])
neuronvis.addRegion('VISrl',[0,0,0])
for mod in sorted(cluster_.unique()):
    moduleName = 'module_{}'.format(mod)
    neuronvis.addRegion(regionFileName=(dirName1+'PTLp_{}.obj').format(moduleName),color=colormap[mod])
neuronvis.render.setBackgroundColor([1,1,1])        
neuronvis.clear(root=True,neurons=False,regions=False)
neuronvis.render.setClip(enable=True,clipplane=[0,0,-1,5700.0])
re.save3View(dirName1,'PTLp_module_all',dist=15000,neuronvis=neuronvis)
neuronvis.render.run()
neuronvis.render.savepng(dirName1+'manual_PTLp_module_all.png')
neuronvis.render.closeWindow()

# In[9] example neurons
dirName_ = dirName+'example/'
if not os.path.exists(dirName_):
    os.mkdir(dirName_)
# # regionNameColor_t = pa_0.setTargetRegion('VISa2/3',color=[0, 0, 1])
# regionNameColor_t = pa_0.setTargetRegion('PTLp',color=[0, 0, 1])
# pa0 = copy.deepcopy(pa_0)
# pa1 = copy.deepcopy(pa_0)
# pa2 = copy.deepcopy(pa_0)
# regionNameColor_s0 = pa0.setSourceRegion('SS',color=[0.7, 0, 0.7])
# regionNameColor_s1 = pa1.setSourceRegion('VIS',color=[0, 0.7, 0])
# regionNameColor_s2 = pa2.setSourceRegion('AUD',color=[0, 0, 0.7])
# prop_ = 'project'
# threshold_ = 5000
# side_ = 'ipsi'
# brMicron = 20
# ipsi = True
# thresholdLen = 0
# # In[4_1]
# neuronList0 = pa0.getNeuronList(checkSwc=False,side=side_,thresholdNum=threshold_,prop_=prop_)
# neuronList1 = pa1.getNeuronList(checkSwc=False,side=side_,thresholdNum=threshold_,prop_=prop_)
# neuronList2 = pa2.getNeuronList(checkSwc=False,side=side_,thresholdNum=threshold_,prop_=prop_)

# In[9_1] show obj in neuronvis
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
neuronvis.addRegion('VISa2/3',[0,0,0])
neuronvis.addRegion('VISa5',[0,0,0])
# neuronvis.addRegion('SS',[0,0,0])
# neuronvis.addRegion('VIS',[0,0,0])
# neuronvis.addRegion('AUD',[0,0,0])
# neuronvis.addRegion(regionFileName=(dirName+'PTLp_{}.obj').format(moduleName),color=colormap[mod])
neuronvis.addRegion(re.regionName,color=re.regionColor)
neuronvis.render.setBackgroundColor([1,1,1])
ii = 1
# neuron0 = neuronList0[ii]
neuron0 = {}
neuron0['sampleid'] = '221072'
neuron0['name'] = '272.swc'
print(neuron0)
tree = iondata.getNeuronTreeByID(neuron0['sampleid'], neuron0['name'])
edges = re.tree2edges(tree,side='bilateral',mirrorSomaTo='left')
if edges:   
    re.buildTree(edges,somaHide=True)
    neuronvis = re.renderTree(lineWidth=2,color=regionNameColor_all[0][1],somaColor=[1,1,1],
                               backgroundColor=[1,1,1],clearRoot=True,clearRegion=False,neuronvis=neuronvis,clip=[0,0,-1,5700.0])
# neuronvis.addNeuronByID(neuron0['sampleid'], neuron0['name'],color=[1, 0.8, 1],mirrorToRight=True,dendriteHide=True)
ii = 31
# neuron1 = neuronList1[ii]
neuron1 = {}
neuron1['sampleid'] = '221057'
neuron1['name'] = '084.swc'
print(neuron1)
tree = iondata.getNeuronTreeByID(neuron1['sampleid'], neuron1['name'])
edges = re.tree2edges(tree,side='bilateral',mirrorSomaTo='left')
if edges:   
    re.buildTree(edges,somaHide=True)
    neuronvis = re.renderTree(lineWidth=2,color=regionNameColor_all[1][1],somaColor=[1,1,1],
                                backgroundColor=[1,1,1],clearRoot=True,clearRegion=False,neuronvis=neuronvis,clip=[0,0,-1,5700.0])
# neuronvis.addNeuronByID(neuron1['sampleid'], neuron1['name'],color=[0.8,1,0.8],mirrorToRight=True,dendriteHide=True)
ii = 17
# neuron2 = neuronList2[ii]
neuron2 = {}
neuron2['sampleid'] = '221479'
neuron2['name'] = '180.swc'
print(neuron2)
tree = iondata.getNeuronTreeByID(neuron2['sampleid'], neuron2['name'])
edges = re.tree2edges(tree,side='bilateral',mirrorSomaTo='left')
if edges:   
    re.buildTree(edges,somaHide=True)
    neuronvis = re.renderTree(lineWidth=2,color=regionNameColor_all[2][1],somaColor=[1,1,1],
                                backgroundColor=[1,1,1],clearRoot=True,clearRegion=False,neuronvis=neuronvis,clip=[0,0,-1,5700.0])
# neuronvis.addNeuronByID(neuron2['sampleid'], neuron2['name'],color=[0.8,0.8,1],mirrorToRight=True,dendriteHide=True)
# neuronvis.render.setLineWidth(1)
# pngName = neuron0['sampleid']+neuron0['name'][:-4]+'_'+neuron1['sampleid']+neuron1['name'][:-4]+'_'+neuron2['sampleid']+neuron2['name'][:-4]
pngName = moduleName+'_'+neuron0['sampleid']+neuron0['name'][:-4]+'_'+neuron1['sampleid']+neuron1['name'][:-4]+'_'+neuron2['sampleid']+neuron2['name'][:-4]
re.save3View(dirName_,pngName,dist=10000,neuronvis=neuronvis)
neuronvis.render.run()
neuronvis.render.savepng(dirName_+'manual_'+pngName+'_1.png')
neuronvis.render.closeWindow()

# In[10] layer analysis
df__ = pd.DataFrame(cluster_)
depth = []
for mod in sorted(cluster_.unique())[:]:
    temp = []
    for xyz__ in [xyz0,xyz1,xyz2]:
        temp.append([])
    depth.append(temp)
    
for mod in tqdm( sorted(cluster_.unique())[:] ):
    ii = 0
    for xyz__ in [xyz0,xyz1,xyz2]:
        
        for xyz_ in xyz__:
            for xyz in xyz_:
                x=int(xyz[0]/brMicron)
                y=int(xyz[1]/brMicron)
                z=int(xyz[2]/brMicron)
                c = maskCluster__[x,y,z] - 1
                if c >= 0:
                    for c_ in list(df__[cluster_ == mod].index):
                        if c == c_:
                            d_ = pa.p2d([xyz])
                            if d_ != 0:
                                depth[mod-1][ii].extend(d_)
        ii += 1

with open(dirName1+'end_depth_module.pkl', 'wb') as f:
    pickle.dump(depth, f)
    
# In[10-1] ked plot
for mod in sorted(cluster_.unique())[:]:
    fig = plt.figure(figsize=(1, 3))
    ax1 = fig.add_subplot(1, 1, 1)  
    ii = 0
    for d_ in depth[mod-1]:
        data = pd.DataFrame(d_, columns=['Depth'])
        data1 = data[(data.T != 0).any()]
        ax1 = sns.kdeplot( data=data1,y='Depth',shade=None,color=regionNameColor_all[ii][1]
                          ,label=regionNameColor_all[ii][0] )
        ii += 1
    ax1.set_ylabel("Depth ($\mu$m)")  
    ax1.set_ylim([0,1250])
    ax1.invert_yaxis()    
    ax1.set_xlim([-0.001,0.006])
    ax1.set_title('Module {}'.format(mod))
    ax1.legend()
    fig.savefig(dirName1+'kdeplot_terminal_module_{}.pdf'.format(mod),format='pdf')

# In[11] overlap
dirName2 = dirName1 + 'overlapAna/'
if not os.path.exists(dirName2):
    os.mkdir(dirName2)
    
# In[11_1]
overlap_ = []
density_all = []
for mod in tqdm( sorted(cluster_.unique())[:] ):
    density_ = []
    for xyz__ in [xyz0,xyz1,xyz2]:
        mod_xyz = []
        for xyz_ in xyz__:
            for xyz in xyz_:
                x=int(xyz[0]/brMicron)
                y=int(xyz[1]/brMicron)
                z=int(xyz[2]/brMicron)
                c = maskCluster__[x,y,z] - 1
                if c >= 0:
                    for c_ in list(df__[cluster_ == mod].index):
                        if c == c_:
                            mod_xyz.append(xyz)
        density_.append( NeuronProcess.densityEstimation3D(np.array(mod_xyz),offset=[5000,-1000,1500],step=75,size=(60,60,60)) )
        
    density_all.append(density_)
    overlap_.append( NeuronProcess.getOverlap3(density_[0],density_[1],density_[2]) )

with open(dirName2+'overlap_.pkl', 'wb') as f:
    pickle.dump((overlap_,density_all), f)

# # In[11_2]
# f_ = []
# f_.append('../resource/2024_Ana_1/RSP_construction_20240906/endXYZ0_1_2.pkl')
# f_.append('../resource/2024_Ana_1/TEa_construction_20240816/endXYZ0_1_2.pkl')

# overlap_c = []
# # density_all = []
# for f in f_:
#     with open(f, 'rb') as f:
#         xyz0,xyz1,xyz2 = pickle.load(f)
#     density_ = []
#     for xyz__ in [xyz0,xyz1,xyz2]:
#         mod_xyz = []
#         for xyz_ in xyz__:
#             for xyz in xyz_:
#                 mod_xyz.append(xyz)
#         density_.append( NeuronProcess.densityEstimation3D(np.array(mod_xyz),offset=[5000,-1000,1500],step=75,size=(60,60,60)) )
        
#     # density_all.append(density_)
#     overlap_c.append( NeuronProcess.getOverlap3(density_[0],density_[1],density_[2]) )

# In[11_3] RSP as contral
with open('../resource/2024_Ana_1/PTLp_construction_20240617/moduleAna/overlapAna/overlap_.pkl', 'rb') as f:
    overlap_0,_ = pickle.load(f)
with open('../resource/2024_Ana_1/RSP_construction_20250122/moduleAna/overlapAna/overlap_.pkl', 'rb') as f:
    overlap_1,_ = pickle.load(f)

df = pd.DataFrame([overlap_0,overlap_1]).T
df.columns = ['PTLp','RSP']

fig = plt.figure(figsize=(1.5,1.5))
ax = fig.add_subplot(1, 1, 1)
sns.boxplot(data=df*100, palette=None)
sns.stripplot(data=df*100, color='red', alpha=0.5,size=3)
plt.ylabel('Percentage of overlap (%)')
plt.yticks([0,20,40,60])
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

stat, p = mannwhitneyu(overlap_0, overlap_1, alternative='two-sided')
plt.text(0.5, 2, f'Mann-Whitney U test\nU={stat}, p={p:.3f}', ha='center', va='center', fontsize=12, color='red')

fig.savefig(dirName2+'boxplot_overlap_PTLp_vs_RSP.pdf',format='pdf')