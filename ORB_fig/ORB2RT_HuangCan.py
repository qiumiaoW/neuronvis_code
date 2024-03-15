# -*- coding: utf-8 -*-
"""
Created on Tue Sep  5 14:12:08 2023

@author: pc
"""
import sys,os,inspect,copy
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")
import ProjectionAna as PA
pa_0 = PA.ProjectionAna()
from tqdm import tqdm
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats import multicomp
from scipy import stats
import nrrd
import cv2
import BrainRegion as BR 
br = BR.BrainRegion()
br.praseJson()
import Flatmap
import NeuronListID as NLID
nlID = NLID.NeuronListID()
import Visual as nv
import scipy
import RenderEdges
re = RenderEdges.RenderEdges()
from sklearn.decomposition import PCA
from scipy.stats.stats import pearsonr
import IONData
iondata = IONData.IONData()
import pickle
from scipy.cluster import hierarchy
import seaborn as sns
from matplotlib.patches import Patch


# In[0-0]
# # AP2x[-1000*float(p['B'])+5472], DV2y[1000*float(p['D'])], ML2z[float(p['L'])*1000+5700]
# B1 = 1.5; B2 = 0.5 # in mm, from bregma
# x1 = (-1000*float(B1)+5472) # in um
# x2 = (-1000*float(B2)+5472)
# lim = [[x1,0,0],[x2,8000,11400]] # [[0,0,0],[13200,8000,11400]]
lim = []

pa = copy.deepcopy(pa_0)
prop_ = 'terminal'
thresholdNum = 5
thresholdNum_ = 2
regionNameColor_s = pa.setSourceRegion('PIR',color = [(1, 0.5, 1)])
nL_ = pa.getNeuronList(thresholdNum=thresholdNum,prop_=prop_,exclude='0',somaLim=lim)
# regionNameColor_t = pa.setTargetRegion('TH',color = [(0, 1, 0)])
# nL_2TH = pa.getNeuronList(thresholdNum=thresholdNum,prop_=prop_,exclude='0',somaLim=lim)
regionNameColor_t = pa.setTargetRegion('RT',color = [(0, 1, 0)])
nL_2RT = pa.getNeuronList(thresholdNum=thresholdNum,prop_=prop_,exclude='0',somaLim=lim)
# nL_not2RT = nlID.listAddInfo(nlID.ID2List( set(nlID.list2ID(nL_2TH)).difference(set(nlID.list2ID(nL_2RT))) ))
# In[0-1]
dirName = '../resource/'+regionNameColor_s[0]+'2'+regionNameColor_t[0]+'_20240314/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
    
# In[1]
endP = pa.getEndPosition(neuronList=nL_2RT)
pa.getSomaPosition()
somaP = pa.somaPosition
neuronList = pa.nList

# In[2]
nrrdContext = nrrd.read('../resource/average_template_10_8bit.nrrd')
average_template = nrrdContext[0]

# In[2-1]
regionNameColor = regionNameColor_s
APList = np.asarray(range(-50,40,2))/10 # in mm
regi = regionNameColor[0]
br1= br.getRegion(regi)
br1.annotation()
regiMask1 = br1.readdata.astype(np.uint8) # left mask only
print('Region(left) mask of:',regi)

regi = 'RT'
br2= br.getRegion(regi)
br2.annotation()
regiMask2 = br2.readdata.astype(np.uint8) # left mask only
print('Region(left) mask of:',regi)

regiMask = regiMask1
# In[2-2]
xyz = []
for points in endP:
    for p in points:
        xyz.append(list(np.asarray(p.xyz)/10))
with open(dirName+'endXYZ_'+regionNameColor_t[0]+'.pkl','wb') as f:
    pickle.dump(xyz, f)

xyz1 = []
for p in somaP:
    if p.xyz[2] > 5700:
        p.xyz[2] = 11400 - p.xyz[2]
    xyz1.append(list(np.asarray(p.xyz)/10))
with open(dirName+'somaXYZ_'+regionNameColor_t[0]+'.pkl','wb') as f:
    pickle.dump(xyz1, f)
    
# In[2-3]
# APList = [-0.34, -0.46, -0.70, -0.94, -1.22, -1.46, -1.7,-1.94,-2.18] # in mm
# fig = plt.figure(figsize=(1.5, 3), dpi=300)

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
    
    regiMask_ = regiMask2[x,:,:]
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
        plt.scatter(edgeP[:,1],edgeP[:,0],s=0.01,c=[(0,0.5,0)],zorder=3)
        
    xyz_ = []
    xyz__ = copy.deepcopy(xyz)
    for p in xyz__:
        if p[0]-10 < x < p[0]+10:
            # if p[2] < 570:
            p[2] = 1140 - p[2]
            xyz_.append(p)
           
    if xyz_ != []:
        # plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor_s[1],marker=',',zorder=1)
        plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor_s[1],marker=',',zorder=1)
    xyz_ = []
    xyz1__ = copy.deepcopy(xyz1)
    for p in xyz1__:
        if p[0]-10 < x < p[0]+10:
            # if p[2] < 570:
            # p[2] = 1140 - p[2]
            xyz_.append(p)
           
    if xyz_ != []:
        # plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor_s[1],marker=',',zorder=1)
        plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=[0.5,1,0.5],marker=',',zorder=1)
    plt.box(on=False)
    plt.xticks(ticks=[])
    plt.yticks(ticks=[])
    plt.title('Bregma {:.2f} mm'.format(AP),fontsize=20)
    
    fig.savefig(dirName+regionNameColor[0]+'_RT_slice_AP_{:.2f}_mm_2.pdf'.format(AP))
    fig.savefig(dirName+regionNameColor[0]+'_RT_slice_AP_{:.2f}_mm_2.png'.format(AP))
        
# In[5-2] show soma in SS
centroidList = pa.getArborCentroid(neuronList=nL_2RT,regionName=regionNameColor_t[0],ipsi=True)
neuronList = pa.nList_
somaP = np.asarray(pa.somaP_)
centroid = np.asarray(pa.centroid)
somaP[somaP[:,2]<5700,2] = 11400 - somaP[somaP[:,2]<5700,2]
centroid[centroid[:,2]<5700,2] = 11400 - centroid[centroid[:,2]<5700,2]
temp0 = centroid[:,0]-np.min(centroid[:,0])
temp1 = centroid[:,1]-np.min(centroid[:,1])
temp2 = centroid[:,2]-np.min(centroid[:,2])
colorSet = np.asarray([temp0/np.max(temp0),temp1/np.max(temp1),temp2/np.max(temp2)]).T

pngName = regionNameColor_s[0]+'_right_somaAxon_colorCodedByRT_{:0>3d}cells'.format(colorSet.shape[0])
neuronvis = nv.neuronVis((800,600))
# neuronvis.addRegion(regionNameColor_s[0]+'p',[(0.5,0.5,0.5)])
neuronvis.addRegion(regionNameColor_s[0],[(0.5,0.5,0.5)])
ii = 0
for neuron in tqdm(neuronList[:]):
    neuronvis.addNeuronByID(neuron['sampleid'], neuron['name'],somaColor=colorSet[ii],axonColor=colorSet[ii],
                            somaHide=False,mirrorToRight=True,axonHide=False,dendriteHide=True)
    ii += 1
neuronvis.render.setBackgroundColor([1,1,1])        
# neuronvis.clear(root=True,neurons=False,regions=False)
neuronvis.render.setClip(enable=True,clipplane=[0,0,1,-5700.0])
re.save3View(dirName,pngName,15000,neuronvis)
neuronvis.render.run()
neuronvis.render.savepng(dirName+pngName+'_manual.png')
neuronvis.render.closeWindow()

# In[5-1] show axon in RT
# pngName = regionNameColor_s[0]+'_right_colorCodedByRT_{:0>3d}cells'.format(len(neuronList))
pngName = regionNameColor_s[0]+'_right_{:0>3d}cells_1'.format(len(neuronList))
re.setRegion(regionName=regionNameColor_t[0],regionColor=[0,0,0])
re.getRegionMask()
ii = 0
for neuron in tqdm(neuronList[:]):
    # pngName = neuronList_ID[ii]
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    edges = re.tree2edges(tree,side='right',mirrorSomaTo='right')
    if edges:   
        re.buildTree(edges,somaHide=True)
        if ii == 0:
            neuronvis = re.renderTree(lineWidth=2,color=regionNameColor_s[1],somaColor=[1,1,1],
                                   backgroundColor=[1,1,1],clearRoot=False,axis_=False,neuronvis=[])
        else:
            neuronvis = re.renderTree(lineWidth=1,color=regionNameColor_s[1],somaColor=[1,1,1],
                                   backgroundColor=[1,1,1],clearRoot=False,axis_=True,neuronvis=neuronvis)
        # re.render3D()
        # re.save3View(dirName, pngName)
        # neuronvis.render.closeWindow()
    ii += 1
neuronvis.render.setClip(enable=True,clipplane=[0,0,1,-5700.0])
# re.save3View(dirName,pngName)
re.render3D()
neuronvis.render.savepng(dirName+'manual_'+pngName+'.png')
neuronvis.render.closeWindow()

# In[3]
pa.getTargetRegion(neuronList=neuronList,st_level=8,root='TH',higherLevel=True)
df__ = pa.getTargetProperty(neuronList=neuronList, prop_=prop_)

# In[3-1]
df__[df__<=thresholdNum_] = 0
df__['Parent'] = pa.parentbrIpsi + pa.parentbrContra
parent_ = df__.pop('Parent')
df = df__.loc[(df__ != 0).any(axis=1)]
parent_ = parent_.loc[df.index]
# In[5]
lut1 = dict(zip(parent_.unique(), sns.color_palette("tab20",len(parent_.unique()))*2))
c_parent = parent_.map(lut1)

cmap=sns.light_palette([0.8,0,0],reverse=False,n_colors=20)

g = sns.clustermap(df, fmt="d", metric='euclidean', method='ward', cmap=cmap,
                   xticklabels=False, yticklabels=True, row_cluster=False, 
                   row_colors=c_parent,vmax=100)

species = pd.Series(data = c_parent)
lut = dict(zip(pd.Series(parent_.unique()).unique(), species.unique()))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Parent',
           bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
fig = g.fig
# fig.savefig((dirName+'clusterHeatmap_parentLegend_{:>03d}neurons.pdf').format(len(neuronList)),format='pdf')
