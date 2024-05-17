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
import IONData
iondata = IONData.IONData()
import RenderEdges
re = RenderEdges.RenderEdges()
from tqdm import tqdm
from sklearn.decomposition import PCA
import nrrd
import BrainRegion as BR 
br = BR.BrainRegion()
br.praseJson()
import cv2
import pickle


layer = [120, 400, 570, 850, 1200] # in micron, SS results employing ../neuronVis/LayerThickness.py
layerName = ['L1','L2/3','L4','L5','L6']

# In[0-0]
pa = copy.deepcopy(pa_0)
# regionNameColor = ['SS',[0,0,1]]
regionNameColor_s = pa.setSourceRegion('ACA',color = [(1, 0, 1)])
regionNameColor_t = pa.setTargetRegion('ORB',color = [(0, 1, 0)])
thresholdNum = 0
prop_ = 'terminal'

# AP2x[-1000*float(p['B'])+5472], DV2y[1000*float(p['D'])], ML2z[float(p['L'])*1000+5700]
B1 = 1.6; B2 = 0 # in mm, from bregma
x1 = (-1000*float(B1)+5472) # in um
x2 = (-1000*float(B2)+5472)
lim = [[x1,0,0],[x2,8000,11400]] # [[0,0,0],[13200,8000,11400]]
# In[0]
side = 'onlyip'
neuronList = pa.getNeuronList(checkSwc=False,side=side,thresholdNum=thresholdNum,prop_=prop_,somaLim=lim)

# In[0-1]
# dirName = '../resource/SS_2_VIS/'
dirName0 = '../resource/'+regionNameColor_s[0]+'_2_'+regionNameColor_t[0]+'_20240516/'
if not os.path.exists(dirName0):
    os.mkdir(dirName0)
dirName = dirName0+side+'_{:}/'.format(len(neuronList))
if not os.path.exists(dirName):
    os.mkdir(dirName)
with open((dirName+'neuronList.pkl'), 'wb') as result_file:
    pickle.dump(neuronList, result_file) 
# In[1] somaP, endP
somaP,_ = pa.getSomaPosition()
endP = pa.getEndPosition()
xyzSoma = []
for p in somaP:
    xyzSoma.append(list(np.asarray(p.xyz)/10))
xyzEnd = []
for points in endP:
    for p in points:
        xyzEnd.append(list(np.asarray(p.xyz)/10))
# In[2]
nrrdContext = nrrd.read('../resource/average_template_10_8bit.nrrd')
average_template = nrrdContext[0]

# In[3] load mask of brain region 
xyz = xyzSoma
regionNameColor = regionNameColor_s
xyz1 = xyzEnd
regionNameColor1 = regionNameColor_t
regi = regionNameColor[0]
br1= br.getRegion(regi)
br1.annotation()
regiMask = br1.readdata.astype(np.uint8) # left mask only
print('Region(left) mask of:',regi)
regi = regionNameColor1[0]
br1= br.getRegion(regi)
br1.annotation()
regiMask1 = br1.readdata.astype(np.uint8) # left mask only
print('Region(left) mask of:',regi)
APList = np.asarray(range(-74,44,2))/10 # in mm

# In[4] find edge of brain region 
for AP in APList:
    # y = int(1000*float(1.2)/10)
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
    
    regiMask_ = regiMask1[x,:,:]
    regiMask_[regiMask_>0] = 255
    kernel = np.ones((2,2),np.uint8)
    regiMask_ = cv2.morphologyEx(regiMask_,cv2.MORPH_CLOSE,kernel)
    regiEdge_ = cv2.Canny(regiMask_,0,255)
    cv2.imshow('raw', regiMask_)
    cv2.imshow('Canny', regiEdge_)
    for ii in range(regiEdge_.shape[0]):
        for jj in range(regiEdge_.shape[1]):
            if regiEdge_[ii,jj] == 255:
                edgeP.append([ii,jj])
    edgeP = np.asarray(edgeP)
    # # In[1-4] show template and edge
    if edgeP.size > 0:
        fig = plt.figure()
        ax = plt.imshow(slice_,cmap='gray',vmin=0,vmax=255,zorder=0)
        plt.scatter(edgeP[:,1],edgeP[:,0],s=0.01,c=[(1,1,1)],zorder=2)
    else:
        continue
    xyz_ = []
    for p in xyz:
        if p[0]-10 < x < p[0]+10:
            if p[2] > 570:
                p[2] = 1140 - p[2] # mirror to left
            xyz_.append(p)
    if xyz_ != []:
        plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor[1],marker=',',zorder=1)
        
    xyz_ = []
    for p in xyz1:
        if p[0]-10 < x < p[0]+10:
            p[2] = 1140 - p[2] # mirror to left
            xyz_.append(p)
    if xyz_ != []:
        plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor1[1],marker=',',zorder=1)
    plt.box(on=False)
    plt.xticks(ticks=[])
    plt.yticks(ticks=[])
    plt.title('Bregma {:.2f} mm'.format(AP),fontsize=20)
    fig.savefig(dirName+'slice_AP_{:.2f}_mm.pdf'.format(AP))
    fig.savefig(dirName+'slice_AP_{:.2f}_mm.png'.format(AP))

# In[5]
neuronvis = nv.neuronVis((800,600),renderModel=0)
neuronvis.addRegion(regionNameColor_s[0],[0,0,0])
neuronvis.addRegion(regionNameColor_t[0],[0,0,0])
neuronvis.render.setBackgroundColor([1,1,1])
ii = 0
for neuron in neuronList:
    pngName ='{:0>3d}'.format(ii)+'_'+neuron['sampleid']+'_'+neuron['name']
    neuronvis.addNeuronByID( neuron['sampleid'],neuron['name'],color=[0.7,0,0],somaColor=[0.3,0.7,0.7],mirrorToRight=True,dendriteHide=True )
    neuronvis.render.setLineWidth(2)
    # re.render3D(neuronvis=neuronvis)
    re.save3View(dirName, pngName=pngName,dist=20000,neuronvis=neuronvis)
    neuronvis.clear(root=False,regions=False,neurons=True)
    ii += 1
neuronvis.render.closeWindow()


