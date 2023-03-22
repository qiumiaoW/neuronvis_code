# -*- coding: utf-8 -*-
"""
Created on Thu Sep 22 10:24:03 2022

@author: pc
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
import BrainRegion as BR 
import IONData
from tqdm import tqdm
import Visual as nv
import GeometryAdapter
import ProjectionAna as PA
import seaborn as sns
from scipy.cluster import hierarchy
from matplotlib.patches import Patch
import json
import SwcLoader
import RenderEdges
import NeuronProcess 
import nrrd
from skimage import measure,io
import trimesh
import pickle
import cv2


re = RenderEdges.RenderEdges()
iondata = IONData.IONData()
br = BR.BrainRegion()
br.praseJson()
pa_0 = PA.ProjectionAna()
# AP2x[-1000*float(p['B'])+5472], DV2y[1000*float(p['D'])], ML2z[float(p['L'])*1000+5700]

# In[0] load neuron list and cluster ID
# f = "../spinal_fig/cluster_eachNeuron.csv"
# neuronList_ID = list(pd.read_csv(f)['ID'])
# cluster_ID = list(pd.read_csv(f)['cluster_id'])
dirName = '../resource/spinalcord2TH_example/'
if not os.path.exists(dirName):
    os.mkdir(dirName) 
    
f = "../spinal_fig/cluster_eachNeuron.pckl"
with open(f,'rb') as nf:
    df = pickle.load(nf)
neuronList_ID = df['ID']
cluster_ID = df['cluster_id']
    
neuronList = []
# popID = []
ii = 0
for n in neuronList_ID:
    neuronid = {}
    neuronid['sampleid'] = n[:6]
    neuronid['name'] = n[6:]
    # if '210728' in neuronid['sampleid']:
    #     popID.append(ii)
    #     ii += 1
    #     continue
    neuronList.append(neuronid)
    ii += 1    
# neuronList_ID = [i for num,i in enumerate(neuronList_ID) if num not in popID] 
s4 = list(cluster_ID=='contr_4')
neuronList_s4 = [neuronList[j] for j in [i for i, val in enumerate(s4) if val]]
s5 = list(cluster_ID=='contr_5')
neuronList_s5 = [neuronList[j] for j in [i for i, val in enumerate(s5) if val]]
s6 = list(cluster_ID=='contr_6')
neuronList_s6 = [neuronList[j] for j in [i for i, val in enumerate(s6) if val]]

# In[1-1] load template
nrrdContext = nrrd.read('../resource/average_template_10_8bit.nrrd')
average_template = nrrdContext[0]

# In[1-2] load mask of brain region 
regi = 'TH'
br1= br.getRegion(regi)
br1.annotation()
regiMask = br1.readdata.astype(np.uint8) # left mask only
print('Region(left) mask of:',regi)
regiMask = regiMask

# In[1-2] fand edge of brain region 
y = int(1000*float(4)/10) # 4 for TH, 5 for VM, 3.9 for PO, 4.7 for VPL
slice_ = average_template[:,y,:]
# regiMask_ = regiMask[:,y,:]
regiMask_ = regiMask.sum(1).astype(np.uint8)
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
# In[1-3] show template and edge
fig = plt.figure()
ax = plt.imshow(slice_,cmap='gray',vmin=0,vmax=255,zorder=0)
plt.scatter(edgeP[:,1],edgeP[:,0],s=0.01,c=[(1,1,1)],zorder=2)
# In[2-1] load neuron
regiSet = [{'name':'TH','color':[0,0,0]},{'name':'PIL','color':[0.5,0,1]},
                {'name':'MGm','color':[1,0,0.5]},{'name':'Eth','color':[1,1,0]},
                {'name':'PoT','color':[0,1,1]},{'name':'VPM','color':[1,0,1]},{'name':'VM','color':[0,0,1]},
                {'name':'PO','color':[1,0,0]},{'name':'VPL','color':[0,1,0]}]
for regi in tqdm(regiSet):
    re.setRegion(regionName=regi['name'])
    re.getRegionMask()
    for neuron in tqdm(neuronList_s6[:]):
    # for neuron in [{'sampleid':'211466','name':'026.swc'}]: # s4
    # for neuron in [{'sampleid':'210729','name':'030.swc'}]: # s5
    # for neuron in [{'sampleid':'210729','name':'048.swc'}]: # s6
        tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
        edges = re.tree2edges(tree,side='bilateral')
        if edges:
            for edge in edges:
                points = []
                for p in edge.data:
                    points.append(p.xyz)
                pArr = np.array(points)
                plt.plot(pArr[:,2]/10,pArr[:,0]/10,linewidth=0.2,c=regi['color'],zorder=1)
plt.tick_params(left = False, right = False , labelleft = False ,
                labelbottom = False, bottom = False)

# In[2-2] save figure
# plt.savefig(dirName+'s4_211466026.pdf',format='pdf')
# plt.savefig(dirName+'s5_210729030.pdf',format='pdf')
plt.savefig(dirName+'s6_210729048.pdf',format='pdf')







