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
    
f = "../spinal_fig/DORsm_DORpm_list.pickle"
with open(f,'rb') as nf:
    neuronList_ID  = pickle.load(nf)

    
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
# plt.scatter(edgeP[:,1],edgeP[:,0],s=0.01,c=[(1,1,1)],zorder=2)
plt.plot(edgeP[:,1],edgeP[:,0],'w,',markersize=0.01,zorder=2)
plt.plot([edgeP[:,1].max()-130,edgeP[:,1].max()-30],[edgeP[:,0].max(),edgeP[:,0].max()],'w-',markersize=0.01,zorder=2)

# # In[2-0] load neuron
# fig = plt.figure()
nID = range(16,17)
# for ii in tqdm(nID):
# # for neuron in [{'sampleid':'211466','name':'026.swc'}]: # 
#     neuron = neuronList[ii]
#     tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
#     edges = tree.edges
#     if edges:
#         for edge in edges:
#             points = []
#             for p in edge.data:
#                 points.append(p.xyz)
#             pArr = np.array(points)
#             plt.plot(pArr[:,2]/10,pArr[:,0]/10,linewidth=1,c='k',zorder=1)
# # In[2-1] load neuron
regiSet = [{'name':'TH','color':[0,0,0]},{'name':'DORsm','color':[0,1,0]},{'name':'DORpm','color':[1,0,0]}]
# regiSet = [{'name':'TH','color':[0,0,0]},{'name':'VM','color':[0,0,1]},{'name':'SPA','color':[0,0,1]},
#             {'name':'SPFm','color':[0,0,1]},{'name':'MGv','color':[0,0,1]},{'name':'VPL','color':[0,0,1]},
#             {'name':'VPLpc','color':[0,0,1]},{'name':'SPFp','color':[0,0,1]},{'name':'MGm','color':[0,0,1]},
#             {'name':'PoT','color':[0,0,1]},{'name':'VPMpc','color':[0,0,1]},{'name':'VAL','color':[0,0,1]},
#             {'name':'PP','color':[0,0,1]},{'name':'VPM','color':[1,0,0]},{'name':'IMD','color':[1,0,0]},
#             {'name':'Eth','color':[1,0,0]},{'name':'LH','color':[1,0,0]},{'name':'MD','color':[1,0,0]},
#             {'name':'POL','color':[1,0,0]},{'name':'LP','color':[1,0,0]},{'name':'LD','color':[1,0,0]},
#             {'name':'SMT','color':[1,0,0]},{'name':'RH','color':[1,0,0]},{'name':'PR','color':[1,0,0]},
#             {'name':'CM','color':[1,0,0]},{'name':'PVT','color':[1,0,0]},{'name':'RT','color':[1,0,0]},
#             {'name':'RE','color':[1,0,0]},{'name':'PO','color':[1,0,0]},{'name':'SGN','color':[1,0,0]},
#             {'name':'LGv','color':[1,0,0]},{'name':'PIL','color':[1,0,0]},{'name':'Xi','color':[1,0,0]},
#             {'name':'CL','color':[1,0,0]},{'name':'PCN','color':[1,0,0]},{'name':'IntG','color':[1,0,0]},
#             {'name':'PF','color':[1,0,0]}]
for regi in tqdm(regiSet):
    re.setRegion(regionName=regi['name'])
    re.getRegionMask()
    for ii in tqdm(nID): 
        # neuron = neuronList[ii]
        neuron = {'sampleid':'210731','name':'033.swc'}
        tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
        edges = re.tree2edges(tree,side='bilateral')
        if edges:
            for edge in edges:
                points = []
                for p in edge.data:
                    points.append(p.xyz)
                pArr = np.array(points)
                plt.plot(pArr[:,2]/10,pArr[:,0]/10,linewidth=0.5,c=regi['color'],zorder=1)
plt.tick_params(left = False, right = False , labelleft = False ,
                labelbottom = False, bottom = False)

# In[2-2] save figure
plt.savefig(dirName+'core_210731033.pdf',format='pdf')
# plt.savefig(dirName+'matrix_210729030.pdf',format='pdf')
# plt.savefig(dirName+'core_matrix_202568005.pdf',format='pdf')
# plt.savefig(dirName+'core_matrix_202568006.pdf',format='pdf')
# plt.savefig(dirName+'core_matrix_202568003.pdf',format='pdf')
# plt.savefig(dirName+'core_matrix_202568014.pdf',format='pdf')







