# -*- coding: utf-8 -*-
"""
Created on Fri Oct 14 15:50:02 2022

@author: trxie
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
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
import seaborn as sns
import matplotlib.pyplot as plt
import Visual as nv
import nrrd
import pandas as pd
from matplotlib.patches import Patch
import BrainRegion as BR 
br = BR.BrainRegion()
br.praseJson()
import cv2
import RenderEdges
re = RenderEdges.RenderEdges()
from tqdm import tqdm
import IONData
iondata = IONData.IONData()


pa = PA.ProjectionAna()

regionNameColor_s = pa.setSourceRegion('ORB',color = [1, 0, 1])
regionNameColor_t = pa.setTargetRegion('VISp5',color = [(0, 1, 0)])
prop_='terminal'
thres_ = 20
thresholdLen = 1 # in mm

dirName = '../resource/'+regionNameColor_s[0]+'_2_'+regionNameColor_t[0]+'/'
if not os.path.exists(dirName):
    os.mkdir(dirName)

# In[0]
# AP2x[-1000*float(p['B'])+5472], DV2y[1000*float(p['D'])], ML2z[float(p['L'])*1000+5700]
# B1 = 2; B2 = 1.2; L1 = -1.0; L2 = 1.0; # in mm, from bregma
# x1 = (-1000*float(B1)+5472) # in um
# x2 = (-1000*float(B2)+5472)
# z1 = (float(L1)*1000+5700)
# z2 = (float(L2)*1000+5700)
# lim = [[x1,0,z1],[x2,8000,z2]] # [[0,0,0],[13200,8000,11400]]
neuronList = pa.getNeuronList(prop_=prop_,checkSwc=False,side='ipsi',thresholdNum=thres_,somaLim=[])

# # In[1] soma position
# somaP,_ = pa.getSomaPosition()
# # endP = pa.getEndPosition()
# xyzSoma = []
# for p in somaP:
#     xyzSoma.append(list(np.asarray(p.xyz)/10))
# # xyzEnd = []
# # for points in endP:
# #     for p in points:
# #         xyzEnd.append(list(np.asarray(p.xyz)/10))
# # In[1-1] load template
# nrrdContext = nrrd.read('../resource/average_template_10_8bit.nrrd')
# average_template = nrrdContext[0]

# # In[1-2] load mask of brain region 
# xyz = xyzSoma
# regionNameColor = regionNameColor_s
# APList = np.asarray(range(12,24,2))/10 # in mm
# # xyz = xyzEnd
# # regionNameColor = regionNameColor_t
# # APList = np.asarray(range(-30,10,2))/10 # in mm
# regi = regionNameColor[0]
# br1= br.getRegion(regi)
# br1.annotation()
# regiMask = br1.readdata.astype(np.uint8) # left mask only
# print('Region(left) mask of:',regi)

# # In[1-3] fand edge of brain region 
# for AP in APList:
#     # y = int(1000*float(1.2)/10)
#     x = int( (-1000*AP + 5472)/10 )
#     slice_ = average_template[x,:,:]
#     regiMask_ = regiMask[x,:,:]
#     # regiMask_ = regiMask.sum(1).astype(np.uint8)
#     regiMask_[regiMask_>0] = 255
#     kernel = np.ones((2,2),np.uint8)
#     regiMask_ = cv2.morphologyEx(regiMask_,cv2.MORPH_CLOSE,kernel)
#     regiEdge_ = cv2.Canny(regiMask_,0,255)
#     cv2.imshow('raw', regiMask_)
#     cv2.imshow('Canny', regiEdge_)
#     edgeP = []
#     for ii in range(regiEdge_.shape[0]):
#         for jj in range(regiEdge_.shape[1]):
#             if regiEdge_[ii,jj] == 255:
#                 edgeP.append([ii,jj])
#     edgeP = np.asarray(edgeP)
#     # # In[1-4] show template and edge
#     if edgeP != []:
#         fig = plt.figure()
#         ax = plt.imshow(slice_,cmap='gray',vmin=0,vmax=255,zorder=0)
#         plt.scatter(edgeP[:,1],edgeP[:,0],s=0.01,c=[(1,1,1)],zorder=2)
#     else:
#         continue
#     xyz_ = []
#     for p in xyz:
#         if p[0]-10 < x < p[0]+10:
#             if p[2] > 570:
#                 p[2] = 1140 - p[2] # mirror to left
#             xyz_.append(p)
#     if xyz_ != []:
#         plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor[1],marker=',',zorder=1)
#     else:
#         continue
#     plt.box(on=False)
#     plt.xticks(ticks=[])
#     plt.yticks(ticks=[])
#     plt.title('Bregma {:.2f} mm'.format(AP),fontsize=20)
#     fig.savefig(dirName+regionNameColor[0]+'_slice_AP_{:.2f}_mm_2.pdf'.format(AP))
#     fig.savefig(dirName+regionNameColor[0]+'_slice_AP_{:.2f}_mm_2.png'.format(AP))

# # In[1-3]
# depth = 1
# y = int(1000*float(depth)/10)
# x = int( (-1000*2 + 5472)/10 )
# slice_ = average_template[:,y,:]
# # regiMask_ = regiMask[:,y,:]
# regiMask_ = regiMask.sum(1).astype(np.uint8)
# regiMask_[regiMask_>0] = 255
# kernel = np.ones((2,2),np.uint8)
# regiMask_ = cv2.morphologyEx(regiMask_,cv2.MORPH_CLOSE,kernel)
# regiEdge_ = cv2.Canny(regiMask_,0,255)
# regiEdge_[x,:] = 255
# cv2.imshow('raw', regiMask_)
# cv2.imshow('Canny', regiEdge_)
# edgeP = []
# for ii in range(regiEdge_.shape[0]):
#     for jj in range(regiEdge_.shape[1]):
#         if regiEdge_[ii,jj] == 255:
#             edgeP.append([ii,jj])
# edgeP = np.asarray(edgeP)
# # fig = plt.figure()
# # ax = plt.imshow(slice_,cmap='gray',vmin=0,vmax=255,zorder=0)
# # In[1-4] show template and edge
# if edgeP != []:
#     fig = plt.figure()
#     ax = plt.imshow(slice_,cmap='gray',vmin=0,vmax=255,zorder=0)
#     plt.scatter(edgeP[:,1],edgeP[:,0],s=0.01,c=[(1,1,1)],zorder=2)
# xyz_ = []
# for p in xyz:
#     if p[2] > 570:
#         p[2] = 1140 - p[2] # mirror to left
#     xyz_.append(p)
# if xyz_ != []:
#     plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,0],s=2,c=regionNameColor[1],marker=',',zorder=1)
# plt.box(on=False)
# plt.xticks(ticks=[])
# plt.yticks(ticks=[])
# plt.title('Depth {:.2f} mm'.format(depth),fontsize=20)
# fig.savefig(dirName+regionNameColor[0]+'_slice_depth_{:.2f}_mm_2.pdf'.format(depth))
# fig.savefig(dirName+regionNameColor[0]+'_slice_depth_{:.2f}_mm_2.png'.format(depth))

# In[2] show neuron
neuronvis = nv.neuronVis((800,600))
neuronvis.addRegion(regionNameColor_s[0],[0,0,0])
neuronvis.addRegion('VISp',[0,0,0])
neuronvis.addNeuronByList(neuronList,mirrorToRight=False,somaHide=False,dendriteHide=True,axonHide=False)
neuronvis.render.setBackgroundColor([1,1,1])
neuronvis.render.setLineWidth(2)
neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
neuronvis.render.savepng((dirName+regionNameColor_s[0]+'_num{:0>3d}_dorsal.png').format(len(neuronList)))
neuronvis.render.setLookAt(eye=(0,0,20000),center=(0,0,0),up=(-1,0,0)) # left
neuronvis.render.savepng((dirName+regionNameColor_s[0]+'_num{:0>3d}_right.png').format(len(neuronList)))
neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
neuronvis.render.savepng((dirName+regionNameColor_s[0]+'_num{:0>3d}_posterior.png').format(len(neuronList)))
neuronvis.render.run()
neuronvis.render.savepng((dirName+regionNameColor_s[0]+'_num{:0>3d}_manual.png').format(len(neuronList)))
neuronvis.render.closeWindow()

# In[1-1] load template
nrrdContext = nrrd.read('../resource/average_template_10_8bit.nrrd')
average_template = nrrdContext[0]

# In[1-2] load mask of brain region 
regi = 'VISp'
br1= br.getRegion(regi)
br1.annotation()
regiMask = br1.readdata.astype(np.uint8) # left mask only
print('Region(left) mask of:',regi)
regiMask = regiMask

# In[1-2] fand edge of brain region 
# y = int(1000*float(4)/10) # 4 for TH, 5 for VM, 3.9 for PO, 4.7 for VPL
AP = -2.8 # in mm
x = int( (-1000*AP + 5472)/10 )
slice_ = average_template[x,:,:]
regiMask_ = regiMask[x,:,:]
# regiMask_ = regiMask.sum(0).astype(np.uint8)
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
ax = fig.add_subplot(1, 1, 1) 
ax.invert_yaxis()
# ax = plt.imshow(slice_,cmap='gray',vmin=0,vmax=255,zorder=0)
# plt.scatter(edgeP[:,1],edgeP[:,0],s=0.01,c=[(1,1,1)],zorder=2)
plt.plot(edgeP[:,1],edgeP[:,0],'k,',markersize=0.1,zorder=2)
# plt.plot([edgeP[:,1].max()-130,edgeP[:,1].max()-30],[edgeP[:,0].max(),edgeP[:,0].max()],'w-',markersize=0.01,zorder=2)
# In[2-1] load neuron
colorSet = [[1,0,0],[0,1,0]]
re.setRegion(regionName='VISp')
re.getRegionMask()
ii = 0
for neuron in tqdm(neuronList[:]):
# for neuron in [{'sampleid':'211466','name':'026.swc'}]: # s5
# for neuron in [{'sampleid':'210729','name':'030.swc'}]: # s6
# for neuron in [{'sampleid':'210729','name':'048.swc'}]: # s7
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    edges = re.tree2edges(tree,side='left',mirrorSomaTo='left')
    if edges:
        for edge in edges:
            points = []
            for p in edge.data:
                points.append(p.xyz)
            pArr = np.array(points)
            plt.plot(pArr[:,2]/10,pArr[:,1]/10,linewidth=0.5,c=colorSet[ii],zorder=1)
    ii += 1
plt.tick_params(left = False, right = False , labelleft = False ,
                labelbottom = False, bottom = False)

plt.savefig(dirName+'example.pdf',format='pdf')