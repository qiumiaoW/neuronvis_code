# -*- coding: utf-8 -*-
"""
Created on Fri Jun 16 13:49:16 2023

@author: pc
"""
import sys,os,inspect,copy
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")
from tqdm import tqdm
import IONData
iondata = IONData.IONData()
import RenderEdges
re = RenderEdges.RenderEdges()
import ProjectionAna as PA
pa_0 = PA.ProjectionAna()
import Visual as nv
from tqdm import tqdm
import numpy as np
import nrrd
import BrainRegion as BR 
br = BR.BrainRegion()
br.praseJson()
import cv2
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42


# In[1]
region0 = 'VIS'
region1 = 'ACA'
# In[0]
dirName_r = '../resource/'+region0+'_2_'+region1+'_20230804/'
if not os.path.exists(dirName_r):
    os.mkdir(dirName_r)
# In[0-1] get sub region name
# br = BR.BrainRegion()
# br.praseJson()
subbr = br.getRegion(region0).children
subbrList_p = ['VISp']
subbrList_d = [];       subbrList_v = []
for child in subbr:
    if not ('1' in child.name or '2' in child.name or '4' in child.name or '5' in child.name or '6' in child.name):
        if 'a' in child.name or 'm' in child.name:
            subbrList_d.append(child.name)
        elif 'VISp' != child.name:
            subbrList_v.append(child.name)
# In[1-1]
# dirName = dirName_r+'p/'
# if not os.path.exists(dirName):
#     os.mkdir(dirName)
# pa = copy.deepcopy(pa_0)
# subbrList_ = subbrList_p
# regionNameColor_t1 = pa.setTargetRegion(region1,[(1,0,0)])

# dirName = dirName_r+'d/'
# if not os.path.exists(dirName):
#     os.mkdir(dirName)
# pa = copy.deepcopy(pa_0)
# subbrList_ = subbrList_d
# regionNameColor_t1 = pa.setTargetRegion(region1,[(1,1,0)])

dirName = dirName_r+'v/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
pa = copy.deepcopy(pa_0)
subbrList_ = subbrList_v
regionNameColor_t1 = pa.setTargetRegion(region1,[(0,1,1)])

nL_ = []
for r in subbrList_:
    pa.setSourceRegion(r)
    nL_.extend(pa.getNeuronList(prop_='terminal'))

# In[2]    
neuronvis = nv.neuronVis((800,600),renderModel=0)
neuronvis.addRegion(region0,[0.5,1,0.5])

neuronvis.addNeuronByList(nL_,mirrorToRight=True,axonHide=True,dendriteHide=True)
neuronvis.render.setBackgroundColor([1,1,1])
neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
neuronvis.render.savepng((dirName+'neuronNum_{:0>4d}_dorsal.png').format(len(nL_)))
neuronvis.render.setLookAt(eye=(0,0,20000),center=(0,0,0),up=(-1,0,0)) # right
neuronvis.render.savepng((dirName+'neuronNum_{:0>4d}_right.png').format(len(nL_)))
neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
neuronvis.render.savepng((dirName+'neuronNum_{:0>4d}_posterior.png').format(len(nL_)))
neuronvis.render.run()
neuronvis.render.savepng((dirName+'neuronNum_{:0>4d}_manual.png').format(len(nL_)))
neuronvis.clear() 
neuronvis.render.closeWindow()

# In[3]
somaP,_ = pa.getSomaPosition(neuronList=nL_)
endP1 = pa.getEndPosition(regionName=regionNameColor_t1[0])
somaP = pa.somaPosition
xyzSoma = []
xyzEnd1 = []
ii = 0
for p in somaP:
    mirror = False
    pXYZ = list(np.asarray(p.xyz)/10)
    if pXYZ[2] > 570:
        mirror = True
        pXYZ[2] = 1140 - pXYZ[2] # mirror to left
    xyzSoma.append(pXYZ)
    
    points = endP1[ii]
    for p in points:
        pXYZ = list(np.asarray(p.xyz)/10)
        pXYZ[2] = 1140 - pXYZ[2] # mirror
        xyzEnd1.append(pXYZ)
    ii += 1
    
# xyzEnd1 = []
# for points in endP1:
#     for p in points:
#         xyzEnd1.append(list(np.asarray(p.xyz)/10))
# xyzEnd2 = []
# for points in endP2:
#     for p in points:
#         xyzEnd2.append(list(np.asarray(p.xyz)/10))

# In[1-1] load template _________________________________________________________________
nrrdContext = nrrd.read('../resource/average_template_10_8bit.nrrd')
average_template = nrrdContext[0]

# In[1-2] load mask of brain region _________________________________________________________
# xyz = xyzSoma
# regionNameColor = regionNameColor_s
APList = np.asarray(range(-30,44,2))/10 # in mm
# xyz = xyzEnd
# regionNameColor = regionNameColor_t
# APList = np.asarray(range(-30,10,2))/10 # in mm
regiMask_all = []
for regi in [regionNameColor_t1[0]]:
    br1= br.getRegion(regi)
    br1.annotation()
    regiMask = br1.readdata.astype(np.uint8) # left mask only
    print('Region(left) mask of:',regi)
    regiMask_all.append(regiMask)

# In[1-3] find edge of brain region 
for AP in APList:
    # y = int(1000*float(1.2)/10)
    x = int( (-1000*AP + 5472)/10 )
    slice_ = average_template[x,:,:]
    tag = True
    fig = plt.figure()
    ax = plt.imshow(slice_,cmap='gray',vmin=0,vmax=255,zorder=0)
    for regiMask in regiMask_all:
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
            tag = False
            plt.scatter(edgeP[:,1],edgeP[:,0],s=0.01,c=[(1,1,1)],zorder=2)
    # if tag:
    #     continue
    tag = True
    # xyz_ = []
    # for p in xyzSoma:
    #     if p[0]-10 < x < p[0]+10:
    #         # if p[2] > 570:
    #         #     p[2] = 1140 - p[2] # mirror to left
    #         xyz_.append(p)
    # if xyz_ != []:
    #     plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor_s[1],marker=',',zorder=1)
    #     tag = False
        
    xyz_ = []
    for p in xyzEnd1:
        if p[0]-10 < x < p[0]+10:
            # if p[2] > 570:
                # p[2] = 1140 - p[2] # mirror to left
            xyz_.append(p)
    if xyz_ != []:
        plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor_t1[1],marker=',',zorder=1)
        tag = False
        
    # xyz_ = []
    # for p in xyzEnd2:
    #     if p[0]-10 < x < p[0]+10:
    #         # if p[2] > 570:
    #             # p[2] = 1140 - p[2] # mirror to left
    #         xyz_.append(p)
    # if xyz_ != []:
    #     plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor_t2[1],marker=',',zorder=1)
    #     tag = False
        
    if tag:
        continue
    plt.box(on=False)
    plt.xticks(ticks=[])
    plt.yticks(ticks=[])
    plt.title('Bregma {:.2f} mm'.format(AP),fontsize=20)
    fig.savefig(dirName+'slice_AP_{:.2f}_mm_{:}_neurons.pdf'.format(AP,len(xyzSoma)))
    fig.savefig(dirName+'slice_AP_{:.2f}_mm_{:}_neurons.png'.format(AP,len(xyzSoma)))










