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


# In[0]
nL_ = []
nL_ID = []
fn = ['../PF_fig/neuronlist_wt.txt','../PF_fig/neuronlist_cre.txt']
for fn_ in fn:
    with open(fn_, "r") as f:
        for line in f.readlines():
            line = line.strip('\n')
            neuronid = {}
            neuronid['sampleid'] = line[:6]
            neuronid['name'] = line[6:]
            nL_.append(neuronid)
            nL_ID.append(line)
# In[1]
pa = copy.deepcopy(pa_0)
region0 = 'PF'
region1 = 'CP'
region2 = 'ACA'
region3 = 'MOs'
region4 = 'STN'
region5 = 'ACB'
region6 = 'MOp'
region7 = 'SS'
regionNameColor_s = pa.setSourceRegion(region0,[(1,0,1)])
nL_0 = pa.getNeuronList()
# In[1-1]
regionNameColor_t1 = pa.setTargetRegion(region1,[(0,1,0)])
nL_4 = pa.getNeuronList(neuronList=nL_)
regionNameColor_t2 = pa.setTargetRegion(region7,[(0,0,1)])
nL_5 = pa.getNeuronList(neuronList=nL_4)

dirName = '../resource/PF2CP_20230630/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
dirName = '../resource/PF2CP_20230630/'+regionNameColor_t2[0]+'/'
if not os.path.exists(dirName):
    os.mkdir(dirName)

# In[2]    
nL_ = nL_5
neuronvis = nv.neuronVis((1200,900),renderModel=0)
neuronvis.addRegion(region1,[0,0,0])
neuronvis.addRegion(region2,[0,0,0])
neuronvis.addRegion(region3,[0,0,0])
neuronvis.render.setBackgroundColor([1,1,1])

re.regionName = region2
re.regionColor = [0,0,1]
re.getRegionMask()
for neuron in tqdm(nL_):
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    edges = re.tree2edges(tree)
    if edges:   
        re.buildTree(edges,somaHide=True)
        neuronvis = re.renderTree(lineWidth=2,color=[0.7,0,0.7],somaColor=[1,1,1],
                                   backgroundColor=[1,1,1],clearRoot=False,neuronvis=neuronvis,clip=[0,0,1,-5700.0])
re.regionName = region3
re.regionColor = [0,0,1]
re.getRegionMask()
for neuron in tqdm(nL_):
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    edges = re.tree2edges(tree)
    if edges:   
        re.buildTree(edges,somaHide=True)
        neuronvis = re.renderTree(lineWidth=2,color=[0,0.7,0],somaColor=[1,1,1],
                                   backgroundColor=[1,1,1],clearRoot=False,neuronvis=neuronvis,clip=[0,0,1,-5700.0])
    neuronvis.addNeuronByID(neuron['sampleid'], neuron['name'],color=[0,0,0.7],axonColor=[1, 0.8, 1],mirrorToRight=True,dendriteHide=True,axonHide=True)
pngName = '{:>03d}neurons_1'.format(len(nL_))
re.save3View(dirName,pngName,dist=20000,neuronvis=neuronvis)
neuronvis.render.run()
neuronvis.render.savepng(dirName+pngName+'_manual.png')
neuronvis.render.closeWindow()

# In[3]
somaP,_ = pa.getSomaPosition()
endP1 = pa.getEndPosition(regionName=regionNameColor_t1[0])
endP2 = pa.getEndPosition(regionName=regionNameColor_t2[0])
if len(endP2) != len(endP1):
    endP1 = pa.getEndPosition(regionName=regionNameColor_t1[0])
somaP = pa.somaPosition
xyzSoma = []
xyzEnd1 = []
xyzEnd2 = []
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
        
    points = endP2[ii]
    for p in points:
        pXYZ = list(np.asarray(p.xyz)/10)
        pXYZ[2] = 1140 - pXYZ[2] # mirror
        xyzEnd2.append(pXYZ)
    ii += 1
    
# xyzEnd1 = []
# for points in endP1:
#     for p in points:
#         xyzEnd1.append(list(np.asarray(p.xyz)/10))
# xyzEnd2 = []
# for points in endP2:
#     for p in points:
#         xyzEnd2.append(list(np.asarray(p.xyz)/10))

# In[1-1] load template
nrrdContext = nrrd.read('../resource/average_template_10_8bit.nrrd')
average_template = nrrdContext[0]

# In[1-2] load mask of brain region 
# xyz = xyzSoma
# regionNameColor = regionNameColor_s
APList = np.asarray(range(-30,44,2))/10 # in mm
# xyz = xyzEnd
# regionNameColor = regionNameColor_t
# APList = np.asarray(range(-30,10,2))/10 # in mm
regiMask_all = []
for regi in [regionNameColor_s[0],regionNameColor_t1[0],regionNameColor_t2[0]]:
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
    xyz_ = []
    for p in xyzSoma:
        if p[0]-10 < x < p[0]+10:
            # if p[2] > 570:
            #     p[2] = 1140 - p[2] # mirror to left
            xyz_.append(p)
    if xyz_ != []:
        plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor_s[1],marker=',',zorder=1)
        tag = False
        
    xyz_ = []
    for p in xyzEnd1:
        if p[0]-10 < x < p[0]+10:
            # if p[2] > 570:
                # p[2] = 1140 - p[2] # mirror to left
            xyz_.append(p)
    if xyz_ != []:
        plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor_t1[1],marker=',',zorder=1)
        tag = False
        
    xyz_ = []
    for p in xyzEnd2:
        if p[0]-10 < x < p[0]+10:
            # if p[2] > 570:
                # p[2] = 1140 - p[2] # mirror to left
            xyz_.append(p)
    if xyz_ != []:
        plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor_t2[1],marker=',',zorder=1)
        tag = False
        
    if tag:
        continue
    plt.box(on=False)
    plt.xticks(ticks=[])
    plt.yticks(ticks=[])
    plt.title('Bregma {:.2f} mm'.format(AP),fontsize=20)
    fig.savefig(dirName+'slice_AP_{:.2f}_mm_{:}_neurons.pdf'.format(AP,len(xyzSoma)))
    fig.savefig(dirName+'slice_AP_{:.2f}_mm_{:}_neurons.png'.format(AP,len(xyzSoma)))










