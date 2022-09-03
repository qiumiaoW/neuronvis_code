# -*- coding: utf-8 -*-
"""
Created on Tue Aug  9 19:55:38 2022

@author: Xie
"""

import sys,copy,os
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")
import IONData
import BrainRegion as BR 
import nrrd
import numpy as np
import Flatmap
import BoundLaplace
import time
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import Visual as nv
import pickle
import json


layer = [120, 400, 570, 850, 1200] # in micron, SS results employing ../neuronVis/LayerThickness.py
layerName = ['L1','L2/3','L4','L5','L6']

iondata = IONData.IONData()
br = BR.BrainRegion()
br.praseJson()
_,FP = iondata.getAnnotation()
annotation, _ = nrrd.read(FP)

subRegion0 = br.getRegionList('ORB')
subRegionID0 = []
for sub_ in subRegion0:
    subRegionID0.append(sub_[-1])
# subRegion0 = br.getRegionList('ORBv')
# for sub_ in subRegion0:
#     subRegionID0.append(sub_[-1])    
    
neuronList = iondata.getNeuronListBySomaRegion('ORB')
neuronList_ORB = []
for neuron in neuronList:
    if neuron['sampleid'] != '000002' and neuron['sampleid'] != 'sample':
        property_ = iondata.getNeuronPropertyByID(
            neuron['sampleid'], neuron['name']) # neuron in neuronList:
        rootxyz = property_['somapoint']
        regionID = annotation[int(rootxyz[0]/10),int(rootxyz[1]/10),int(rootxyz[2]/10)]
        if regionID in subRegionID0:
            neuronList_ORB.append(neuron)
def getAxonLengthBiRegion(property_, brpropertyLeft, brpropertyRight, regionName):
    """
    import IONData as IONData
    import BrainRegion as BR
    iondata = IONData.IONData()
    br = BR.BrainRegion()
    br.praseJson()
    brpropertyLeft = BR.RegionProperty(copy.deepcopy(br))
    brpropertyRight = BR.RegionProperty(copy.deepcopy(br))
    property_ = iondata.getNeuronPropertyByID(
        neuron['sampleid'], neuron['name']) # neuron in neuronList:
    brpropertyLeft.setProperty(property_['projectleftregion'])
    brpropertyRight.setProperty(property_['projectrightregion'])
    """
    leftSum = brpropertyLeft.getSumProperty(regionName)
    rightSum = brpropertyRight.getSumProperty(regionName)
    if property_['somapoint'][2] < 5700:
        ipsi = leftSum
        contra = rightSum
    else:
        ipsi = rightSum
        contra = leftSum
    return ipsi, contra

flatenPara=Flatmap.createSurfaceGraph()
iondata = IONData.IONData()

res,gridpath = iondata.getFileFromServer("boundlaplace20.nrrd")
grid,header = nrrd.read(gridpath)

resRelaxation,RelaxationPath=iondata.getFileFromServer('boundlaplaceout20.nrrd')
relaxation,relaxationheader = nrrd.read(RelaxationPath)

resdv0,dv0Path=iondata.getFileFromServer('dv0.nrrd')
dv0,dv0header = nrrd.read(dv0Path)
resdv1,dv1Path=iondata.getFileFromServer('dv1.nrrd')
dv1,dv1header = nrrd.read(dv1Path)
resdv2,dv2Path=iondata.getFileFromServer('dv2.nrrd')
dv2,dv2header = nrrd.read(dv2Path)

dv0=dv0.astype(np.float32)/1000-1
dv1=dv1.astype(np.float32)/1000-1
dv2=dv2.astype(np.float32)/1000-1
def p2d(pointPosition):
    point = []
    pointjson = []
    temp = {}
    for p in pointPosition:
        z =float(p.z)/20
        if z > 285:
            z = 570 - z
        point.append([float(p.x)/20,float(p.y)/20,z])
        temp['xyz'] = point
        pointjson.append(temp)        
        
    out=BoundLaplace.ComputeStreamlines(grid,dv0,dv1,dv2,point)
    
    pointDepth = []
    index=0
    for p in out:
        # p2d = Flatmap.map2Flatmap(flatenPara,np.array(p[1])*2,True)
        # print("point:",index,p2d)
        # pointjson[index]['flatmap']=p2d
        pointjson[index]['depth']=out[index][0]*20
        pointDepth.append(out[index][0]*20)
        index+=1
    return pointDepth
    
# In[1] VIS to SS
neuronList_ = neuronList_ORB
regionNameColor = ['ORB', [0.5,1.0,0.5]]
regionNameTargret1 = ['VISam', [0.5,0.5,1.0]]
regionNameTargret = ['VISp', [0.5,0.5,1.0]]
endColor1 = 'm'
endColor = 'g'
endColor2 = 'y'
    
subRegion = br.getRegionList(regionNameTargret[0])
subRegionID = []
for sub_ in subRegion:
    subRegionID.append(sub_[-1])
    
subRegion = br.getRegionList(regionNameTargret1[0])
subRegionID1 = []
for sub_ in subRegion:
    subRegionID1.append(sub_[-1])

# In[2] get the projected neuron list 
neuronList__ = [] # in VISp
for neuron in neuronList_:
    property_ = iondata.getNeuronPropertyByID(
        neuron['sampleid'], neuron['name']) # neuron in neuronList:
    brproperty=BR.RegionProperty(copy.deepcopy(br))
    brproperty.setProperty(property_['terminalregion'])
    brpropertyLeft = BR.RegionProperty(copy.deepcopy(br))
    brpropertyRight = BR.RegionProperty(copy.deepcopy(br))
    brpropertyLeft.setProperty(property_['terminalregion'])
    brpropertyRight.setProperty(property_['terminalregion'])
    ipsi, contra = getAxonLengthBiRegion(
        property_, brpropertyLeft, brpropertyRight, regionNameTargret[0])
    if ipsi + contra > 0:
        neuronList__.append(neuron)
neuronList___ = [] # in VISam
for neuron in neuronList_:
    property_ = iondata.getNeuronPropertyByID(
        neuron['sampleid'], neuron['name']) # neuron in neuronList:
    brproperty=BR.RegionProperty(copy.deepcopy(br))
    brproperty.setProperty(property_['terminalregion'])
    brpropertyLeft = BR.RegionProperty(copy.deepcopy(br))
    brpropertyRight = BR.RegionProperty(copy.deepcopy(br))
    brpropertyLeft.setProperty(property_['terminalregion'])
    brpropertyRight.setProperty(property_['terminalregion'])
    ipsi, contra = getAxonLengthBiRegion(
        property_, brpropertyLeft, brpropertyRight, regionNameTargret1[0])
    if ipsi + contra > 0:
        neuronList___.append(neuron)
neuronList___2 = [] # in VISp and VISam
for neuron in neuronList__:
    property_ = iondata.getNeuronPropertyByID(
        neuron['sampleid'], neuron['name']) # neuron in neuronList:
    brproperty=BR.RegionProperty(copy.deepcopy(br))
    brproperty.setProperty(property_['terminalregion'])
    brpropertyLeft = BR.RegionProperty(copy.deepcopy(br))
    brpropertyRight = BR.RegionProperty(copy.deepcopy(br))
    brpropertyLeft.setProperty(property_['terminalregion'])
    brpropertyRight.setProperty(property_['terminalregion'])
    ipsi, contra = getAxonLengthBiRegion(
        property_, brpropertyLeft, brpropertyRight, regionNameTargret1[0])
    if ipsi + contra > 0:
        neuronList___2.append(neuron)

# In[3] get the position of soma  
somaPosition = []
# endPosition = []
# endNum = []
for neuron in neuronList__:
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    somaPosition.append(tree.root)
    # num = 0
    # for p in tree.terminals: 
    #     regionID = annotation[int(p.x/10),int(p.y/10),int(p.z/10)]
    #     if regionID in subRegionID:
    #         endPosition.append(p)
    #         num += 1
    # endNum.append(num)
somaPosition1 = []
for neuron in neuronList___:
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    somaPosition1.append(tree.root)    
somaPosition2 = []
for neuron in neuronList___2:
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    somaPosition2.append(tree.root) 
# In[4] get depth
somaDepth = p2d(somaPosition)
somaDepth_ = []
nList = []
for ii in range(len(somaPosition)):
    if somaDepth[ii] != 0:
        nList.append(neuronList___[ii])
        somaDepth_.append(somaDepth[ii])
# In[4-1]        
somaPosition = []
endPosition = []
endNum = []
for neuron in nList:
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    somaPosition.append(tree.root)
        
    num = 0
    for p in tree.terminals: 
        if p.x > 13200 or p.y > 8000 or p.z > 11400:
            print(p)
            continue
        regionID = annotation[int(p.x/10),int(p.y/10),int(p.z/10)]
        if regionID in subRegionID1:
            if tree.root.z < 5700:
                p.xyz[2] = 11400 - p.xyz[2] 
                p.z = 11400 - p.z
            endPosition.append(p)
            num += 1
    endNum.append(num)
        
# endDepth = p2d(endPosition)
# delInd = list(np.where(np.asarray(endDepth)==0))[0]
# endDepth_ = [i for num,i in enumerate(endDepth) if num not in delInd]
# In[2]
data = pd.DataFrame(somaDepth_, columns=['Depth'])
fig = plt.figure()
ax1 = fig.add_subplot(1, 1, 1)  
ax1 = sns.kdeplot(data=data,y='Depth')
ax1.set_ylabel("Depth ($\mu$m)")  
ax1.set_ylim([0,1250])
ax1.invert_yaxis()    
ax1.set_title('Somas in '+regionNameColor[0])

# data = pd.DataFrame(endDepth_, columns=['Depth'])
# ax2 = fig.add_subplot(1, 2, 2)  
# ax2 = sns.kdeplot(data=data,y='Depth')
# plt.yticks(ticks=[])
# ax2.set_ylabel("")  
# ax2.set_ylim([0,1250])
# ax2.invert_yaxis()    
# ax2.set_title('Terminals in '+regionNameTargret[0])

# In[3] layer shade
# fontsize = 10
# ii = 0
# ymin = 0
# tx1 = ax1.get_xlim()[1]*(1.05)
# # tx2 = ax2.get_xlim()[1]*(1.05)

# for ln in layerName:
#     ymax = layer[ii]
#     ymean = (ymin + ymax) / 2    
#     if (ii % 2) == 0:
#         ax1.axhspan(ymin, ymax, color='grey', alpha=0.2, linewidth=0)
#         # ax2.axhspan(ymin, ymax, color='grey', alpha=0.2, linewidth=0)
#     # else:
#     #     ax1.axhspan(ymin, ymax, color='grey', alpha=0.1, linewidth=0)
#     if fontsize>0:
#         ax1.text(tx1, ymean, ln, fontdict={'va':'center', 'ha':'left', 'fontsize':fontsize})    
#         # ax2.text(tx2, ymean, ln, fontdict={'va':'center', 'ha':'left', 'fontsize':fontsize})    
#     ymin = ymax
#     ii += 1

# In[4] save fig
dirName = '../resource/'+regionNameColor[0]+'_all_2_'+regionNameTargret1[0]+'Or'+regionNameTargret[0]+'/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
fig.savefig(dirName+'layerDistribution.pdf')
fig.savefig(dirName+'layerDistribution.png')

with open(dirName+'nList.pkl','wb') as f:
    pickle.dump(nList, f)
with open((dirName+'nList.json'), 'w') as f:
    json.dump(nList, f) 
# with open(dirName+'ORB2VISam.pkl','wb') as f:
#     pickle.dump([neuronList___,xyz1], f)
# with open(dirName+'ORB2VISp.pkl','wb') as f:
#     pickle.dump([neuronList__,xyz], f)
    
# with open((dirName+'nList.json'),'r') as f:
#     nList = json.load(f) 

# In[5] show neuron
# neuronvis = nv.neuronVis((800,600))
# ii = 0
# for neuron in nList:    
#     neuronvis.addNeuronByID(neuron['sampleid'], neuron['name'],mirrorToRight=True,
#                             somaColor=[1,1,1],axonColor=[1,0,1],dendriteHide=True)
#     neuronvis.addRegion(regionNameColor[0],regionNameColor[1])
#     neuronvis.addRegion(regionNameTargret[0],regionNameTargret[1])
#     neuronvis.render.setLineWidth(1)
#     neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
#     neuronvis.render.savepng((dirName+'neuron_{:0>3d}_dorsal.png').format(ii))
#     neuronvis.render.setLookAt(eye=(0,0,-20000),center=(0,0,0),up=(-1,0,0)) # left
#     neuronvis.render.savepng((dirName+'neuron_{:0>3d}_left.png').format(ii))
#     neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
#     neuronvis.render.savepng((dirName+'neuron_{:0>3d}_posterior.png').format(ii))
#     neuronvis.clear() 
#     ii += 1
# neuronvis.addNeuronByList(nList,mirrorToRight=True,somaColor=[1,1,1],dendriteHide=True)
# neuronvis.addRegion(regionNameColor[0],regionNameColor[1])
# neuronvis.addRegion(regionNameTargret[0],regionNameTargret[1])
# neuronvis.render.setLineWidth(1)
# neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
# neuronvis.render.savepng((dirName+'neuron_all_dorsal.png'))
# neuronvis.render.setLookAt(eye=(0,0,-20000),center=(0,0,0),up=(-1,0,0)) # left
# neuronvis.render.savepng((dirName+'neuron_all_left.png'))
# neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
# neuronvis.render.savepng((dirName+'neuron_all_posterior.png'))
# neuronvis.clear() 
# neuronvis.render.closeWindow()

# # In[6] 2D demo neuron
# def flatneuron(neurontree):
#     fig = plt.figure()
#     ax = fig.add_subplot(1, 1, 1)  
#     index=0
#     soma = []
#     lastP = []
#     for edge in neurontree.edges:
#         # print(index)
#         index+=1
#         points=[]
#         pp = edge.data[0:-1:20]
#         pp.append(edge.data[-1])
#         for point in pp:
#             z =float(point.xyz[2])/20
#             if z > 285:
#                 z = 570 - z
#             points.append([point.xyz[0]/20,point.xyz[1]/20,z])
#         point=edge.data[-1]
#         points.append([point.xyz[0]/20,point.xyz[1]/20,z])
#         out=BoundLaplace.ComputeStreamlines(grid,dv0,dv1,
#                                         dv2,copy.deepcopy(points))
#         # ii = 1
#         # while out[-1][0]==0:
#         #     out[-1][0] = out[-1-ii][0]
#         #     ii += 1
#         #     if ii == len(out):
#         #         break
            
#         newPoint = []     
#         ii = 0
#         for p in out:
#             depth = p[0]
#             if depth != 0:
#                 newPoint.append([points[ii][0]*20,depth*20,points[ii][2]*20])
#             ii += 1
#         if newPoint == []:
#             continue
#         if soma == []:
#             soma = newPoint[0]
#         ax.plot(np.array(newPoint)[:,0],np.array(newPoint)[:,1],ls='-',c='r',zorder=0)     
#         ax.scatter(np.array(soma)[0],np.array(soma)[1],s=50,c='k',alpha=0.6,zorder=1)
#     ax.invert_yaxis() 
#     # plt.xlim([6000,7700])
#     # plt.xticks(ticks=[])
#     # plt.yticks(ticks=[])
#     plt.box(on=False)
    
#     # layer shade
#     fontsize = 10
#     ii = 0
#     ymin = 0
#     tx = ax.get_xlim()[1]*(1.01)

#     for ln in layerName:
#         ymax = layer[ii]
#         ymean = (ymin + ymax) / 2    
#         if (ii % 2) == 0:
#             ax.axhspan(ymin, ymax, color='grey', alpha=0.2, linewidth=0)
#         # else:
#         #     ax.axhspan(ymin, ymax, color='grey', alpha=0.1, linewidth=0)
#         if fontsize>0:
#             ax.text(tx, ymean, ln, fontdict={'va':'center', 'ha':'left', 'fontsize':fontsize})    
#         ymin = ymax
#         ii += 1

#     # ax = fig.add_subplot(1, 2, 2)  
#     # for edge in neurontree.edges:
#     #     points=[]
#     #     for point in edge.data:
#     #         points.append([point.xyz[0],point.xyz[1],point.xyz[2]])
#     #     ax.plot(np.array(points)[:,0],np.array(points)[:,1],ls='-',c='k',zorder=0)   
#     # plt.show()
#     return fig

# neurontree = iondata.getNeuronTreeByID(nList[10]['sampleid'],nList[10]['name'])
# fig = flatneuron(neurontree)
# fig.savefig(dirName+'neuron_010_layerDistribution_1.pdf')

# In[8]
nrrdContext = nrrd.read('../resource/average_template_10_8bit.nrrd')
average_template = nrrdContext[0]
# nrrd.write('../resource/average_template_10_8bit_coronal.nrrd', average_template.T)
# In[8-1]
xyz = []
for p in endPosition:
    xyz.append(list(np.asarray(p.xyz)/10))
with open(dirName+'endXYZ_'+regionNameColor[0]+'.pkl','wb') as f:
    pickle.dump(xyz, f)
APList = [1.94, 1.54, 1.18, 0.86, 0.5, 0.14, -0.22, -0.58, -0.94, -1.34, -1.7, -2.06, -2.3] # in mm
# fig = plt.figure(figsize=(1.5, 3), dpi=300)
ii = 1
for AP in APList:
    x = int( (-1000*AP + 5472)/10 )
    slice_ = average_template[x,:,:]
    xyz_ = []
    for p in xyz:
        if p[0]-10 < x < p[0]+10:
            # if p[2] < 570:
            #     p[2] = 1140 - p[2]
            xyz_.append(p)
       
    fig = plt.figure()
    # ax = fig.add_subplot(4, 2, ii) 
    ax = plt.imshow(slice_,cmap='gray',vmin=0,vmax=255,zorder=0)
    if xyz_ != []:
        plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=endColor,marker=',',zorder=1)
    plt.box(on=False)
    plt.xticks(ticks=[])
    plt.yticks(ticks=[])
    plt.title('Bregma {:.2f} mm'.format(AP),fontsize=20)
    ii += 1
    fig.savefig(dirName+'CP_slice_AP_{:.2f}_mm_2.pdf'.format(AP))
    fig.savefig(dirName+'CP_slice_AP_{:.2f}_mm_2.png'.format(AP))

# In[8-3]
xyz = [];   xyz1 = [];   xyz2 = []
for p in somaPosition:
    xyz.append(list(np.asarray(p.xyz)/10))
for p in somaPosition1:
    xyz1.append(list(np.asarray(p.xyz)/10))
for p in somaPosition2:
    xyz2.append(list(np.asarray(p.xyz)/10))
# with open(dirName+'endXYZ_'+regionNameColor[0]+'.pkl','wb') as f:
#     pickle.dump(xyz, f)
APList = [3.2, 2.96, 2.8, 2.68, 2.46, 2.22, 1.98] # in mm
# fig = plt.figure(figsize=(1.5, 3), dpi=300)
ii = 1
for AP in APList:
    x = int( (-1000*AP + 5472)/10 )
    slice_ = average_template[x,:,:]
    xyz_ = []
    for p in xyz:
        if p[0]-10 < x < p[0]+10:
            if p[2] < 570:
                p[2] = 1140 - p[2]
            xyz_.append(p)
       
    fig = plt.figure()
    # ax = fig.add_subplot(4, 2, ii) 
    ax = plt.imshow(slice_,cmap='gray',vmin=0,vmax=255,zorder=0)
    if xyz_ != []:
        plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=endColor,marker=',',zorder=2)
    
    xyz_ = []
    for p in xyz1:
        if p[0]-10 < x < p[0]+10:
            if p[2] < 570:
                p[2] = 1140 - p[2]
            xyz_.append(p)
       
    if xyz_ != []:
        plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=endColor1,marker=',',zorder=1)
    
    xyz_ = []
    for p in xyz2:
        if p[0]-10 < x < p[0]+10:
            if p[2] < 570:
                p[2] = 1140 - p[2]
            xyz_.append(p)
       
    if xyz_ != []:
        plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=endColor2,marker=',',zorder=3)
    plt.box(on=False)
    plt.xticks(ticks=[])
    plt.yticks(ticks=[])
    plt.title('Bregma {:.2f} mm'.format(AP),fontsize=20)
    ii += 1
    fig.savefig(dirName+'ORB2VISamOrVISp_slice_AP_{:.2f}_mm_2.pdf'.format(AP))
    fig.savefig(dirName+'ORB2VISamOrVISp_slice_AP_{:.2f}_mm_2.png'.format(AP))
    
# In[8-2]
# dirNameNew = '../resource/'+regionNameColor[0]+'_SS_2_'+regionNameTargret[0]+'/'
# if not os.path.exists(dirNameNew):
#     os.mkdir(dirNameNew)
# with open(dirNameNew+'endXYZ_SS.pkl','rb') as f:
#     xyzSS = pickle.load(f)
# with open(dirNameNew+'endXYZ_VIS.pkl','rb') as f:
#     xyzVIS = pickle.load(f)
# APList = [-0.46, -0.70, -0.94, -1.22, -1.46, -1.7,-1.94,-2.18] # in mm
# # fig = plt.figure(figsize=(1.5, 3), dpi=300)
# ii = 1
# for AP in APList:
#     x = int( (-1000*AP + 5472)/10 )
#     slice_ = average_template[x,:,:]
#     xyz_SS = []
#     for p in xyzSS:
#         if p[0]-10 < x < p[0]+10:
#             if p[2] < 570:
#                 p[2] = 1140 - p[2]
#             xyz_SS.append(p)
#     xyz_VIS = []
#     for p in xyzVIS:
#         if p[0]-10 < x < p[0]+10:
#             if p[2] < 570:
#                 p[2] = 1140 - p[2]
#             xyz_VIS.append(p)
       
#     fig = plt.figure()
#     # ax = fig.add_subplot(4, 2, ii) 
#     ax = plt.imshow(slice_,cmap='gray',vmin=0,vmax=255,zorder=0)
#     if xyz_SS != []:
#         plt.scatter(np.asarray(xyz_SS)[:,2],np.asarray(xyz_SS)[:,1],s=2,c='m',marker=',',zorder=1)
#     if xyz_VIS != []:
#         plt.scatter(np.asarray(xyz_VIS)[:,2],np.asarray(xyz_VIS)[:,1],s=2,c='g',marker=',',zorder=2)
#     plt.box(on=False)
#     plt.xticks(ticks=[])
#     plt.yticks(ticks=[])
#     plt.title('Bregma {:.2f} mm'.format(AP),fontsize=20)
#     ii += 1
#     fig.savefig(dirNameNew+'RT_slice_AP_{:.2f}_mm_2.pdf'.format(AP))
#     fig.savefig(dirNameNew+'RT_slice_AP_{:.2f}_mm_2.png'.format(AP))




