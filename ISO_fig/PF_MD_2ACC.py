# -*- coding: utf-8 -*-
"""
Created on Sat Oct  8 10:56:18 2022

@author: pc
"""
import sys,os,inspect
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")
import ProjectionAna as PA
import nrrd
import numpy as np
import matplotlib.pyplot as plt


dirName = '../resource/PF_MD_2ACC/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
    
pa = PA.ProjectionAna()

regionNameColor_PF = pa.setSourceRegion('PF',color = [0, 1, 0])
regionNameColor_t = pa.setTargetRegion('ACA',color = [1, 0, 1])

lim = [[-1000*float(-2.1)+5472,0,0],[-1000*float(-2.3)+5472,8000,11400]] # [[0,0,0],[13200,8000,11400]]
neuronList1 = pa.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=0,somaLim=lim)

regionNameColor_MD = pa.setSourceRegion('MD',color = [1, 1, 0])

lim = [[-1000*float(-1.8)+5472,0,0],[-1000*float(-2.1)+5472,8000,11400]] # [[0,0,0],[13200,8000,11400]]
neuronList2 = pa.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=0,somaLim=lim)

endP_PF= pa.getEndPosition(regionName='ACA',neuronList=neuronList1)
endP_MD= pa.getEndPosition(regionName='ACA',neuronList=neuronList2)

# In[1]
nrrdContext = nrrd.read('../resource/average_template_10_8bit.nrrd')
average_template = nrrdContext[0]

# In[1-1]
xyz = []
for points in endP_PF:
    for p in points:
        xyz.append(list(np.asarray(p.xyz)/10))
xyz1 = []
for points in endP_MD:
    for p in points:
        xyz1.append(list(np.asarray(p.xyz)/10))
APList = [1.7, 1.54, 1.34, 1.10, 0.86, 0.62, 0.38, 0.14, -0.10, -0.34] # in mm
# APList = np.asarray(range(-15,8))*0.5# in mm
# fig = plt.figure(figsize=(1.5, 3), dpi=300)
ii = 1
for AP in APList:
    x = int( (-1000*AP + 5472)/10 )
    slice_ = average_template[x,:,:]
    xyz_ = []
    for p in xyz:
        if p[0]-10 < x < p[0]+10:
            xyz_.append(p)
    xyz1_ = []
    for p in xyz1:
        if p[0]-10 < x < p[0]+10:
            xyz1_.append(p)
       
    fig = plt.figure()
    # ax = fig.add_subplot(4, 2, ii) 
    ax = plt.imshow(slice_,cmap='gray',vmin=0,vmax=255,zorder=0)
    if xyz_ != []:
        plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor_PF[1],marker=',',zorder=1)
    if xyz1_ != []:
        plt.scatter(np.asarray(xyz1_)[:,2],np.asarray(xyz1_)[:,1],s=2,c=regionNameColor_MD[1],marker=',',zorder=2)      

    plt.box(on=False)
    plt.xticks(ticks=[])
    plt.yticks(ticks=[])
    plt.title('Bregma {:.2f} mm'.format(AP),fontsize=20)
    ii += 1
    # fig.savefig(dirName+'slice_AP_{:.2f}_mm_2.pdf'.format(AP),format='pdf')
    fig.savefig(dirName+'slice_AP_{:.2f}_mm_2.png'.format(AP))