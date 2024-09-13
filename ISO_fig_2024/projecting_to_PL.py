# -*- coding: utf-8 -*-
"""
Created on Thu Sep 12 10:47:17 2024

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
pa_0 = PA.ProjectionAna()
import nrrd
import numpy as np
from tqdm import tqdm
import BrainRegion as BR 
import RenderEdges
import IONData
re = RenderEdges.RenderEdges()
br = BR.BrainRegion()
br.praseJson()
iondata = IONData.IONData()
import cv2
import matplotlib.pyplot as plt

thresholdLen = 1000 # in um
ipsi = True
occupyRange = 20 # in um
thresholdNum = 5
prop_ = 'terminal'
thresholdCellNum = 5

dirName0 = '../resource/2024_Ana_1/projectingToPL_20240913/'
if not os.path.exists(dirName0):
    os.mkdir(dirName0)

nrrdContext = nrrd.read('../resource/average_template_10_8bit.nrrd')
average_template = nrrdContext[0]

APList = np.asarray(range(-40,50,2))/10 # in mm

# In[0-0]
targetRegion = 'PL'
br2= br.getRegion(targetRegion)
br2.annotation()
regiMask2 = br2.readdata.astype(np.uint8) # left mask only
print('Region(left) mask of:',targetRegion)

sourceRegion_all = ['VISam', 'VISpm', 'VISp', 'PTLp', 'ACA', 'MOs', 'ORB']

for sourceRegion in sourceRegion_all:
#     # In[0-1]
    pa = copy.deepcopy(pa_0)
    regionNameColor_s = pa.setSourceRegion(sourceRegion,color = [(1, 0, 1)])
    regionNameColor_t = pa.setTargetRegion(targetRegion,color = [(0, 1, 0)])
    neuronList_ = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)
    print(sourceRegion,len(neuronList_))
    
#     # In[1-0]
    if len(neuronList_) > thresholdCellNum:
        br1= br.getRegion(sourceRegion)
        br1.annotation()
        regiMask1 = br1.readdata.astype(np.uint8) # left mask only
        print('Region(left) mask of:',sourceRegion)
    
        dirName = dirName0+sourceRegion+'2PL/'
        if not os.path.exists(dirName):
            os.mkdir(dirName)
            
        somaP,_ = pa.getSomaPosition(neuronList=neuronList_)
        endP = pa.getEndPosition(neuronList=neuronList_)
        
#         # In[1-0]
        xyzS = []
        for p in somaP:
            xyzS.append(list(np.asarray(p.xyz)/10))
        
        xyzE = []
        for points in endP:
            for p in points:
                xyzE.append(list(np.asarray(p.xyz)/10))
        
        kk = 0
        for AP in APList:
            x = int( (-1000*AP + 5472)/10 )
            slice_ = average_template[x,:,:]
            regiMask_ = regiMask1[x,:,:]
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
                        
            regiMask_ = regiMask2[x,:,:]
            # regiMask_ = regiMask.sum(1).astype(np.uint8)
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
            if edgeP != []:
                fig = plt.figure()
                ax = plt.imshow(slice_,cmap='gray',vmin=0,vmax=255,zorder=0)
                plt.scatter(edgeP[:,1],edgeP[:,0],s=0.01,c=[(1,1,1)],zorder=2)
            else:
                continue
            
            xyz_ = []
            for p in xyzE:
                if p[0]-10 < x < p[0]+10:
                    # if p[2] < 570:
                    p[2] = 1140 - p[2]
                    xyz_.append(p)
                   
            if xyz_ != []:
                plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor_t[1],marker=',',zorder=1)
                
            xyz_ = []
            for p in xyzS:
                if p[0]-10 < x < p[0]+10:
                    if p[2] > 570:
                        p[2] = 1140 - p[2]
                    xyz_.append(p)
                   
            if xyz_ != []:
                plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor_s[1],marker=',',zorder=1)
            #     plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=[1,1,0],marker=',',zorder=1)
            plt.box(on=False)
            plt.xticks(ticks=[])
            plt.yticks(ticks=[])
            plt.title('Bregma {:.2f} mm'.format(AP),fontsize=20)
            kk += 1
            fig.savefig(dirName+regionNameColor_s[0]+'2PL_slice_AP_{:.2f}_mm_2.pdf'.format(AP))
            fig.savefig(dirName+regionNameColor_s[0]+'2PL_slice_AP_{:.2f}_mm_2.png'.format(AP))
            
        plt.close('all')




