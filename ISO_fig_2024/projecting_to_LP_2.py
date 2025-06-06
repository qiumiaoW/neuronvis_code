# -*- coding: utf-8 -*-
"""
Created on Thu Sep 12 10:47:17 2024

@author: Xie
"""
# In[0]
import sys,os,inspect,copy
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")
import ProjectionAna as PA
pa_0 = PA.ProjectionAna()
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
import RenderEdges
re = RenderEdges.RenderEdges()
import pandas as pd
import NeuronListID as NLID
nlID = NLID.NeuronListID()
import Flatmap
flatenPara = Flatmap.createSurfaceGraph()
import cv2
import nrrd


thresholdLen = 1000 # in um
ipsi = True
occupyRange = 20 # in um
thresholdNum = 200 # in um
prop_ = 'project'
thresholdCellNum = 5

nrrdContext = nrrd.read('../resource/average_template_10_8bit.nrrd')
average_template = nrrdContext[0]

APList = np.asarray(range(-70,40,2))/10 # in mm

# In[1]
targetRegion = 'LGd'
dirName0 = '../resource/2024_Ana_1/projectingTo{}_20250529/'.format(targetRegion)
if not os.path.exists(dirName0):
    os.mkdir(dirName0)

sourceRegion_all = [['VISam', 'VISpm'], ['VISp'], ['ACA'], ['RSP'], ['MOs'], ['ORB']]
colorSet = [ [1,0.5,0],[0.7,0.7,0],[0.3,1,1],[0.3,0.3,1],[0.3,1,0.3],[1,0.3,0.3],[1,0.3,1] ]
sourceRegion_name = ['V2M','VISp','ACA','RSP','MOs','ORB']

br2= br.getRegion(targetRegion)
br2.annotation()
regiMask2 = br2.readdata.astype(np.uint8) # left mask only
print('Region(left) mask of:',targetRegion)

# In[2] projecting strength
# flatmapedge=cv2.imread('../resource/flatmapedge2.png',1) # 20 um
# len_mean = []
# len_sem = []
sourceRegion_name_ = []
kk = 0
for sourceRegions in tqdm(sourceRegion_all[:]):
    neuronList_ = []
    for sourceRegion in sourceRegions:
        pa = copy.deepcopy(pa_0)
        regionNameColor_s = pa.setSourceRegion(sourceRegion,color = [(1, 0, 1)])
        regionNameColor_t = pa.setTargetRegion(targetRegion,color = [(0, 1, 0)])
        neuronList__ = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)
        print(sourceRegion,len(neuronList__))
        neuronList_.extend(neuronList__)
    
    if len(neuronList_) > thresholdCellNum:   
        sourceRegion_name_.append(sourceRegion_name[kk])     
        somaP,_ = pa.getSomaPosition(neuronList=neuronList_)
        # pa.p2d(somaP)
        # position = pa.pointOut20
        # flattened_position=[]
        # for p in position:
        #     flattened_position.append(Flatmap.map2Flatmap(flatenPara,np.array(p)*2,findNearest=True))
        
        # for p in flattened_position[:]:
        #     if p:
        #         cv2.circle(flatmapedge, (int(p[0]), int(p[1])),5,np.array(colorSet[kk])*255,-1)

        # ipsi,contra = pa.getArborLength()
        # df = pd.DataFrame()
        # df['len'] = ipsi
        # df.set_index(pd.Index(nlID.list2ID(neuronList_)),
        #               inplace=True, drop=True)   
        # len_mean.append(df.mean(axis=0))
        # len_sem.append(df.sem(axis=0))
        # df.to_csv(dirName0+sourceRegion_name[kk]+'2'+targetRegion+'_len.csv') 

        dirName = dirName0+sourceRegion_name[kk]+'_2_'+targetRegion+'_'+str(len(neuronList_))+'neurons/'
        if not os.path.exists(dirName):
            os.mkdir(dirName)

        regiMask1 = np.zeros(regiMask2.shape)
        for sourceRegion in sourceRegions:
            br1= br.getRegion(sourceRegion)
            br1.annotation()
            regiMask1_ = br1.readdata.astype(np.uint8) # left mask only
            print('Region(left) mask of:',sourceRegion)
            regiMask1 += regiMask1_
        regiMask1 = regiMask1.astype(np.uint8)

        endP = pa.getEndPosition(neuronList=neuronList_)
        xyzS = []
        for p in somaP:
            xyzS.append(list(np.asarray(p.xyz)/10))
        
        xyzE = []
        for points in endP:
            for p in points:
                xyzE.append(list(np.asarray(p.xyz)/10))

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
            fig.savefig(dirName+sourceRegion_name[kk]+'2'+targetRegion+'_slice_AP_{:.2f}_mm_2.pdf'.format(AP))
            fig.savefig(dirName+sourceRegion_name[kk]+'2'+targetRegion+'_slice_AP_{:.2f}_mm_2.png'.format(AP))
            
        plt.close('all')  
    kk += 1

# fig1 = plt.figure()
# plt.imshow(flatmapedge)
# plt.box(on=False)
# plt.xticks(ticks=[])
# plt.yticks(ticks=[])
# plt.savefig((dirName0+'soma_flatmap.pdf'),format='pdf' )
# plt.show()

# In[3] bar plot
fig1 = plt.figure()
bar_width = 0.7
xtick=np.asarray(range(len(len_mean)))
height_ = [element for array in np.array(len_mean)/1000 for element in array]
err_ = [element for array in np.array(len_sem)/1000 for element in array]
plt.bar(x=xtick,width=bar_width,height=height_,color='b')
plt.errorbar(x=xtick,y=height_,yerr=err_,
             fmt='+',ms=0,ecolor='b',color='b',elinewidth=1,capsize=10,capthick=1)
plt.xticks(xtick, sourceRegion_name_)
plt.ylim(0,10)
plt.ylabel('Mean projecting length (mm)')
plt.savefig(dirName0+'barPlot_axonLength.pdf',format='pdf')
plt.show()

# %%
