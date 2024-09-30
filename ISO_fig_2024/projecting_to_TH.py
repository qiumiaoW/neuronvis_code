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
import Scene
import Visual as nv
import NeuronProcess 
import RenderEdges
re = RenderEdges.RenderEdges()
import pickle


thresholdLen = 1000 # in um
ipsi = True
occupyRange = 20 # in um
thresholdNum = 5
prop_ = 'terminal'
thresholdCellNum = 5

nrrdContext = nrrd.read('../resource/average_template_10_8bit.nrrd')
average_template = nrrdContext[0]

APList = np.asarray(range(-40,50,2))/10 # in mm

# In[0-0]
targetRegion = 'TH'
subRegion_all = [ 'CL',     'LP',   'LD',   'PO',   'Eth',   'PF' ]
colors =        [ (1,0.5,0),(1,0,0),(0,0,1),(1,0,1),(1,1,0),(0,1,1) ]
###########          棕        红      蓝     杨红     黄      青    


dirName0 = '../resource/2024_Ana_1/projectingTo{}_20240929/'.format(targetRegion)
if not os.path.exists(dirName0):
    os.mkdir(dirName0)
    
br2= br.getRegion(targetRegion)
br2.annotation()
regiMask2 = br2.readdata.astype(np.uint8) # left mask only
print('Region(left) mask of:',targetRegion)

regiMask2_all = []
for reg_ in subRegion_all:
    br2= br.getRegion(reg_)
    br2.annotation()
    regiMask2_all.append( br2.readdata.astype(np.uint8) ) # left mask only
    print('Region(left) mask of:',reg_)

sourceRegion_all = ['VISam', 'VISpm', 'VISp', 'PTLp', 'ACA', 'MOs', 'ORB']
colorSet = [ [1,0.5,0],[0.7,0.7,0],[0.3,1,1],[0.3,0.3,1],[0.3,1,0.3],[1,0.3,0.3],[1,0.3,1] ]

# In[0-0]
kk = 0
for sourceRegion in sourceRegion_all[kk:]:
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
    
        dirName = dirName0+sourceRegion+'_2_'+targetRegion+'_'+str(len(neuronList_))+'/'
        if not os.path.exists(dirName):
            os.mkdir(dirName)
        
        scenelist=[]
        ii = 0
        jj = 0
        for file_ in neuronList_:
            dic={}
            dic['sampleid']=file_['sampleid']
            dic['name']=file_['name']
            dic['mirror']=0
            scenelist.append(dic)
            if ii >= 49:
                neuronarray = np.array(scenelist)
                Scene.createScene(neuronarray, dirName+'nList_{}.nv'.format(jj))
                scenelist=[]
                ii = -1
                jj += 1
            ii += 1
        neuronarray = np.array(scenelist)
        Scene.createScene(neuronarray, dirName+'nList_{}.nv'.format(jj))
        
        with open((dirName+'neuronList_.pkl'), 'wb') as result_file:
            pickle.dump(neuronList_,result_file)
        
        re1 = copy.deepcopy(re)
        re1.setRegion(regionName=targetRegion,regionColor=[0.5,0.5,0.5])
        re1.getRegionMask()
        ii = 0
        pngName = sourceRegion+'_2_'+targetRegion+'_'+str(len(neuronList_))+'neurons'
        for neuron in tqdm(neuronList_):
            # pngName = neuronList_ID[ii]
            tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
            edges = re1.tree2edges(tree,side='right',mirrorSomaTo='right')
            if edges:   
                re1.buildTree(edges,somaHide=True)
                if ii == 0:
                    neuronvis = re1.renderTree(lineWidth=1,color=colorSet[kk],somaColor=[1,1,1],
                                           backgroundColor=[1,1,1],clearRoot=True,axis_=False,neuronvis=[])
                else:
                    neuronvis = re1.renderTree(lineWidth=1,color=colorSet[kk],somaColor=[1,1,1],
                                           backgroundColor=[1,1,1],clearRoot=True,axis_=False,neuronvis=neuronvis)
                # re1.render3D()
                # re1.save3View(dirName, pngName)
                # neuronvis.render.closeWindow()
            ii += 1
        neuronvis.render.setClip(enable=True,clipplane=[0,0,1,-5700.0])
        re1.save3View(dirName,pngName)
        neuronvis.render.closeWindow()
        
        # dirName1 = dirName+'all_neurons/'
        # if not os.path.exists(dirName1):
        #     os.mkdir(dirName1)        
        # dist = 15000
        # regionList = []
        # regionList.extend([targetRegion])
        # colormap = [regionNameColor_t[1]]
        # re0 = copy.deepcopy(re)
        # re0.setRegion(regionList[0],colormap[0])
        # _ = re0.getRegionMask(dilateRadius=[])
        # re_all = [re0]
        # neuronvis = nv.neuronVis((800,600))
        # neuronvis.addRegion(targetRegion,[(1,1,1)])
        # neuronvis.addRegion(sourceRegion,[(0.5,0.5,0.5)])
        # for n in neuronList_:
        #     tree = iondata.getNeuronTreeByID(n['sampleid'], n['name'])
        #     newNeuron1 = NeuronProcess.UpSampleFromNeuronTree(tree,space=5)
        #     for ii in range(len(regionList)-1,-1,-1):
        #         re_ = re_all[ii]
        #         edges = re_.tree2edges(newNeuron1)
        #         clip_ = []
        #         if edges:   
        #             re_.buildTree(edges,somaHide=True)
        #             neuronvis = re_.renderTree(lineWidth=3,color=colorSet[kk],somaColor=[1,1,1],
        #                                             backgroundColor=[1,1,1],clearRoot=False,axis_=False,
        #                                             neuronvis=neuronvis,clip=clip_)
            
        #     neuronvis.addNeuronByID(n['sampleid'], n['name'],somaColor=regionNameColor_s[1]
        #                             ,axonColor=[0,0,0],somaHide=False,mirrorToRight=True
        #                             ,axonHide=False,dendriteHide=True)
        #     pngN = n['sampleid'] + '-' + n['name']+'.png'
        #     re_.save3View(dirName1, pngName=pngN, dist=dist, neuronvis=neuronvis)
        #     neuronvis.clear(root=False,neurons=True,regions=False)
        # neuronvis.render.closeWindow()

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
                                
                mm = 0
                for regiMask2_ in regiMask2_all:
                    edgeP = []
                    regiMask_ = regiMask2_[x,:,:]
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
                    if edgeP != []:
                        plt.scatter(edgeP[:,1],edgeP[:,0],s=0.01,c=[colors[mm]],zorder=3+mm)
                    mm += 1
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
            fig.savefig(dirName+regionNameColor_s[0]+'2'+targetRegion+'_slice_AP_{:.2f}_mm_2.pdf'.format(AP))
            fig.savefig(dirName+regionNameColor_s[0]+'2'+targetRegion+'_slice_AP_{:.2f}_mm_2.png'.format(AP))
            
        plt.close('all')
    kk += 1




