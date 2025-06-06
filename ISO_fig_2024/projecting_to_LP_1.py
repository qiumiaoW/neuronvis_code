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


thresholdLen = 1000 # in um
ipsi = True
occupyRange = 20 # in um
# thresholdNum = 200 # in um
# prop_ = 'project'
thresholdNum = 2 # 
prop_ = 'terminal'
thresholdCellNum = 5

# In[1]
targetRegion = 'LD'
dirName0 = '../resource/2024_Ana_1/projectingTo{}_20250530/'.format(targetRegion)
if not os.path.exists(dirName0):
    os.mkdir(dirName0)

sourceRegion_all = [['VISam', 'VISpm'], ['VISp'], ['ACA'], ['RSP'], ['MOs'], ['ORB']]
colorSet = [ [1,0.5,0],[0.7,0.7,0],[0.3,1,1],[0.3,0.3,1],[0.3,1,0.3],[1,0.3,0.3],[1,0.3,1] ]
sourceRegion_name = ['V2M','VISp','ACA','RSP','MOs','ORB']

# In[2] projecting strength
flatmapedge=cv2.imread('../resource/flatmapedge2.png',1) # 20 um
len_mean = []
len_sem = []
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
        somaP = pa.somaPosition
        pa.p2d(somaP)
        position = pa.pointOut20
        flattened_position=[]
        for p in position:
            flattened_position.append(Flatmap.map2Flatmap(flatenPara,np.array(p)*2,findNearest=True))
        
        for p in flattened_position[:]:
            if p:
                cv2.circle(flatmapedge, (int(p[0]), int(p[1])),5,np.array(colorSet[kk])*255,-1)

        ipsi,contra = pa.getArborLength(prop_=prop_)
        df = pd.DataFrame()
        df['len'] = ipsi
        df.set_index(pd.Index(nlID.list2ID(neuronList_)),
                      inplace=True, drop=True)   
        len_mean.append(df.mean(axis=0))
        len_sem.append(df.sem(axis=0))
        df.to_csv(dirName0+sourceRegion_name[kk]+'2'+targetRegion+'_terminal.csv')     
    kk += 1

fig1 = plt.figure()
plt.imshow(flatmapedge)
plt.xticks(ticks=[])
plt.yticks(ticks=[])
plt.savefig((dirName0+'soma_flatmap.pdf'),format='pdf' )
plt.show()

# In[3] bar plot
fig1 = plt.figure()
bar_width = 0.7
xtick=np.asarray(range(len(len_mean)))
height_ = [element for array in np.array(len_mean) for element in array]
err_ = [element for array in np.array(len_sem) for element in array]
plt.bar(x=xtick,width=bar_width,height=height_,color='b')
plt.errorbar(x=xtick,y=height_,yerr=err_,
             fmt='+',ms=0,ecolor='b',color='b',elinewidth=1,capsize=10,capthick=1)
plt.xticks(xtick, sourceRegion_name_)
# plt.ylim(0,10)
plt.ylabel('Mean number of terminal')
plt.savefig(dirName0+'barPlot_terminal.pdf',format='pdf')
plt.show()

# %%
