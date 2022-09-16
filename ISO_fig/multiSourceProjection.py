# -*- coding: utf-8 -*-
"""
Created on Thu Sep 15 13:26:39 2022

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
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
import json
import copy
from tqdm import tqdm

threshold_t = 5 # terminal number
threshold_c = 4 # cell number
pa0 = PA.ProjectionAna()
pa1 = copy.deepcopy(pa0)
pa2 = copy.deepcopy(pa0)

regionNameColor_s0 = pa0.setSourceRegion('SS',color=[1, 0, 1])
regionNameColor_s1 = pa1.setSourceRegion('VIS',color=[0, 1, 0])
regionNameColor_s2 = pa2.setSourceRegion('AUD',color=[0, 0, 1])

# In[0]
neuronList0 = pa0.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=0)
neuronList1 = pa1.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=0)
neuronList2 = pa2.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=0)

# In[0-1]
dirName = '../resource/SS_VIS_AUD_projectionAna/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
    
# In[1] get target region
regionTarget0, _ = pa0.getTargetRegion(neuronList=neuronList0,st_level=8,root='root')
regionTarget1, _ = pa1.getTargetRegion(neuronList=neuronList1,st_level=8,root='root')
regionTarget2, _ = pa2.getTargetRegion(neuronList=neuronList2,st_level=8,root='root')

all_list = [regionTarget0, regionTarget1, regionTarget2]
regionIntersection = sorted(set.intersection(*map(set,all_list)))

# In[2]
with open((dirName+'regionIntersection_ipsi.json'), 'r') as f:
    regionIntersection_ipsi = json.load(f)
regionIntersection_ipsi_ = []
for regi in tqdm(regionIntersection_ipsi[:]):
    pa2.setTargetRegion(regi)
    endP = pa2.getEndPosition(neuronList=neuronList2,side='ipsi',thresholdNum=threshold_t)
    if len(endP) <= threshold_c:
        continue
    pa1.setTargetRegion(regi)
    endP = pa1.getEndPosition(neuronList=neuronList1,side='ipsi',thresholdNum=threshold_t)
    if len(endP) <= threshold_c:
        continue
    pa0.setTargetRegion(regi)
    endP = pa0.getEndPosition(neuronList=neuronList0,side='ipsi',thresholdNum=threshold_t)
    if len(endP) <= threshold_c:
        continue
    regionIntersection_ipsi_.append(regi)
print(regionIntersection_ipsi_)

with open((dirName+'regionIntersection_ipsi_least5c.json'), 'w') as f:
    json.dump(regionIntersection_ipsi_, f)
            

    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    