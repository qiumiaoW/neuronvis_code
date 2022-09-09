# -*- coding: utf-8 -*-
"""
Created on Tue Aug 23 13:55:07 2022

@author: Xie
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
from scipy.stats.stats import pearsonr
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from scipy.cluster import hierarchy
import Visual as nv
import json


pa = PA.ProjectionAna()

layer = [120, 400, 570, 850, 1200] # in micron, SS results employing ../neuronVis/LayerThickness.py
layerName = ['L1','L2/3','L4','L5','L6']
# regionNameColor = ['SS',[0,0,1]]
regionNameColor_s = pa.setSourceRegion('SS',color = [0, 1, 0])
regionNameColor_t = pa.setTargetRegion('RT',color = [1, 0, 1])
# In[0]
neuronList = pa.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=0)

# In[0-1]
# dirName = '../resource/SS_2_VIS/'
dirName = '../resource/'+regionNameColor_s[0]+'_2_'+regionNameColor_t[0]+'/'
if not os.path.exists(dirName):
    os.mkdir(dirName)

# In[5] show neuron
neuronvis = nv.neuronVis((800,600))
# ii = 0
# for neuron in neuronList:    
#     neuronvis.addNeuronByID(neuron['sampleid'], neuron['name'],mirrorToRight=True,
#                             somaColor=[1,1,1],axonColor=[1,1,0],dendriteHide=True)
#     neuronvis.addRegion(regionNameColor_s[0],regionNameColor_s[1])
#     neuronvis.addRegion(regionNameColor_t[0],regionNameColor_t[1])
#     neuronvis.render.setLineWidth(1)
#     neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
#     neuronvis.render.savepng((dirName+'neuron_{:0>3d}_dorsal.png').format(ii))
#     neuronvis.render.setLookAt(eye=(0,0,20000),center=(0,0,0),up=(-1,0,0)) # right
#     neuronvis.render.savepng((dirName+'neuron_{:0>3d}_right.png').format(ii))
#     neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
#     neuronvis.render.savepng((dirName+'neuron_{:0>3d}_posterior.png').format(ii))
#     neuronvis.clear() 
#     ii += 1
neuronvis.addNeuronByList(neuronList,mirrorToRight=True,somaColor=[1,1,1],dendriteHide=True)
neuronvis.addRegion(regionNameColor_s[0],regionNameColor_s[1])
neuronvis.addRegion(regionNameColor_t[0],regionNameColor_t[1])
neuronvis.render.setLineWidth(1)
neuronvis.render.setBackgroundColor([0,0,0.5])
# neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
# neuronvis.render.savepng((dirName+'neuron_all_dorsal.png'))
neuronvis.render.setLookAt(eye=(0,0,20000),center=(0,0,0),up=(-1,0,0)) # right
neuronvis.render.savepng((dirName+'neuron_all_right_.png'))
# neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
# neuronvis.render.savepng((dirName+'neuron_all_posterior.png'))
neuronvis.clear() 
neuronvis.render.closeWindow()   

