# -*- coding: utf-8 -*-
"""
Created on Thu Sep 22 10:24:03 2022

@author: pc
"""
import sys,os,inspect,copy
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
import BrainRegion as BR 
import IONData
from tqdm import tqdm
import Visual as nv
import GeometryAdapter
import ProjectionAna as PA
import seaborn as sns
from scipy.cluster import hierarchy
from matplotlib.patches import Patch
import json
import SwcLoader
import RenderEdges
import NeuronProcess 
import nrrd
from skimage import measure,io
import trimesh
import pickle
import cv2


re = RenderEdges.RenderEdges()
iondata = IONData.IONData()
br = BR.BrainRegion()
br.praseJson()
pa_0 = PA.ProjectionAna()
# AP2x[-1000*float(p['B'])+5472], DV2y[1000*float(p['D'])], ML2z[float(p['L'])*1000+5700]

# In[0] load neuron list and cluster ID
# f = "../spinal_fig/cluster_eachNeuron.csv"
# neuronList_ID = list(pd.read_csv(f)['ID'])
# cluster_ID = list(pd.read_csv(f)['cluster_id'])
dirName = '../resource/spinalcord2TH_example/VPL/'
if not os.path.exists(dirName):
    os.mkdir(dirName) 
    
f = "../spinal_fig/cluster_eachNeuron.pckl"
with open(f,'rb') as nf:
    df = pickle.load(nf)
neuronList_ID = df['ID']
cluster_ID = df['cluster_id']
    
neuronList = []
# popID = []
ii = 0
for n in neuronList_ID:
    neuronid = {}
    neuronid['sampleid'] = n[:6]
    neuronid['name'] = n[6:]
    # if '210728' in neuronid['sampleid']:
    #     popID.append(ii)
    #     ii += 1
    #     continue
    neuronList.append(neuronid)
    ii += 1    
# neuronList_ID = [i for num,i in enumerate(neuronList_ID) if num not in popID] 
pa = copy.deepcopy(pa_0)
prop_ =  'project'
regionName = 'VPL'
regionColor = [1,0.5,0.5]
side = 'contra'#'bilateral'
ipsi = False
somaSide='right'
thresholdNum = 0
thresholdLen = 1 # in mm
regionNameColor_t = pa.setTargetRegion(regionName=regionName,color=regionColor)
nList = pa.getNeuronList(neuronList=neuronList,checkSwc=False,side=side,thresholdNum=thresholdNum,prop_=prop_,somaSide=somaSide)

# In[1-0] show axon in regionName
re.setRegion(regionName,regionColor)
allBr = re.getRegionMask()
# In[1-1] 
ii = 0
for neuron in tqdm(nList[:]):
    pngName = neuron['sampleid']+neuron['name']
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    edges = re.tree2edges(tree,side='bilateral')
    if edges:   
        re.buildTree(edges,somaHide=True)
        neuronvis = re.renderTree(lineWidth=2,color=[0,0.5,0],somaColor=[1,1,1],
                                   backgroundColor=[1,1,1],clearRoot=True,axis_=False,
                                   neuronvis=[],clip=[0,0,-1,5700.0])
        # re.render3D()
        re.save3View(dirName, pngName,dist=6000)
        neuronvis.render.closeWindow()
    ii += 1

# In[1-1] 
ii = 0
for neuron in tqdm(nList[:]):
    # pngName = neuron['sampleid']+neuron['name']
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    edges = re.tree2edges(tree,side='bilateral')
    if edges:   
        re.buildTree(edges,somaHide=True)
        if neuronvis:
            neuronvis = re.renderTree(lineWidth=2,color=[0,0.5,0],somaColor=[1,1,1],
                                       backgroundColor=[1,1,1],clearRoot=True,axis_=False,
                                       neuronvis=neuronvis,clip=[0,0,-1,5700.0])
        else:
            neuronvis = re.renderTree(lineWidth=2,color=[0,0.5,0],somaColor=[1,1,1],
                                       backgroundColor=[1,1,1],clearRoot=True,axis_=False,
                                       neuronvis=[],clip=[0,0,-1,5700.0])
        # re.render3D()
        # re.save3View(dirName, pngName,dist=6000)
        # neuronvis.render.closeWindow()
    ii += 1
re.render3D()
re.save3View(dirName, 'all',dist=6000)
neuronvis.render.closeWindow()





