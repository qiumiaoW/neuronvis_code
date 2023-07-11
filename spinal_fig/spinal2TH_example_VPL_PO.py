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
dirName = '../resource/spinalcord2TH_example_cluster_eachNeuron_20230413/module_1/'
if not os.path.exists(dirName):
    os.mkdir(dirName) 
# In[0_1] 
f = "../spinal_fig/left_neuronlist.pckl"
with open(f,'rb') as nf:
    neuronList_ID_left_ = pickle.load(nf)
f = "../spinal_fig/cluster_eachNeuron_20230413.pckl"
with open(f,'rb') as nf:
    neuronList_ID = pickle.load(nf)['ID']
    
neuronList_right = []
neuronList_ID_right= []
neuronList_left = []
neuronList_ID_left= []
# popID = []
ii = 0
for n in neuronList_ID:
    if n in neuronList_ID_left_:
        neuronid = {}
        neuronid['sampleid'] = n[:6]
        neuronid['name'] = n[6:]
        neuronList_left.append(neuronid)
        neuronList_ID_left.append(n)
    else:
        neuronid = {}
        neuronid['sampleid'] = n[:6]
        neuronid['name'] = n[6:]
        neuronList_right.append(neuronid)
        neuronList_ID_right.append(n)
    ii += 1
    
# neuronList_ID = [i for num,i in enumerate(neuronList_ID) if num not in popID] 
# In[0_2] 
regionName = 'PO'
somaSide_='right'
dataframe = pd.DataFrame()
dataframe['ID'] = neuronList_ID_right
# dataframe['cluster'] = cluster_ID
dataframe['neuron'] =  neuronList_right
# dataframe = dataframe.sort_values(by='cluster',axis=0,ascending=True)
neuronList_ID = list(dataframe['ID'])
# cluster_ID = list(dataframe['cluster'])
neuronList = list(dataframe['neuron'])

pa = copy.deepcopy(pa_0)
prop_ =  'project'
regionColor = [1,0.5,0.5]
side_ = 'contra'#'bilateral'
ipsi = False
thresholdNum = 0
thresholdLen = 1 # in mm
regionNameColor_t = pa.setTargetRegion(regionName=regionName,color=regionColor)
nList = pa.getNeuronList(neuronList=neuronList,checkSwc=False,side=side_,thresholdNum=thresholdNum,prop_=prop_,somaSide=somaSide_)

# # In[1-0] show axon in regionName
re.setRegion(regionName,regionColor)
allBr = re.getRegionMask()
# # In[1-1] 
# ii = 0
# for neuron in tqdm(nList[:]):
#     pngName = neuron['sampleid']+neuron['name']
#     tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
#     if 'right' in somaSide_:
#         edges = re.tree2edges(tree,side='left')
#         clip_ = [0,0,-1,5700.0]
#     else:
#         edges = re.tree2edges(tree,side='right')
#         clip_ = [0,0,1,-5700.0]
#     if edges:   
#         re.buildTree(edges,somaHide=True)
#         neuronvis = re.renderTree(lineWidth=5,color=[0,0,0.5],somaColor=[1,1,1],
#                                    backgroundColor=[1,1,1],clearRoot=True,axis_=False,
#                                    neuronvis=[],clip=clip_)
#         # re.render3D()
#         re.save3View(dirName,pngName,dist=5500)
#         neuronvis.render.closeWindow()
#     ii += 1

# # In[1-2] 
# dirName = '../resource/spinalcord2TH_example_cluster_eachNeuron_20230413/VPL/all/'
ii = 0
for neuron in tqdm(nList[:]):
    # pngName = neuron['sampleid']+neuron['name']
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    if 'right' in somaSide_:
        edges = re.tree2edges(tree,side='left')
        clip_ = [0,0,-1,5700.0]
    else:
        edges = re.tree2edges(tree,side='right')
        clip_ = [0,0,1,-5700.0]
    if edges:   
        re.buildTree(edges,somaHide=True)
        if ii == 0:
            neuronvis = re.renderTree(lineWidth=1,color=[0,0,0.5],somaColor=[1,1,1],
                                       backgroundColor=[1,1,1],clearRoot=True,axis_=False,
                                       neuronvis=[],clip=clip_)
        else:
            neuronvis = re.renderTree(lineWidth=1,color=[0,0,0.5],somaColor=[1,1,1],
                                       backgroundColor=[1,1,1],clearRoot=True,axis_=False,
                                       neuronvis=neuronvis,clip=clip_)
        # re.render3D()
        # re.save3View(dirName, pngName,dist=6000)
        # neuronvis.render.closeWindow()
    ii += 1
for neuron in tqdm(neuronList_left):
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    edges = re.tree2edges(tree,side='left',mirrorSomaTo='right')
    clip_ = [0,0,-1,5700.0]
    neuronvis = re.renderTree(lineWidth=1,color=[0,0,0.5],somaColor=[1,1,1],
                               backgroundColor=[1,1,1],clearRoot=True,axis_=False,
                               neuronvis=neuronvis,clip=clip_)
re.render3D()
re.save3View(dirName, 'all',dist=5500)
neuronvis.render.closeWindow()

# In[1-2] 
dirName = '../resource/spinalcord2TH_example_cluster_eachNeuron_20230413/VPL/'
nList_dense = [{'sampleid':'211192','name':'003.swc'},{'sampleid':'210729','name':'012.swc'},{'sampleid':'211186','name':'004.swc'}]
nList_sparse = [{'sampleid':'210728','name':'006.swc'},{'sampleid':'211193','name':'006.swc'}]
colorSet = [[0,0.5,0],[0,0,1],[1,0,0]]
ii = 0
for neuron in tqdm(nList_dense[:]):
    # pngName = neuron['sampleid']+neuron['name']
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    if 'right' in somaSide_:
        edges = re.tree2edges(tree,side='left')
        clip_ = [0,0,-1,5700.0]
    else:
        edges = re.tree2edges(tree,side='right')
        clip_ = [0,0,1,-5700.0]
    if edges:   
        re.buildTree(edges,somaHide=True)
        if ii == 0:
            neuronvis = re.renderTree(lineWidth=5,color=colorSet[ii],somaColor=[1,1,1],
                                       backgroundColor=[1,1,1],clearRoot=True,axis_=False,
                                       neuronvis=[],clip=clip_)
        else:
            neuronvis = re.renderTree(lineWidth=5,color=colorSet[ii],somaColor=[1,1,1],
                                       backgroundColor=[1,1,1],clearRoot=True,axis_=False,
                                       neuronvis=neuronvis,clip=clip_)
        # re.render3D()
        # re.save3View(dirName, pngName,dist=6000)
        # neuronvis.render.closeWindow()
    ii += 1
re.render3D()
re.save3View(dirName, 'dense',dist=5500)
neuronvis.render.closeWindow()

# In[2] module
dist = 6500
colormap = [[1, 0, 0], [0, 1, 0], [0, 0, 1],[1, 1, 0], [0, 1, 1], [1, 0, 1],
            [0.3, 0, 0], [0, 0.3, 0], [0, 0, 0.3],[0.3, 0.3, 0], [0, 0.3, 0.3], [0.3, 0, 0.3]]
# regionList = ['PIL','VPLpc','SPFp','VPMpc','POL','MGm','PoT']
# regionList = ['Eth','RT','LP','VPM','PO','SGN','VPL','MGv']
regionList = ['SPA','PF','MD','VAL','VM']
neuronvis = nv.neuronVis((800,600))
neuronvis.addRegion('TH',[0.5,0.5,0.5])
for ii in range(len(regionList)):
    neuronvis.addRegion(regionList[ii],colormap[ii])
neuronvis.render.setBackgroundColor([1,1,1])        
neuronvis.clear(root=True,neurons=False,regions=False)
neuronvis.render.setClip(enable=True,clipplane=[0,0,-1,5700.0] )
neuronvis.render.setLookAt(eye=(0,-1*dist,0),center=(0,0,0),up=(-1,0,0)) # dorsal
neuronvis.render.savepng(dirName+'module3_dorsal.png')
# neuronvis.render.run()
neuronvis.render.closeWindow()

# In[3] example neuron in module
dist = 6500
colormap = [[1, 0, 0], [0, 1, 0], [0, 0, 1],[1, 1, 0], [0, 1, 1], [1, 0, 1],
            [0.3, 0, 0], [0, 0, 0], [0, 0.3, 0], [0, 0, 0.3],[0.3, 0.3, 0], [0, 0.3, 0.3], [0.3, 0, 0.3]]
regionList = ['PIL','VPLpc','SPFp','VPMpc','POL','MGm','PoT','TH']
neuron = {'sampleid':'221257','name':'023.swc'}
# regionList = ['Eth','RT','LP','VPM','PO','SGN','VPL','MGv','TH']
# neuron = {'sampleid':'220983','name':'004.swc'}
# regionList = ['SPA','PF','MD','VAL','VM','TH']
# neuron = {'sampleid':'220983','name':'025.swc'}
neuronvis = nv.neuronVis((800,600))
neuronvis.addRegion('TH',[0.5,0.5,0.5])
tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
newNeuron1 = NeuronProcess.UpSampleFromNeuronTree(tree,space=5)
for ii in range(len(regionList[0:])):
    re.setRegion(regionList[ii],colormap[ii])
    re.getRegionMask()
    edges = re.tree2edges(newNeuron1,side='left')
    clip_ = [0,0,-1,5700.0]
    if edges:   
        re.buildTree(edges,somaHide=True)
        neuronvis = re.renderTree(lineWidth=4,color=colormap[ii],somaColor=[1,1,1],
                                       backgroundColor=[1,1,1],clearRoot=True,axis_=False,
                                       neuronvis=neuronvis,clip=clip_)
neuronvis.render.setLookAt(eye=(0,-1*dist,0),center=(0,0,0),up=(-1,0,0)) # dorsal
# neuronvis.render.savepng(dirName+neuron['sampleid']+neuron['name'][:-4]+'_dorsal.png')
neuronvis.render.run()
neuronvis.render.closeWindow()


