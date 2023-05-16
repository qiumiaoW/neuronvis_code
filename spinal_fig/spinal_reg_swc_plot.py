# -*- coding: utf-8 -*-
"""
Created on Wed May 10 15:51:33 2023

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
import pickle
import RenderEdges
from SwcLoader import NeuronTree
import trimesh
import NeuronProcess 
from skimage import io


re = RenderEdges.RenderEdges()
iondata = IONData.IONData()
br = BR.BrainRegion()
br.praseJson()
# In[0] load neuron list and cluster ID
dirName = '../resource/spinal_reg_swc_total_20230511/'
if not os.path.exists(dirName):
    os.mkdir(dirName) 
# In[0_1] 
f = "../spinal_fig/left_neuronlist.pckl"
with open(f,'rb') as nf:
    neuronList_ID_left_ = pickle.load(nf)

f = "../spinal_fig/contr_list.pckl"
with open(f,'rb') as nf:
    neuronList_ID_contra_ = pickle.load(nf)
f = "../spinal_fig/ipsi_list.pckl"
with open(f,'rb') as nf:
    neuronList_ID_ipsi_ = pickle.load(nf)
f = "../spinal_fig/bi_list.pckl"
with open(f,'rb') as nf:
    neuronList_ID_bi_ = pickle.load(nf)

# In[0_2] 
if 'n_' in globals():
    del n_
# neuronColor = [1,0.5,1]
# somaColor = [0.5,0,0.5]
# resultName = 'contra'
# neuronList_ID = neuronList_ID_contra_
neuronColor = [0.5,1,0.5]
somaColor = [0,0.5,0]
resultName = 'ipsi'
neuronList_ID = neuronList_ID_ipsi_
# neuronColor = [0.5,0.5,1]
# somaColor = [0,0,0.5]
# resultName = 'bi'
# neuronList_ID = neuronList_ID_bi_

neuronList_right = []
neuronList_ID_right= []
neuronList_left = []
neuronList_ID_left= []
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

# In[1] Show main branch in obj
regionName = 'white_matter'
regionColor = [0.5, 0.5, 0.5]
regionFileName='../resource/spinal_reg_swc_total/obj_new/'+regionName+'.obj'
# mesh = trimesh.load(regionFileName)
# mesh1 = trimesh.Trimesh(vertices=mesh.vertices*10,faces=mesh.faces)
# mesh1.export(regionFileName[:-4]+'_1um.obj') # 1 um

# In[1-1]
"""
C1-C2: 490-790
C2-C3: 790-1330
C3-C4: 1330-1590
C4-C5: 1590-2190
C5-C6: 2190-2790
C6-C7: 2790-3190
"""
maxDepthRatio = 0.8 # (0:1)
maxLengthRatio = 0.5
dist =20000
neuronvis = nv.neuronVis((1200,900))
neuronvis.addRegion(name=None,color=regionColor,regionFileName='../resource/spinal_reg_swc_total/obj_new/'+regionName+'_1um.obj')
# x_ = []; y_ = []; n_ = []
# df = pd.DataFrame()
# df['x'] = x_
# df['y'] = y_
# df['n'] = n_
# df = df.sort_values(by='x',ascending=False)
# n__ = list(df['n'])
# for neuron in tqdm(n__[:]):
for neuron in tqdm(neuronList_right[:]):
    # neuron = {'sampleid':'211189','name':'001.swc'}
    filename = '../resource/spinal_reg_swc_total/'+neuron['sampleid']+'/swc_allen_space/'+neuron['name']
    if not os.path.exists(filename):
        filename = '../resource/spinal_reg_swc_total/'+neuron['sampleid']+'/swc_allen_space/'+neuron['sampleid']+'-'+neuron['name'][:-4]+'-merge.swc'
        if not os.path.exists(filename):
            print(neuron['sampleid']+neuron['name'])
            continue
    neuronT = NeuronTree()
    neuronT.readFile(filename)
    if neuronT.root.z > 1330:        
        NeuronProcess.CalculateBranchMaxDepth(neuronT)
        # deapthThres = neuronT.rootAxonEdge.maxDepth*maxDepthRatio
        # deapthThres = 4 # other branch including 4 3,2,1,0
        deapthThres = min([100,neuronT.rootAxonEdge.maxDepth*maxDepthRatio])
        mainbranch=[]
        otherBranch = []
        # if neuronT.rootAxonEdge is None:
        #     continue
        for edge in neuronT.edges:
            if edge.maxDepth>deapthThres or edge.maxLength>neuronT.rootAxonEdge.maxLength*maxLengthRatio:
                edge.order=0
                mainbranch.append(edge)
            else:
                otherBranch.append(edge)
        newneuron=NeuronTree()
        if len(mainbranch):
            newneuron.edges= mainbranch
            newneuron.rootAxonEdge = neuronT.rootAxonEdge
            newneuron.root=neuronT.root
            newneuron.dendriteHide=True
            neuronvis.addNeuronTree(newneuron,name='name',color=neuronColor,somaColor=somaColor,mirrorToRight=False,dendriteHide=True)
        # neuronvis.addNeuronTree(neuronT,name='name',color=[0.5,0.5,0.5],somaColor=somaColor,mirrorToRight=False,dendriteHide=True)
        # x_.append(neuronT.root.x)
        # y_.append(neuronT.root.y)
        # n_.append(neuron)
neuronvis.render.setLineWidth(2)
neuronvis.render.setBackgroundColor([1,1,1])
neuronvis.clear(root=True,neurons=False,regions=False)
# neuronvis.render.setLookAt(eye=(0,-1*4000,0),center=(-800,0,-3000),up=(-1,0,0)) # dorsal
# neuronvis.render.savepng(dirName+resultName+'_dorsal_median12neurons.png')
neuronvis.render.setLookAt(eye=(dist,0,0),center=(-10000,3000,-9000),up=(0,-1,0)) # right
neuronvis.render.run()
neuronvis.render.savepng(dirName+resultName+'_left.png')
neuronvis.render.closeWindow()

# In[2] Show points in spinal section
dirName = '../resource/spinal_reg_swc_total_20230511/'+resultName+'_section/'
if not os.path.exists(dirName):
    os.mkdir(dirName) 
sectionPath = '../resource/spinal_reg_swc_total/spinal_template_1um/'
sectionZ = list(range(100,1330,100))
outSideValue = 0
# In[2-1] 
for z in tqdm(sectionZ[:]):
    points = []
    sectionFile = sectionPath+'211188_{}'.format(11040+z)+'.tif'
    section = io.imread(sectionFile,as_gray=True)
    section[section==255] = outSideValue
    fig = plt.figure()
    ax1 = fig.add_subplot(111)
    ax = plt.imshow(section,cmap='gray',vmin=0,vmax=255,zorder=0)
    append_ = False
    if 'n_' not in globals():
        n_ = []
        append_ = True
    if n_:
        nList_ = n_
    else:
        nList_ = neuronList_right            
    for neuron in tqdm(nList_[:]):
        filename = '../resource/spinal_reg_swc_total/'+neuron['sampleid']+'/swc_allen_space/'+neuron['name']
        if not os.path.exists(filename):
            filename = '../resource/spinal_reg_swc_total/'+neuron['sampleid']+'/swc_allen_space/'+neuron['sampleid']+'-'+neuron['name'][:-4]+'-merge.swc'
            if not os.path.exists(filename):
                print(neuron['sampleid']+neuron['name'])
                continue
        neuronT = NeuronTree()
        neuronT.readFile(filename)
        if neuronT.root.z > 1330:
            NeuronProcess.CalculateBranchMaxDepth(neuronT)
            # deapthThres = neuronT.rootAxonEdge.maxDepth*maxDepthRatio
            # deapthThres = 4 # other branch including 4 3,2,1,0
            deapthThres = min([100,neuronT.rootAxonEdge.maxDepth*maxDepthRatio])
            mainbranch=[]
            otherBranch = []
            # if neuronT.rootAxonEdge is None:
            #     continue
            for edge in neuronT.edges:
                if edge.maxDepth>deapthThres or edge.maxLength>neuronT.rootAxonEdge.maxLength*maxLengthRatio:
                    edge.order=0
                    mainbranch.append(edge)
                else:
                    otherBranch.append(edge)
            newneuron=NeuronTree()
            if len(mainbranch):
                newneuron.edges= mainbranch
                newneuron.rootAxonEdge = neuronT.rootAxonEdge
                newneuron.root=neuronT.root
                newneuron.dendriteHide=True
            if append_:
                n_.append(neuron)
            for edge in mainbranch:
                for p in edge.data:
                    if int(p.z/2) == z/2 and section[int(p.y),int(p.x)] != outSideValue:
                        points.append(p.xyz)
    if points:
        arr_ = np.asarray(points)
        plt.scatter(arr_[:,0],arr_[:,1],s=0.5,c=neuronColor,zorder=2)
    ax1.invert_xaxis()
    plt.title('{} mm'.format(z/1000))
    plt.savefig(dirName+resultName+'_{:0>4d}um.pdf'.format(z),format='pdf')
    plt.savefig(dirName+resultName+'_{:0>4d}um.png'.format(z))
