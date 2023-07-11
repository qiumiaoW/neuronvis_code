# -*- coding: utf-8 -*-
"""
Created on Fri Jun 16 13:49:16 2023

@author: pc
"""
import sys,os,inspect,copy
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")
from tqdm import tqdm
import IONData
iondata = IONData.IONData()
import RenderEdges
re = RenderEdges.RenderEdges()
import ProjectionAna as PA
pa_0 = PA.ProjectionAna()
import Visual as nv
from tqdm import tqdm


# In[1]
pa = copy.deepcopy(pa_0)
region0 = 'PF'
region1 = 'MOs'
region2 = 'ACA'
region3 = 'CP'
region4 = 'STN'
region5 = 'ACB'
pa.setSourceRegion(region0)
nL_0 = pa.getNeuronList()
# In[1-1]
# pa.setTargetRegion(region4)
nL_4 = pa.getNeuronList()
pa.setTargetRegion(region5)
nL_5 = pa.getNeuronList(neuronList=nL_4)

dirName = '../resource/PF2MOs_and_CP/'
if not os.path.exists(dirName):
    os.mkdir(dirName)

# In[2]    
nL_ = nL_5
neuronvis = nv.neuronVis((1200,900),renderModel=0)
neuronvis.addRegion(region1,[0,0,0])
neuronvis.addRegion(region2,[0,0,0])
neuronvis.addRegion(region3,[0,0,0])
neuronvis.render.setBackgroundColor([1,1,1])

re.regionName = region2
re.regionColor = [0,0,1]
re.getRegionMask()
for neuron in tqdm(nL_):
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    edges = re.tree2edges(tree)
    if edges:   
        re.buildTree(edges,somaHide=True)
        neuronvis = re.renderTree(lineWidth=2,color=[0.7,0,0.7],somaColor=[1,1,1],
                                   backgroundColor=[1,1,1],clearRoot=False,neuronvis=neuronvis,clip=[0,0,1,-5700.0])
re.regionName = region3
re.regionColor = [0,0,1]
re.getRegionMask()
for neuron in tqdm(nL_):
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    edges = re.tree2edges(tree)
    if edges:   
        re.buildTree(edges,somaHide=True)
        neuronvis = re.renderTree(lineWidth=2,color=[0,0.7,0],somaColor=[1,1,1],
                                   backgroundColor=[1,1,1],clearRoot=False,neuronvis=neuronvis,clip=[0,0,1,-5700.0])
    neuronvis.addNeuronByID(neuron['sampleid'], neuron['name'],color=[0,0,0.7],axonColor=[1, 0.8, 1],mirrorToRight=True,dendriteHide=True,axonHide=True)
pngName = '{:>03d}neurons_1'.format(len(nL_))
re.save3View(dirName,pngName,dist=20000,neuronvis=neuronvis)
neuronvis.render.run()
neuronvis.render.savepng(dirName+pngName+'_manual.png')
neuronvis.render.closeWindow()