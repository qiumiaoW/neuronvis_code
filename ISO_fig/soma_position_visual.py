# -*- coding: utf-8 -*-
"""
Created on Fri Aug 12 10:20:01 2022

@author: Xie
"""

import sys,copy,os,inspect
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")
import BrainRegion as BR 
import IONData
import nrrd
import Visual as nv
import ProjectionAna as PA
pa0 = PA.ProjectionAna()


# In[0] initialization
pa = copy.deepcopy(pa0)
regionNameColor = ['AUD', [(0,0,1.0)]] # 165 neurons 
# regionNameColor = ['VIS', [(0,1.0,0)]] # 286 neurons
# regionNameColor = ['SS', [(1.0,0,1.0)]] # 1633 neurons
dirName = '../resource/'+regionNameColor[0]+'_somaPosition_20230808/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
    
# In[1] get neuron list           
pa.setSourceRegion(regionNameColor[0],regionNameColor[1])
neuronList_ = pa.getNeuronList(neuronList=[],checkSwc=False,exclude='0')

# In[2] show soma
neuronvis = nv.neuronVis((800,600))
neuronvis.addRegion(regionNameColor[0],regionNameColor[1])
neuronvis.addNeuronByList(neuronList_,mirrorToRight=True,axonHide=True,dendriteHide=True)
neuronvis.render.setBackgroundColor([1,1,1])
neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
neuronvis.render.savepng((dirName+'neuronNum_{:0>4d}_dorsal.png').format(len(neuronList_)))
neuronvis.render.setLookAt(eye=(0,0,20000),center=(0,0,0),up=(-1,0,0)) # right
neuronvis.render.savepng((dirName+'neuronNum_{:0>4d}_right.png').format(len(neuronList_)))
neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
neuronvis.render.savepng((dirName+'neuronNum_{:0>4d}_posterior.png').format(len(neuronList_)))
neuronvis.render.run()
neuronvis.render.savepng((dirName+'neuronNum_{:0>4d}_manual.png').format(len(neuronList_)))
neuronvis.clear() 
neuronvis.render.closeWindow()

# In[3] show single neuron
neuronvis = nv.neuronVis((800,600))
neuronvis.addRegion(regionNameColor[0],regionNameColor[1])
neuronvis.render.setBackgroundColor([1,1,1])
for neuron in neuronList_[20:50]:
    neuronvis.addNeuronByID(neuron['sampleid'],neuron['name'],mirrorToRight=True,\
                                color=[(0,0.7,0)],somaColor=[(0,0,0)],dendriteColor=[(1,0,0)])
    neuronvis.render.setLineWidth(2)
    neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
    neuronvis.render.savepng((dirName+'{}_{}_dorsal.png').format(neuron['sampleid'],neuron['name']))
    neuronvis.render.setLookAt(eye=(0,0,20000),center=(0,0,0),up=(-1,0,0)) # right
    neuronvis.render.savepng((dirName+'{}_{}_right.png').format(neuron['sampleid'],neuron['name']))
    neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
    neuronvis.render.savepng((dirName+'{}_{}_posterior.png').format(neuron['sampleid'],neuron['name']))
    neuronvis.clear(root=False,neurons=True,regions=False)
neuronvis.render.closeWindow()