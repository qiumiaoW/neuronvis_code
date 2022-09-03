# -*- coding: utf-8 -*-
"""
Created on Fri Aug 12 10:20:01 2022

@author: Xie
"""

import sys,copy,os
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

# In[0] initialization
# regionNameColor = ['AUD', [0.5,0.5,1.0]] # 12 neurons 
# regionNameColor = ['VIS', [0.5,1.0,0.5]] # 97 neurons
regionNameColor = ['SS', [1.0,0.5,1.0]] # 371 neurons
dirName = '../resource/'+regionNameColor[0]+'_somaPosition/'
# if not os.path.exists(dirName):
    # os.mkdir(dirName)
# In[0-1]
br = BR.BrainRegion()
br.praseJson()
iondata = IONData.IONData()
_,FP = iondata.getAnnotation()
annotation, _ = nrrd.read(FP)

def getExactNeuronListBySomaRegion(regionName):
    subRegion0 = br.getRegionList(regionName)
    subRegionID0 = []
    for sub_ in subRegion0:
        subRegionID0.append(sub_[-1])
    
    neuronList = iondata.getNeuronListBySomaRegion(regionName)
    neuronList_ = []
    for neuron in neuronList:
        if neuron['sampleid'] != '000001' and neuron['sampleid'] != '000002':
            property_ = iondata.getNeuronPropertyByID(
                neuron['sampleid'], neuron['name']) # neuron in neuronList:
            rootxyz = property_['somapoint']
            regionID = annotation[int(rootxyz[0]/10),int(rootxyz[1]/10),int(rootxyz[2]/10)]
            if regionID in subRegionID0:
                neuronList_.append(neuron)
    return neuronList_
            
# In[1] get neuron list           
neuronList_ = getExactNeuronListBySomaRegion(regionNameColor[0])    

# In[2] show soma
neuronvis = nv.neuronVis((800,600))
neuronvis.addRegion(regionNameColor[0],regionNameColor[1])
neuronvis.addNeuronByList(neuronList_,mirrorToRight=True,axonHide=True,dendriteHide=True)
neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
neuronvis.render.savepng((dirName+'neuronNum_{:0>4d}_dorsal.png').format(len(neuronList_)))
neuronvis.render.setLookAt(eye=(0,0,-20000),center=(0,0,0),up=(-1,0,0)) # left
neuronvis.render.savepng((dirName+'neuronNum_{:0>4d}_left.png').format(len(neuronList_)))
neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
neuronvis.render.savepng((dirName+'neuronNum_{:0>4d}_posterior.png').format(len(neuronList_)))
neuronvis.render.run()
neuronvis.render.savepng((dirName+'neuronNum_{:0>4d}_manual.png').format(len(neuronList_)))
neuronvis.clear() 
neuronvis.render.closeWindow()

            
            
            
            
            
            
            