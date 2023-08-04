# -*- coding: utf-8 -*-
"""
Created on Tue Aug  1 10:41:20 2023

@author: pc
"""

import sys,copy,os,inspect
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")

import Visual as nv
import ProjectionAna as PA
pa_0 = PA.ProjectionAna()


# In[0] initialization
pa = copy.deepcopy(pa_0)
regionNameColor_s0 = pa.setSourceRegion('AUD',[0.5,0.5,1])
regionNameColor_t0 = pa.setTargetRegion('CBX',[1,0.5,0.5])
neuronList_ = pa.getNeuronList(neuronList=[],checkSwc=False,side='bilateral',thresholdNum=10,prop_='terminal')

# In[0-1]
dirName = '../resource/checkNeuron_'+regionNameColor_s0[0]+'_2_'+regionNameColor_t0[0]+'/'
if not os.path.exists(dirName):
    os.mkdir(dirName)

# In[1] show neuron
neuronvis = nv.neuronVis((800,600))
neuronvis.addRegion(regionNameColor_s0[0],regionNameColor_s0[1])
neuronvis.addRegion(regionNameColor_t0[0],regionNameColor_t0[1])
neuronvis.addNeuronByList(neuronList_,mirrorToRight=True,
                          somaColor=regionNameColor_s0[1],dendriteHide=True)
neuronvis.render.setLineWidth(2)
neuronvis.render.setBackgroundColor([1,1,1])
neuronvis.render.run()
neuronvis.render.savepng(dirName+'showCase.png')
neuronvis.render.closeWindow()