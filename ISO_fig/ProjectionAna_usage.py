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

pa = PA.ProjectionAna()

pa.setSourceRegion('SSp',color = [1, 0, 1])
pa.setTargetRegion('SSs',color = [0, 1, 0])
neuronList = pa.getNeuronList()

pa.setTargetRegion('VIS',color = [0, 1, 0])
neuronList1 = pa.getNeuronList(neuronList)

pa.setSourceRegion('VIS',color = [1, 0, 1])
pa.setTargetRegion('SSs',color = [0, 1, 0])
neuronList2 = pa.getNeuronList()+neuronList

# In[1]
somaPoint = pa.getSomaPosition(neuronList1)
somaD = pa.getSomaDepth()
endP, endD = pa.getEndDepth()
ipsi,contra = pa.getArborLength()
cenContra = pa.getArborCentroid(ipsi=True)
