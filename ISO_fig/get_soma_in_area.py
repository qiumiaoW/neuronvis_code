# -*- coding: utf-8 -*-
"""
Created on Fri Aug 19 13:00:16 2022

@author: Xie
"""

import sys,copy,os,inspect
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")

import IONData

# In[0] initialization
regionNameColor = ['MOs', [1.0,0.5,1.0]]
regionNameTargret = ['CP', [0.5,1.0,0.5]]
endColor = 'g'
dirName = '../resource/'+regionNameColor[0]+'_2_'+regionNameTargret[0]+'/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
B1 = 1; B2 = 1.7; L1 = -1.2; L2 = 1.2; # in mm, from bregma
# x1 = int((-1000*float(B1)+5472)/10) # in 10 um
# x2 = int((-1000*float(B2)+5472)/10)
# z1 = int((float(L1)*1000+5700)/10)
# z2 = int((float(L2)*1000+5700)/10)
x1 = (-1000*float(B1)+5472) # in um
x2 = (-1000*float(B2)+5472)
z1 = (float(L1)*1000+5700)
z2 = (float(L2)*1000+5700)

# In[1] get neuron list     
iondata = IONData.IONData()      
neuronList_ = iondata.getExactNeuronListBySomaRegion(regionNameColor[0])    

# In[2] get neuron list in the area
neuronList__ = []
for neuron in neuronList_:
    property_ = iondata.getNeuronPropertyByID(
        neuron['sampleid'], neuron['name'])     
    rootxyz = property_['somapoint']
    if x2<rootxyz[0]<x1 and z1<rootxyz[2]<z2:
        neuronList__.append(neuron)