# -*- coding: utf-8 -*-
"""
Created on Fri Jun 24 17:34:26 2022

@author: Xie
"""
import sys
import copy
import os
sys.path.append(os.getcwd()+"/../neuronVis")
import Visual as nv
import pandas as pd
import IONData as IONData 
import BrainRegion as BR
import nrrd
# xls=pd.ExcelFile("C:/Users/Xie/neuron-vis/figures/"+"neuronList_SS.xlsx")
# df=pd.read_excel(xls)
# neuronList_SS = df.values.tolist()

iondata = IONData.IONData()
# res = iondata.getAnnotation()
# annotation, header = nrrd.read(res[1], index_order='F')
# br = BR.BrainRegion()
# br.praseJson()

# lines = []
# regions = {}
# annotTxt = "../resource/annot.txt"
# with open(annotTxt,"r") as file_to_read:
#     lines = file_to_read.readlines()
# for line in lines:
#     lineTmp = line[:-1].split(":")
#     regions[int(lineTmp[0])] = [lineTmp[1],lineTmp[2]]

# neuronList = iondata.getNeuronListBySomaRegion('SS')
# neuronList_SS = []
# for neuron in neuronList:
#     if neuron['sampleid'] != '000002' and neuron['sampleid'] != 'sample':
#         neuronList_SS.append(neuron)
#         # property_ = iondata.getNeuronPropertyByID(
#         #     neuron['sampleid'], neuron['name'])
#         # print(property_['somaregion'])
# neuronList = iondata.getNeuronListBySomaRegion('VIS')
# neuronList_VIS = []
# for neuron in neuronList:
#     if neuron['sampleid'] != '000002' and neuron['sampleid'] != 'sample':
#         neuronList_VIS.append(neuron)
# neuronList = iondata.getNeuronListBySomaRegion('AUD')
# neuronList_AUD = []
# for neuron in neuronList:
#     if neuron['sampleid'] != '000002' and neuron['sampleid'] != 'sample':
#         neuronList_AUD.append(neuron)
#         # property_ = iondata.getNeuronPropertyByID(
#         #     neuron['sampleid'], neuron['name'])
#         # tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
#         # root = tree.root
#         # rootP = [root.x, root.y, root.z]
#         # somaPoint = [int(i/10) for i in rootP]
#         # # somaPoint = [int(i/10) for i in property_['somapoint']]
#         # regionid = annotation[somaPoint[0],somaPoint[1],somaPoint[2]]
#         # # regionName = regions[int(regionid)][1]
#         # # print(regionName)
#         # # if 'AUD' in regionName:
#         # #     neuronList_AUD.append(neuron)
#         # subbr = br.getRegion(id=regionid)
#         # print(subbr)
#         # if 'AUD' in subbr.name:
#         #     neuronList_AUD.append(neuron)
# neuronList_All = neuronList_SS + neuronList_VIS + neuronList_AUD    
neuronList = iondata.getNeuronListBySomaRegion('MOs')
neuronList_MOs = []
for neuron in neuronList:
    if neuron['sampleid'] != '000002' and neuron['sampleid'] != 'sample':
        neuronList_MOs.append(neuron)   
neuronList = iondata.getNeuronListBySomaRegion('ORB')
neuronList_ORB = []
for neuron in neuronList:
    if neuron['sampleid'] != '000002' and neuron['sampleid'] != 'sample':
        neuronList_ORB.append(neuron) 
# In[1]
# dirName = "../resource/SS_VIS_AUD_soma"
# if not os.path.exists(dirName):
#     os.mkdir(dirName)
neuronvis = nv.neuronVis()
neuronvis.addRegion('CP',[0.5,1.0,0.5])
neuronvis.addRegion('PAL',[1.0,0.5,0.5])
# neuronvis.addRegion('AUD',[0.5,0.5,1.0])
# neuronvis.addNeuronByList(neuronList_All)
# neuronvis.render.setPointSize(10)
neuronvis.render.setLineWidth(0)
# neuronvis.render.setView('ventral')
# neuronvis.render.setLookAt(eye=(0,0,-20000),center=(0,0,0),up=(-1,0,0)) # left
# neuronvis.render.setLookAt(eye=(0,0,20000),center=(0,0,0),up=(-1,0,0)) # right
# neuronvis.render.setLookAt(eye=(-20000,0,0),center=(0,0,0),up=(0,-1,0)) # anterior
# neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior

# neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
# neuronvis.render.runContinue() 
# neuronvis.render.savepng((dirName+'/'+'neuronList_All_dorsal.png'))

# neuronvis.render.setLookAt(eye=(0,0,-20000),center=(0,0,0),up=(-1,0,0)) # left
# neuronvis.render.runContinue() 
# neuronvis.render.savepng((dirName+'/'+'neuronList_All_left.png'))

# neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
# neuronvis.render.runContinue() 
# neuronvis.render.savepng((dirName+'/'+'neuronList_All_posterior.png'))

neuronvis.render.setLookAt()
neuronvis.render.run()
# neuronvis.render.savepng((dirName+'/'+'neuronList_All.png'))
neuronvis.render.closeWindow()

# In[2]
dirName = "../resource/SS_VIS_AUD_neuronInSS"
if not os.path.exists(dirName):
    os.mkdir(dirName)
ii = 0
neuronvis = nv.neuronVis()
for neuron in neuronList_SS:
    neuronvis.addRegion('SS',[0.5,1.0,0.5])
    neuronvis.addNeuronByID(neuron['sampleid'], neuron['name'],color=[0.0,1.0,1.0])
    neuronvis.render.setLineWidth(1)
    
    neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
    # neuronvis.render.runContinue() 
    neuronvis.render.savepng((dirName+'/'+'neuronSS_{:0>4d}_dorsal.png').format(ii))
    
    neuronvis.render.setLookAt(eye=(0,0,-20000),center=(0,0,0),up=(-1,0,0)) # left
    # neuronvis.render.runContinue() 
    neuronvis.render.savepng((dirName+'/'+'neuronSS_{:0>4d}_left.png').format(ii))
    
    neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
    # neuronvis.render.runContinue() 
    neuronvis.render.savepng((dirName+'/'+'neuronSS_{:0>4d}_posterior.png').format(ii))
    
    # neuronvis.render.run()
    # neuronvis.render.closeWindow()
    neuronvis.clear()
    
    ii += 1
neuronvis.render.closeWindow()
# In[3]
dirName = "../resource/SS_VIS_AUD_neuronInVIS"
if not os.path.exists(dirName):
    os.mkdir(dirName)
ii = 0
neuronvis = nv.neuronVis()
for neuron in neuronList_VIS:
    neuronvis.addRegion('VIS',[1.0,0.5,0.5])
    neuronvis.addNeuronByID(neuron['sampleid'], neuron['name'],color=[1.0,1.0,0.0])
    neuronvis.render.setLineWidth(1)
    
    neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
    # neuronvis.render.runContinue() 
    neuronvis.render.savepng((dirName+'/'+'neuronVIS_{:0>4d}_dorsal.png').format(ii))
    
    neuronvis.render.setLookAt(eye=(0,0,-20000),center=(0,0,0),up=(-1,0,0)) # left
    # neuronvis.render.runContinue() 
    neuronvis.render.savepng((dirName+'/'+'neuronVIS_{:0>4d}_left.png').format(ii))
    
    neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
    # neuronvis.render.runContinue() 
    neuronvis.render.savepng((dirName+'/'+'neuronVIS_{:0>4d}_posterior.png').format(ii))
    
    # neuronvis.render.closeWindow()
    neuronvis.clear()
    
    ii += 1
neuronvis.render.closeWindow()
# In[4]
dirName = "../resource/SS_VIS_AUD_neuronInAUD"
if not os.path.exists(dirName):
    os.mkdir(dirName)
ii = 0
neuronvis = nv.neuronVis()
for neuron in neuronList_AUD:
    neuronvis.addRegion('AUD',[0.5,0.5,1.0])
    neuronvis.addNeuronByID(neuron['sampleid'], neuron['name'],color=[1.0,0.0,1.0])
    neuronvis.render.setLineWidth(1)
    
    neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
    # neuronvis.render.runContinue() 
    neuronvis.render.savepng((dirName+'/'+'neuronAUD_{:0>4d}_dorsal.png').format(ii))
    
    neuronvis.render.setLookAt(eye=(0,0,-20000),center=(0,0,0),up=(-1,0,0)) # left
    # neuronvis.render.runContinue() 
    neuronvis.render.savepng((dirName+'/'+'neuronAUD_{:0>4d}_left.png').format(ii))
    
    neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
    # neuronvis.render.runContinue() 
    neuronvis.render.savepng((dirName+'/'+'neuronAUD_{:0>4d}_posterior.png').format(ii))
    
    # neuronvis.render.closeWindow()
    neuronvis.clear()
    
    ii += 1
neuronvis.render.closeWindow()

# In[5]
dirName = "../resource/neuronInMOs"
if not os.path.exists(dirName):
    os.mkdir(dirName)
ii = 0
neuronvis = nv.neuronVis()
for neuron in neuronList_MOs[0:100]:
    neuronvis.addRegion('MOs',[1.0,0.5,0.5])
    neuronvis.addNeuronByID(neuron['sampleid'], neuron['name'],color=[1.0,0.0,1.0])
    neuronvis.render.setLineWidth(1)
    
    neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
    # neuronvis.render.runContinue() 
    neuronvis.render.savepng((dirName+'/'+'neuronMOs_{:0>4d}_dorsal.png').format(ii))
    
    neuronvis.render.setLookAt(eye=(0,0,-20000),center=(0,0,0),up=(-1,0,0)) # left
    # neuronvis.render.runContinue() 
    neuronvis.render.savepng((dirName+'/'+'neuronMOs_{:0>4d}_left.png').format(ii))
    
    neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
    # neuronvis.render.runContinue() 
    neuronvis.render.savepng((dirName+'/'+'neuronMOs_{:0>4d}_posterior.png').format(ii))
    
    # neuronvis.render.closeWindow()
    neuronvis.clear()
    
    ii += 1
neuronvis.render.closeWindow()
##In[6]
dirName = "../resource/neuronInORB"
if not os.path.exists(dirName):
    os.mkdir(dirName)
ii = 0
neuronvis = nv.neuronVis()
for neuron in neuronList_ORB[0:100]:
    neuronvis.addRegion('ORB',[0.5,1.0,0.5])
    neuronvis.addNeuronByID(neuron['sampleid'], neuron['name'],color=[0.0,1.0,1.0])
    neuronvis.render.setLineWidth(1)
    
    neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
    # neuronvis.render.runContinue() 
    neuronvis.render.savepng((dirName+'/'+'neuronORB_{:0>4d}_dorsal.png').format(ii))
    
    neuronvis.render.setLookAt(eye=(0,0,-20000),center=(0,0,0),up=(-1,0,0)) # left
    # neuronvis.render.runContinue() 
    neuronvis.render.savepng((dirName+'/'+'neuronORB_{:0>4d}_left.png').format(ii))
    
    neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
    # neuronvis.render.runContinue() 
    neuronvis.render.savepng((dirName+'/'+'neuronORB_{:0>4d}_posterior.png').format(ii))
    
    # neuronvis.render.closeWindow()
    neuronvis.clear()
    
    ii += 1
neuronvis.render.closeWindow()
