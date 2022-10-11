# -*- coding: utf-8 -*-
"""
Created on Wed Jun 29 09:16:21 2022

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
import BrainRegion as BR 
import RegionProcess
import matplotlib.pyplot as plt
import numpy as np
import nrrd
import NeuronProcess
import seaborn as sns


iondata = IONData.IONData()
neuronList = iondata.getNeuronListBySomaRegion('SS')
neuronList_SS = []
for neuron in neuronList:
    if neuron['sampleid'] != '000002' and neuron['sampleid'] != 'sample':
        neuronList_SS.append(neuron)
neuronList = iondata.getNeuronListBySomaRegion('VIS')
neuronList_VIS = []
for neuron in neuronList:
    if neuron['sampleid'] != '000002' and neuron['sampleid'] != 'sample':
        neuronList_VIS.append(neuron)
neuronList = iondata.getNeuronListBySomaRegion('AUD')
neuronList_AUD = []
for neuron in neuronList:
    if neuron['sampleid'] != '000002' and neuron['sampleid'] != 'sample':
        neuronList_AUD.append(neuron)
neuronList_All = neuronList_SS + neuronList_VIS + neuronList_AUD 

# In[1] get intersection face
br = BR.BrainRegion()
br.praseJson()
br1= br.getRegion('CP')
br2= br.getRegion('PAL') # Pallidum
# mergebr= RegionProcess.mergeRegion(br1,br2)
point=RegionProcess.getIntersectionFacePoints(br1,br2)

# image_br = np.zeros([132, 80, 57])
# for p in point:
#     p = [int(i) for i in np.divide(p, 100)]
#     image_br[p[0]][p[1]][p[2]] = 1
    
# nrrd.write('../resource/intersectionFace_100.nrrd',image_br)

# In[2] get centroid
centroidList = []
neuronList_ = []
for neuron in neuronList_VIS:
    neuronTree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    centroid = NeuronProcess.getCentroid(neuronTree,br1,ipsi=True)
    if centroid is None:
        print(centroid)
    elif np.isnan(centroid[0]):
        print(centroid)
    else:
        centroidList.append([np.array(neuronTree.root.xyz),centroid])
        neuronList_.append(neuron)

# In[3] distance between centroid and inersection face
centroidListtemp=copy.deepcopy(centroidList)
distance_ = []
for neuronP in centroidListtemp:
    mindist=1000000
    for p in point:
        dist = np.sqrt(np.sum(np.square(np.array(neuronP[1])-p)))
        mindist = dist if dist < mindist else mindist
    distance_.append(mindist)

# somaP = abs( 5.7-np.array(centroidListtemp)[:,0,2]/1000 ) # in mm, ML
somaP = np.array(centroidListtemp)[:,0,0]/1000 - 5.472 # in mm, AP from Bregma
        
# In[4] scatter plot   
fig = plt.figure()
# fig.set_size_inches(10, 4)  
ax = fig.add_subplot(1, 1, 1)  
ax.set_xlabel("Soma position AP (mm)")
ax.set_ylabel("Centroid distance\nCP\\PAL border (mm)")
# ax.scatter(somaP[2:], distance_[2:])
# plt.show()

# In[5] Create a Scatterplot with a Regression Line
g = sns.regplot(somaP[:], distance_[:])

rho = np.corrcoef(somaP[:], distance_[:])



