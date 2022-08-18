# -*- coding: utf-8 -*-
"""
Created on Thu Aug 18 09:25:48 2022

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
# import Visual as nv
import pandas as pd
from io import StringIO
import navis
from functools import reduce
import time

# In[0] initialization
# regionNameColor = ['AUD', [0.5,0.5,1.0]] # 12 neurons 
# regionNameColor = ['VIS', [0.5,1.0,0.5]] # 97 neurons
regionNameColor = ['SS', [1.0,0.5,1.0]] # 371 neurons
dirName = '../resource/'+regionNameColor[0]+'_nblast/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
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

# In[2] 
neuronList2 = copy.deepcopy(neuronList_[:])
# br = BR.BrainRegion()
df = pd.DataFrame()
treeList = []
for neuron in neuronList2:
    swccontext = iondata.getNeuronByID(
        neuron['sampleid'], neuron['name'])   
    df_string = StringIO(swccontext)
    df = pd.read_csv(df_string, names=['node_id','label','x','y','z','radius','parent_id','type'], sep=" ")
    df = df.astype('float')
    n = navis.Neuron(df)
    n.id = neuron['sampleid']+"-"+neuron['name']
    if n.nodes['z'][0] < 5700:
       n.nodes['z'][0] = 2*5700 - n.nodes['z'][0] 
       print("mirror")        
    treeList.append(n)

neurons = reduce(lambda x, y: x+y,treeList)
neurons_um = neurons/100
dps = navis.make_dotprops(neurons_um, k=5, resample=0.1)
# In[2]
startT = time.time()
aba = navis.nblast_allbyall(dps,n_cores=8, progress=True,normalized=True)
endT = time.time()
print('Neuron Num.:',len(neuronList_),'='*5,'Time:',endT - startT)
# In[3]
aba_mean = (aba + aba.T) / 2
aba_dist = 1 - aba_mean


from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, dendrogram, set_link_color_palette

import matplotlib.pyplot as plt
import matplotlib.colors as mcl
import seaborn as sns

set_link_color_palette([mcl.to_hex(c) for c in sns.color_palette('muted', 10)])

# To generate a linkage, we have to bring the matrix from square-form to vector-form
aba_vec = squareform(aba_dist, checks=False)

# Generate linkage
Z = linkage(aba_vec, method='ward')

# Plot a dendrogram
dn = dendrogram(Z, labels=aba_mean.columns)

ax = plt.gca()
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right')

sns.despine(trim=True, bottom=True)