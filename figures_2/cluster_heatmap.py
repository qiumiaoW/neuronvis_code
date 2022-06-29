# -*- coding: utf-8 -*-
"""
Created on Mon Jun 27 08:52:01 2022

@author: Xie
"""

import sys
import copy
import os
sys.path.append(os.getcwd()+"/../neuronVis")
import IONData
import pandas as pd
import BrainRegion as BR 
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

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

def getAxonLengthBiRegion(property_, brpropertyLeft, brpropertyRight, regionName):
    """
    import IONData as IONData
    import BrainRegion as BR
    iondata = IONData.IONData()
    br = BR.BrainRegion()
    br.praseJson()
    brpropertyLeft = BR.RegionProperty(copy.deepcopy(br))
    brpropertyRight = BR.RegionProperty(copy.deepcopy(br))
    property_ = iondata.getNeuronPropertyByID(
        neuron['sampleid'], neuron['name']) # neuron in neuronList:
    brpropertyLeft.setProperty(property_['projectleftregion'])
    brpropertyRight.setProperty(property_['projectrightregion'])
    """

    # leftlist = brpropertyLeft.getRegionPropertyList(regionName)
    # rightlist = brpropertyRight.getRegionPropertyList(regionName)
    # print(leftlist)
    # leftSum = 0
    # for subregion in leftlist:
    #     leftSum = leftSum+subregion[2]
    # rightSum = 0
    # for subregion in rightlist:
    #     rightSum = rightSum+subregion[2]
    leftSum = brpropertyLeft.getSumProperty(regionName)
    rightSum = brpropertyRight.getSumProperty(regionName)
    if property_['somapoint'][2] < 5700:
        ipsi = leftSum
        contra = rightSum
    else:
        ipsi = rightSum
        contra = leftSum
    return ipsi, contra

# In[1] cluster
br = BR.BrainRegion()
br.praseJson()
brproperty=BR.RegionProperty(copy.deepcopy(br))
brpropertyLeft = BR.RegionProperty(copy.deepcopy(br))
brpropertyRight = BR.RegionProperty(copy.deepcopy(br))
# In[3]
subbr = []
for neuron in neuronList_VIS:
    property_ = iondata.getNeuronPropertyByID(
        neuron['sampleid'], neuron['name']) # neuron in neuronList:
    brproperty.setProperty(property_['projectregion'])
    # subbr.append(list(property_['projectleftregion'].keys()))
    subbr.extend(list(property_['projectleftregion'].keys()))
subbrUnique = sorted(set(subbr))
# In[4]
# regionList = ['Isocortex', 'AC','AD', 'AIP', 'AM', 'AP', 'AUD', 'STR','sm']
regionList = subbrUnique[:]
del regionList[regionList.index('unknow')], regionList[regionList.index('fibertracts')]
df = pd.DataFrame()
for neuron in neuronList_VIS:
    property_ = iondata.getNeuronPropertyByID(
        neuron['sampleid'], neuron['name']) # neuron in neuronList:
    brpropertyLeft.setProperty(property_['projectleftregion'])
    brpropertyRight.setProperty(property_['projectrightregion'])
    
    prop = []
    print(len(property_['projectleftregion'].keys()))
    for regionName in regionList:
        ii = 0
        for key in property_['projectleftregion'].keys():
            if regionName in key or regionName == 'Isocortex':
                break
            ii += 1
        if ii == len(property_['projectleftregion'].keys()):
            ipsi = 0
            contra = 0
        else:
            ipsi, contra = getAxonLengthBiRegion(
                property_, brpropertyLeft, brpropertyRight, regionName)
        prop.append(ipsi)
        prop.append(contra)
    df[neuron['sampleid']+"-"+neuron['name']] = prop
    
# df.set_index(pd.Index(['Isocortex-ipsi', 'Isocortex-contra', 'MO-ipsi', 'MO-contra',
#                        'SS-ipsi', 'SS-contra', 'VIS-ipsi', 'VIS-contra',
#                        'AUD-ipsi', 'AUD-contra', 'CP-ipsi', 'CP-contra',
#                        'STR-ipsi', 'STR-contra', 'sm-ipsi', 'sm-contra']),
#              inplace=True, drop=True)   
ndf=(np.log2(df/1000+1))
print(df)

# In[2]
g = sns.clustermap(ndf, fmt="d", metric='euclidean', method='average', cmap='plasma',
                   xticklabels=False, yticklabels=True, row_cluster=False)

    























