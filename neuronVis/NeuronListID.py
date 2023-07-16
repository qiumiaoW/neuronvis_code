# -*- coding: utf-8 -*-
"""
Created on Mon Apr  3 15:15:10 2023

@author: pc
"""
import sys,copy,os,inspect
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")
import IONData


class NeuronListID:
    
    def __init__(self):
        self.iondata = IONData.IONData()
        
    def list2ID(self,neuronList):
        neuronListID = []
        for n in neuronList:
            neuronListID.append(n['sampleid']+n['name'])
        return neuronListID
    
    def ID2List(self,neuronListID,sampleidRange=[0,6],neuronidRange=[6,9]):
        neuronList = []
        for n in neuronListID:
            neuronid = {}
            neuronid['sampleid'] = n[sampleidRange[0]:sampleidRange[1]]
            neuronid['name'] = n[neuronidRange[0]:neuronidRange[1]]+'.swc'
            neuronList.append(neuronid)
        return neuronList
    
    def listAddRegion(self,neuronList):
        neuronList_ = []
        for n in neuronList:
            property_ = self.iondata.getNeuronPropertyByID(n['sampleid'],n['name'])
            n['region'] = property_['somaregion']
            neuronList_.append(n)
        return neuronList_