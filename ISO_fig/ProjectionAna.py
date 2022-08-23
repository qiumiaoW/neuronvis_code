# -*- coding: utf-8 -*-
"""
Created on Tue Aug 23 12:43:27 2022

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
import Flatmap
import BoundLaplace
import nrrd
import numpy as np
import NeuronProcess

class ProjectionAna:
    
    def __init__(self):
        self.layer = [120, 400, 570, 850, 1200] # in micron, SS results employing ../neuronVis/LayerThickness.py
        self.layerName = ['L1','L2/3','L4','L5','L6']
        self.br = BR.BrainRegion()
        self.br.praseJson()
        self.iondata = IONData.IONData()
        _,FP = self.iondata.getAnnotation()
        self.annotation, _ = nrrd.read(FP)
        
        # self.flatenPara=Flatmap.createSurfaceGraph()
        _,gridpath = self.iondata.getFileFromServer("boundlaplace20.nrrd")
        self.grid,_ = nrrd.read(gridpath)

        _,dv0Path = self.iondata.getFileFromServer('dv0.nrrd')
        dv0,_ = nrrd.read(dv0Path)
        _,dv1Path = self.iondata.getFileFromServer('dv1.nrrd')
        dv1,_ = nrrd.read(dv1Path)
        _,dv2Path = self.iondata.getFileFromServer('dv2.nrrd')
        dv2,_ = nrrd.read(dv2Path)

        self.dv0=dv0.astype(np.float32)/1000-1
        self.dv1=dv1.astype(np.float32)/1000-1
        self.dv2=dv2.astype(np.float32)/1000-1
    
    def p2d(self, pointPosition):
        point = []
        self.pointjson = []
        self.pointDepth = []
        if pointPosition:
            temp = {}
            for p in pointPosition:
                z =float(p.z)/20
                if z > 285:
                    z = 570 - z
                point.append([float(p.x)/20,float(p.y)/20,z])
                temp['xyz'] = point
                self.pointjson.append(temp)        
                
            out = BoundLaplace.ComputeStreamlines(self.grid,self.dv0,self.dv1,self.dv2,point)
            
            index=0
            for p in out:
                # p2d = Flatmap.map2Flatmap(self.flatenPara,np.array(p[1])*2,True)
                # print("point:",index,p2d)
                # self.pointjson[index]['flatmap']=p2d
                self.pointjson[index]['depth']=out[index][0]*20 # in um
                self.pointDepth.append(out[index][0]*20) # in um
                index+=1
        return self.pointDepth
    
    def setProperty(self, neuron, prop_ = 'terminal'):     # prop_ = 'project' : axon length   
        self.property_ = self.iondata.getNeuronPropertyByID(
            neuron['sampleid'], neuron['name']) # neuron in neuronList:            
        self.brpropertyLeft = BR.RegionProperty(copy.deepcopy(self.br))
        self.brpropertyRight = BR.RegionProperty(copy.deepcopy(self.br))
        self.brpropertyLeft.setProperty(self.property_[prop_+'leftregion'])
        self.brpropertyRight.setProperty(self.property_[prop_+'rightregion'])
        
    def getPropertyBiRegion(self, regionName):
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
        leftSum = self.brpropertyLeft.getSumProperty(regionName)
        rightSum = self.brpropertyRight.getSumProperty(regionName)
        if self.property_['somapoint'][2] < 5700:
            self.ipsi = leftSum
            self.contra = rightSum
        else:
            self.ipsi = rightSum
            self.contra = leftSum
        return self.ipsi, self.contra
    
    def subRegionId(self,regionName):
        subRegion = self.br.getRegionList(regionName)
        self.subRegionID = []
        for sub_ in subRegion:
            self.subRegionID.append(sub_[-1])  
        return self.subRegionID
    
    def setSourceRegion(self, regionName, color = [1,0,1]):
        self.sourceRegion = regionName
        self.sourceRegionColor = color
        self.sourceRegionID = self.subRegionId(regionName)
        print('Source region:', self.sourceRegion)
        
    def setTargetRegion(self, regionName, color = [0,1,0]):
        self.targetRegion = regionName
        self.targetRegionColor = color
        self.targetRegionID = self.subRegionId(regionName)
        print('Targer region:', self.targetRegion)
            
    def getNeuronList(self, neuronList_ = [], prop_ = 'terminal'):
        if not neuronList_:
            neuronList_ = self.iondata.getExactNeuronListBySomaRegion(self.sourceRegion)         
        self.neuronList__ = []
        for neuron in neuronList_:
            self.setProperty(neuron, prop_)
            ipsi, contra = self.getPropertyBiRegion(self.targetRegion)
            if ipsi + contra > 0:
                self.neuronList__.append(neuron)
        return self.neuronList__
    
    def getSomaPosition(self, neuronList = []):
        if not neuronList:
            neuronList = self.neuronList__
        self.nList = neuronList
        self.somaPosition = []
        for neuron in neuronList:
            tree = self.iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
            self.somaPosition.append(tree.root)
        
    def popNeuron(self,somaDepth = [], endPosition = [], endDepth = []):
        nList_ = []
        somaPosition_ = []
        somaDepth_ = []
        if somaDepth:
            for ii in range(len(self.somaPosition)):
                if somaDepth[ii] != 0:
                    nList_.append(self.nList[ii])
                    somaPosition_.append(self.somaPosition[ii])
                    somaDepth_.append(somaDepth[ii])
            self.nList = nList_
            self.somaPosition = somaPosition_
            self.somaDepth = somaDepth_
        if endPosition:
            endPosition_ = []
            endDepth_ = []
            for ii in range(len(endPosition)):
                if len(endPosition[ii]) != 0 and len(endDepth[ii]) != 0:
                    nList_.append(self.nList[ii])
                    somaPosition_.append(self.somaPosition[ii])
                    somaDepth_.append(self.somaDepth[ii])
                    endPosition_.append(endPosition[ii])
                    endDepth_.append(endDepth[ii])
            self.nList = nList_
            self.somaPosition = somaPosition_
            self.somaDepth = somaDepth_
            self.endPosition = endPosition_  
            self.endDepth = endDepth_
        print('Neuron number:', len(self.nList))
    
    def getSomaDepth(self, somaPosition = []):
        if not somaPosition:
            somaPosition = self.somaPosition
        self.somaDepth = self.p2d(somaPosition)
        self.popNeuron(somaDepth = self.somaDepth)
        
    def getEndDepth(self):
        self.endPosition = []
        self.endDepth = []
        endNum = []
        for neuron in self.nList:
            tree = self.iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])                
            num = 0
            endPosition_ = []
            for p in tree.terminals: 
                if p.x > 13200 or p.y > 8000 or p.z > 11400:
                    # print(p)
                    continue
                regionID = self.annotation[int(p.x/10),int(p.y/10),int(p.z/10)]
                if regionID in self.targetRegionID:
                    if tree.root.z < 5700: # mirror to right
                        p.xyz[2] = 11400 - p.xyz[2]  
                        p.z = 11400 - p.z
                    endPosition_.append(p)
                    num += 1 
            # endNum.append(num)           
            self.endPosition.append(endPosition_)
            endDepth_ = self.p2d(endPosition_)
            delInd = list(np.where(np.asarray(endDepth_)==0))[0]
            endDepth__ = [i for num,i in enumerate(endDepth_) if num not in delInd]
            self.endDepth.append(endDepth__)
        self.popNeuron(endPosition = self.endPosition, endDepth = self.endDepth)
        return self.endPosition, self.endDepth
                
    def getArborLength(self, neuronList = []):
        if not neuronList:
            neuronList = self.nList
        self.arborIpsi = []; self.arborContra = []
        for neuron in neuronList:
            self.setProperty(neuron, prop_ = 'project')
            ipsi, contra = self.getPropertyBiRegion(self.targetRegion)
            self.arborIpsi.append(ipsi)
            self.arborContra.append(contra)
        return self.arborIpsi, self.arborContra
    
    def getCentroid_(self, neuronList = [], ipsi=True):
        if not neuronList:
            neuronList = self.nList
        self.centroidList = []
        self.nList_ = []
        br_= self.br.getRegion(self.targetRegion)
        for neuron in neuronList:
            tree = self.iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
            centroid = NeuronProcess.getCentroid(tree,br_,ipsi)
            if centroid is None:
                print(centroid)
            elif np.isnan(centroid[0]):
                print(centroid)
            else:
                self.centroidList.append([np.array(tree.root.xyz),centroid])
                self.nList_.append(neuron)
        return self.centroidList
    
    
    
    
    
    
    