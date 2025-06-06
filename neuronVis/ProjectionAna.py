# -*- coding: utf-8 -*-
"""
Created on Tue Aug 23 12:43:27 2022

@author: Xie
"""

import sys,copy,os,inspect
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")
import BrainRegion as BR 
import IONData
# import Flatmap
import BoundLaplace
import nrrd
import numpy as np
import NeuronProcess, RegionProcess
import pandas as pd
from tqdm import tqdm
import RenderEdges
# import pdb; pdb.set_trace()


class ProjectionAna:
    
    def __init__(self):
        self.layer = [120, 400, 570, 850, 1200] # in micron, SS results employing ../neuronVis/LayerThickness.py
        self.layerName = ['L1','L2/3','L4','L5','L6']
        self.re = RenderEdges.RenderEdges()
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
    
    def p2d(self,pointPosition,micron=1):
        point = []
        self.pointjson = []
        self.pointDepth = []
        self.pointOut20 = []
        self.pointIn20 = []
        if pointPosition:
            temp = {}
            for p in pointPosition:
                try:
                    x = float(p.x)/20*micron
                    y = float(p.y)/20*micron
                    z = float(p.z)/20*micron
                except:
                    x = float(p[0])/20*micron
                    y = float(p[1])/20*micron
                    z = float(p[2])/20*micron
                if z > 285:
                    z = 570 - z
                point.append([x,y,z])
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
                self.pointOut20.append(out[index][1])
                self.pointIn20.append(out[index][2])
                index+=1
        return self.pointDepth
    
    def setProperty(self,neuron,prop_='project'):     # prop_ = 'project' : axon length   
        self.property_ = self.iondata.getNeuronPropertyByID(
            neuron['sampleid'], neuron['name']) # neuron in neuronList:            
        self.brpropertyLeft = BR.RegionProperty(copy.deepcopy(self.br))
        self.brpropertyRight = BR.RegionProperty(copy.deepcopy(self.br))
        self.brpropertyLeft.setProperty(self.property_[prop_+'leftregion'])
        self.brpropertyRight.setProperty(self.property_[prop_+'rightregion'])
        
    def getPropertyBiRegion(self,regionName,somaSide='unknown'):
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
        if 'un' in somaSide:
            if self.property_['somapoint'][2] < 5700:
                self.ipsi = leftSum
                self.contra = rightSum
            else:
                self.ipsi = rightSum
                self.contra = leftSum
        if 'left' in somaSide:
            self.ipsi = leftSum
            self.contra = rightSum
        if 'right' in somaSide:
            self.ipsi = rightSum
            self.contra = leftSum
            
        return self.ipsi, self.contra
    
    def getSubRegionId(self,regionName):
        subRegion = self.br.getRegionList(regionName)
        self.subRegionID = []
        for sub_ in subRegion:
            self.subRegionID.append(sub_[-1])  
        return self.subRegionID
    
    def setSourceRegion(self,regionName,color=[1,0,1]):
        self.sourceRegion = regionName
        self.sourceRegionColor = color
        self.sourceRegionID = self.getSubRegionId(regionName)
        print('Source region:', self.sourceRegion)
        return [regionName,color]
        
    def setTargetRegion(self,regionName,color=[0,1,0]):
        self.targetRegion = regionName
        self.targetRegionColor = color
        self.targetRegionID = self.getSubRegionId(regionName)
        print('Targer region:', self.targetRegion)
        return [regionName,color]
            
    def getNeuronList(self,neuronList=[],prop_='project',checkSwc=False,side='bilateral',thresholdNum=0,somaLim=[],somaSide='unknown',exclude='02',local=False):
        print('Soma limit xyz:',somaLim)
        if not neuronList:
            neuronList = self.iondata.getExactNeuronListBySomaRegion(self.sourceRegion,checkSwc,somaLim,exclude) 
        elif 'sourceRegion' in dir(self):
            subRegion0 = self.br.getRegionList(self.sourceRegion) 
            subRegionName0 = []
            for sub_ in subRegion0:
                subRegionName0.append(sub_[0])
            allBr = self.re.getRegionMask(self.sourceRegion)
            neuronList_ = []
            for neuron in tqdm(neuronList):
                if exclude:
                    if neuron['exclude'] not in exclude: #'0': OK, '1': wrong, '2': undecided
                        continue
                # if neuron['region'] not in subRegionName0:
                #     continue
                self.setProperty(neuron, prop_)
                root = self.property_['somapoint'] 
                rootz = int(root[2]/10) if allBr.shape[2]>=int(root[2]/10) else allBr.shape[2]*2-int(root[2]/10)
                if rootz == allBr.shape[2]:
                    rootz = rootz-1
                if allBr[int(root[0]/10),int(root[1]/10),rootz]:
                    if 'un' in somaSide:
                        neuronList_.append(neuron)
                    elif 'le' in somaSide and allBr.shape[2]>=int(root[2]/10):
                        neuronList_.append(neuron)
                    elif 'ri' in somaSide and allBr.shape[2]<int(root[2]/10):
                        neuronList_.append(neuron)
            neuronList = neuronList_
        if 'targetRegion' not in dir(self):
            self.nList = neuronList
            print('Number of neurons:',len(self.nList))
            return self.nList
        # if self.sourceRegion == self.targetRegion:
        #     self.nList = neuronList
        # else:
        self.nList = []
        self.propIpsi = []
        self.propContra = []
        for neuron in tqdm(neuronList):
            self.setProperty(neuron, prop_)
            ipsi_all, contra_all = self.getPropertyBiRegion('root',somaSide=somaSide)
            ipsi, contra = self.getPropertyBiRegion(self.targetRegion,somaSide=somaSide)
            if 'only' in side:
                if 'onlybi' in side:
                    if contra > thresholdNum and ipsi > thresholdNum:
                        self.nList.append(neuron)
                        self.propIpsi.append(ipsi)
                        self.propContra.append(contra)
                elif 'onlyip' in side:
                    if ipsi > thresholdNum and contra <= thresholdNum:
                        if local and ipsi == ipsi_all:
                            self.nList.append(neuron)
                            self.propIpsi.append(ipsi)
                            self.propContra.append(contra)
                        if not local:
                            self.nList.append(neuron)
                            self.propIpsi.append(ipsi)
                            self.propContra.append(contra)
                elif 'onlyco' in side:
                    if contra > thresholdNum and ipsi <= thresholdNum:
                        self.nList.append(neuron)
                        self.propIpsi.append(ipsi)
                        self.propContra.append(contra)
            else:
                if 'bi' in side:
                    if ipsi + contra > thresholdNum:
                        self.nList.append(neuron)
                        self.propIpsi.append(ipsi)
                        self.propContra.append(contra)
                elif 'ip' in side:
                    if ipsi > thresholdNum:
                        self.nList.append(neuron)
                        self.propIpsi.append(ipsi)
                        self.propContra.append(contra)
                elif 'co' in side:
                    if contra > thresholdNum:
                        self.nList.append(neuron)
                        self.propIpsi.append(ipsi)
                        self.propContra.append(contra)
            
        print('Number of neurons:',len(self.nList))
        return self.nList
    
    def getTargetRegion(self,neuronList=[],add_br=[],st_level=6,root='root',higherLevel=False):
        if not neuronList:
            neuronList = self.nList
        subbr = []
        for neuron in tqdm(neuronList):
            property_ = self.iondata.getNeuronPropertyByID(
                neuron['sampleid'], neuron['name']) # neuron in neuronList:
            brproperty=BR.RegionProperty(copy.deepcopy(self.br))
            brproperty.setProperty(property_['projectregion'])
            # import pdb
            # pdb.set_trace()
            subbr.extend(list(property_['projectregion'].keys()))
        subbrUnique = sorted(set(subbr))
        subbr_ = add_br
        for sub in subbrUnique:
            if self.br.getRegion(sub) is None:
                continue
            while self.br.getRegion(sub).st_level > st_level:
                sub = self.br.getRegion(id = self.br.getRegion(sub).parentID).name    
            if not higherLevel: # remove brain region of smaller st_level
                if self.br.getRegion(sub).st_level < st_level:
                    continue
            # print(sub,self.br.getRegion(sub).st_level,self.br.getRegion(id = self.br.getRegion(sub).parentID).name )
            # if 'root' not in root:
            sub_ = copy.deepcopy(sub)
            while 'root' not in sub_ :
                sub_ = self.br.getRegion(id = self.br.getRegion(sub_).parentID).name  
                # if root in sub_:
                if sub_ == root: # 20111124 revised                    
                    subbr_.append(sub)               
        self.subbrUnique_ = sorted(set(subbr_))
        
        parentbr = []
        for sub in self.subbrUnique_ :
            parentbr.append(self.br.getRegion(id = self.br.getRegion(sub).parentID).name)   
        regionList = self.subbrUnique_[:]
        df = pd.DataFrame()
        df['p'] = parentbr
        df['s'] = regionList
        ndf = df.sort_values(by=['p','s'],ascending=True,axis = 0)
        parentbr = list(ndf.pop('p'))
        regionList = list(ndf.pop('s'))  
        self.subbrUnique_  = regionList
        self.parentbrUnique = list(set(parentbr))
        self.parentbrUnique.sort(key=parentbr.index)
        list_ = []
        for ii in range(len(regionList)):
            list_.append([parentbr[ii],regionList[ii]])
        # breakpoint()
        self.parentbrIpsi = [];      self.parentbrContra = []
        self.regionListIpsi = [];    self.regionListContra = []
        self.regionList_ =[];        self.parentbr_ = []
        for list__ in list_:
            self.parentbrIpsi.append(list__[0]+'-ipsi')
            self.parentbrContra.append(list__[0]+'-contra')
            self.parentbr_.append(list__[0])
            self.regionListIpsi.append(list__[1]+'-ipsi')
            self.regionListContra.append(list__[1]+'-contra')
            self.regionList_.append(list__[1])
        print(self.subbrUnique_); print(self.parentbrUnique)
        return self.subbrUnique_, self.parentbrUnique 

    def getParentbr(self,subbrUnique_=[],sort_br=True):
        if not subbrUnique_:
            subbrUnique_ = self.subbrUnique_
        self.subbrUnique_ = subbrUnique_
        parentbr = []
        for sub in subbrUnique_ :
            parentbr.append(self.br.getRegion(id = self.br.getRegion(sub).parentID).name)   
        regionList = subbrUnique_[:]
        df = pd.DataFrame()
        df['p'] = parentbr
        df['s'] = regionList
        if sort_br:
            df = df.sort_values(by=['p','s'],ascending=True,axis = 0)
        parentbr = list(df.pop('p'))
        regionList = list(df.pop('s'))  
        self.subbrUnique_  = regionList
        self.parentbrUnique = list(set(parentbr))
        self.parentbrUnique.sort(key=parentbr.index)   
        list_ = []
        for ii in range(len(regionList)):
            list_.append([parentbr[ii],regionList[ii]])
        self.parentbrIpsi = [];      self.parentbrContra = []
        self.regionListIpsi = [];    self.regionListContra = []
        self.regionList_ =[];        self.parentbr_ = []
        for list__ in list_:
            self.parentbrIpsi.append(list__[0]+'-ipsi')
            self.parentbrContra.append(list__[0]+'-contra')
            self.parentbr_.append(list__[0])
            self.regionListIpsi.append(list__[1]+'-ipsi')
            self.regionListContra.append(list__[1]+'-contra')
            self.regionList_.append(list__[1])
        print(self.parentbrUnique)
        return self.parentbrUnique                   
    
    def getTargetProperty(self,neuronList=[],prop_='project',somaSide='unknown'):
        if not neuronList:
            neuronList = self.nList
        df = pd.DataFrame()
        for neuron in tqdm(neuronList):
            self.setProperty(neuron, prop_)            
            propIpsi = [];    propContra = []
            for regionName in self.regionList_:
                ipsi, contra = self.getPropertyBiRegion(regionName,somaSide=somaSide)
                propIpsi.append(ipsi)
                propContra.append(contra)
            prop = propIpsi + propContra
            df[neuron['sampleid']+"-"+neuron['name']] = prop
            
        df.set_index(pd.Index(self.regionListIpsi + self.regionListContra),
                      inplace=True, drop=True)   
        # df=(np.log2(df/1000+1))
        df['Parent'] = self.parentbrIpsi + self.parentbrContra
        # print(df)
        self.df = df
        self.parent_ = df.pop('Parent')
        return df
    
    def getProjectionPercentage(self,neuronList=[],brainRegion=[],st_level=8,root='root',higherLevel=True,
                                prop_='terminal',thresholdNum_=2,thresholdNum = 5,sort_br=False):
        if not neuronList:
            self.dataSum_i = []
            self.dataSum_c = []
            self.df1 = []
            return [], [], brainRegion
        if brainRegion:
            self.getParentbr(brainRegion,sort_br=sort_br)
        else:
            self.getTargetRegion(neuronList,st_level=st_level,root=root,higherLevel=higherLevel)
        df1 = self.getTargetProperty(neuronList, prop_=prop_)
        
        df1_i = copy.deepcopy(df1.iloc[0:int(df1.shape[0]/2)])
        df1_c = copy.deepcopy(df1.iloc[int(df1.shape[0]/2):])
        if not brainRegion:
            br__ = []
            for df1_0 in [df1_i, df1_c]:
                df1_mean = df1_0.mean(axis=1)
                df1_0[df1_mean<thresholdNum_] = 0
                df1_0_rm0 = df1_0[(df1_0.T != 0).any()]
                df1_0_rm0[df1_0_rm0<thresholdNum_] = 0
                
                df1_0_rm0[df1_0_rm0>=thresholdNum_] = 1
                num_ser = df1_0_rm0.T.sum()
                num_ser = num_ser/df1_0_rm0.shape[1]*100
                dataSum = pd.DataFrame(num_ser)
                dataSumT = dataSum.T
                dataSumT.set_index(pd.Index(['Percentage (%)']),inplace=True)
                dataSum = dataSumT.T
                dataSum['Brain area'] = dataSum.index
                dataSum = dataSum[dataSum['Percentage (%)'] >= 10]
                br_ = dataSum['Brain area']    
                for br in br_:
                    br__.append(br[:br.index('-')])
            br__ = list(set(br__))
            self.getParentbr(br__)
        
        df1_i_ = df1_i.T[self.regionListIpsi].T
        df1_c_ = df1_c.T[self.regionListContra].T
        dataSum_i_c = []
        for df1_0_rm0 in [df1_i_, df1_c_]:
            df1_0_rm0[df1_0_rm0<=thresholdNum] = 0
            df1_0_rm0[df1_0_rm0>thresholdNum] = 1
            num_ser = df1_0_rm0.T.sum()
            num_ser = num_ser/df1_0_rm0.shape[1]*100
            dataSum = pd.DataFrame(num_ser)
            dataSumT = dataSum.T
            dataSumT.set_index(pd.Index(['Percentage (%)']),inplace=True)
            dataSum = dataSumT.T
            dataSum['Parent area'] = self.parentbr_
            dataSum['Brain area'] = self.regionList_
            # dataSum['Soma area'] = regionNameColor_all[ii][0]
            dataSum_i_c.append(dataSum)
            
        self.dataSum_i = dataSum_i_c[0]
        self.dataSum_c = dataSum_i_c[1]
        self.df1 = df1
        print(self.dataSum_i)
        print(self.dataSum_c)
        return self.dataSum_i['Percentage (%)'], self.dataSum_c['Percentage (%)'], dataSum['Brain area']
    
    def getSomaPosition(self,neuronList=[], st_level=9):
        if not neuronList:
            neuronList = self.nList
        self.nList = neuronList
        self.somaPosition = []
        self.somaRegion = []
        for neuron in tqdm(neuronList):
            br = copy.deepcopy(self.br)
            tree = self.iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
            self.somaPosition.append(tree.root)
            regionID = self.annotation[int(tree.root.x/10),int(tree.root.y/10),int(tree.root.z/10)]
            brainRegion = br.getRegion(id=regionID)
            while brainRegion.st_level > st_level:
                br = copy.deepcopy(self.br)
                brainRegion = br.getRegion(id=brainRegion.parentID)            
            self.somaRegion.append(brainRegion.name)
            # if brainRegion.name == 'VISa':
            #     print(tree.root)
        # print('Soma point in:',self.sourceRegion)
        return self.somaPosition, self.somaRegion
        
    def getRegionNameLayer(self,positions,st_level=9):
        self.region = []
        self.layer = [] # st_level=11
        br = copy.deepcopy(self.br)
        for p in positions:
            try:
                regionID = self.annotation[int(p.x/10),int(p.y/10),int(p.z/10)]
            except:
                regionID = self.annotation[int(p[0]/10),int(p[1]/10),int(p[2]/10)]
            brainRegion = br.getRegion(id=regionID)
            
            # while brainRegion.st_level > 11:
            #     br = copy.deepcopy(self.br)
            #     brainRegion = br.getRegion(id=brainRegion.parentID)
            if '1' in brainRegion.name:
                self.layer.append('L1')
            elif '2' in brainRegion.name:
                self.layer.append('L2/3')
            elif '4' in brainRegion.name:
                self.layer.append('L4')
            elif '5' in brainRegion.name:
                self.layer.append('L5')
            elif '6' in brainRegion.name:
                self.layer.append('L6')
                
            if st_level:
                while brainRegion.st_level > st_level:
                    br = copy.deepcopy(self.br)
                    brainRegion = br.getRegion(id=brainRegion.parentID)            
                self.region.append(brainRegion.name)
                                
        return self.region, self.layer
                
    def popNeuron(self,popId=[]):        
        print('Remove neuron Id:',popId)
        if popId:
            if 'nList' in dir(self):
                nList_ = [i for num,i in enumerate(self.nList) if num not in popId]
                self.nList = nList_
            if 'somaPosition' in dir(self):
                somaPosition_ = [i for num,i in enumerate(self.somaPosition) if num not in popId]
                self.somaPosition = somaPosition_
            if 'somaRegion' in dir(self):
                somaRegion_ = [i for num,i in enumerate(self.somaRegion) if num not in popId]
                self.somaRegion = somaRegion_
            if 'somaDepth' in dir(self):
                somaDepth_ = [i for num,i in enumerate(self.somaDepth) if num not in popId]
                self.somaDepth = somaDepth_
            if 'endPosition' in dir(self):
                endPosition_ = [i for num,i in enumerate(self.endPosition) if num not in popId]
                self.endPosition = endPosition_
            if 'endDepth' in dir(self):    
                endDepth_ = [i for num,i in enumerate(self.endDepth) if num not in popId]  
                self.endDepth = endDepth_
            if 'pointOut20' in dir(self):    
                pointOut20_ = [i for num,i in enumerate(self.pointOut20) if num not in popId]  
                self.pointOut20 = pointOut20_
            if 'pointIn20' in dir(self):    
                pointIn20_ = [i for num,i in enumerate(self.pointIn20) if num not in popId]  
                self.pointIn20 = pointIn20_
        print('Neuron number:', len(self.nList))
    
    def getSomaDepth(self,somaPosition=[], neuronList=[]):
        if neuronList:
            self.getSomaPosition(neuronList)
        if not somaPosition:
            somaPosition = self.somaPosition
        self.somaDepth = self.p2d(somaPosition)
        popId = list(np.where(np.asarray(self.somaDepth)==0)[0])
        # import pdb
        # pdb.set_trace()
        self.popNeuron(popId)
        # print('Soma depth in:',self.sourceRegion)
        return self.somaDepth
    
    def getEndPosition(self,regionName=[],neuronList=[],side='bilateral',thresholdNum=0,mirrorToRight=True):    
        if neuronList:
            nList = neuronList
            self.nList = nList
        else:
            nList = self.nList
        brName = []
        if regionName:
            if isinstance(regionName, list):
                brName = regionName
            else:
                brName.append(regionName)
        else:
            brName.append(self.targetRegion)
        subRegionID = []
        for brName_ in brName:
            subRegionID.extend( self.getSubRegionId(brName_) )
        self.endPosition = []
        # self.endNum = []
        popId = []
        ii = 0
        for neuron in nList:
            tree = self.iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])                
            # num = 0
            endPosition_ = []
            for p in tree.terminals: 
                if p.x > 13200 or p.y > 8000 or p.z > 11400 or p.type == 3:
                    # print(p)
                    continue
                regionID = self.annotation[int(p.x/10),int(p.y/10),int(p.z/10)]
                if regionID in subRegionID:
                    if mirrorToRight:
                        if tree.root.z < 5700: # mirror to right
                            p.xyz[2] = 11400 - p.xyz[2]  
                            p.z = 11400 - p.z
                    if 'bi' in side:
                        endPosition_.append(p)
                    if 'ip' in side:
                        if p.z > 5700:
                            endPosition_.append(p)
                    if 'co' in side:
                        if p.z < 5700:
                            endPosition_.append(p)
                    # num += 1 
            # self.endNum.append(num)           
            self.endPosition.append(endPosition_)
            if len(endPosition_) <= thresholdNum :
                popId.append(ii)
            ii += 1
        self.endPosition_all = self.endPosition
        self.popNeuron(popId = popId)
        print('End point in:',brName)
        return self.endPosition
    
    def getEndDepth(self,regionName=[],neuronList=[],side='bilateral',thresholdNum=0):
        if regionName:
            brName = regionName
        else:
            brName = self.targetRegion
        if 'endPosition' in dir(self):
            endPosition = self.endPosition
        else:
            endPosition = self.getEndPosition(regionName=regionName,neuronList=neuronList,
                                          side=side,thresholdNum=thresholdNum)
        ii = 0
        popId = []
        self.endDepth = []
        self.endPosition = []
        for endPosition_ in tqdm(endPosition):            
            endDepth_ = self.p2d(endPosition_)
            delInd = list(np.where(np.asarray(endDepth_)==0)[0])
            endDepth__ = [i for num,i in enumerate(endDepth_) if num not in delInd]
            endPosition__ = [i for num,i in enumerate(endPosition_) if num not in delInd]
            self.endPosition.append(endPosition__)
            self.endDepth.append(endDepth__)
            if len(endDepth__) <= thresholdNum:
                popId.append(ii)
            ii += 1
        self.popNeuron(popId = popId)
        print('End depth in:',brName)
        return self.endDepth
    
    def getArborLength(self,neuronList=[],regionName=[],somaSide='unknown',prop_='project'):
        if not neuronList:
            neuronList = self.nList
        if regionName:
            brName = regionName
        else:
            brName = self.targetRegion
        self.arborIpsi = []; self.arborContra = []
        for neuron in neuronList:
            self.setProperty(neuron,prop_=prop_)
            ipsi, contra = self.getPropertyBiRegion(brName,somaSide=somaSide)
            self.arborIpsi.append(ipsi)
            self.arborContra.append(contra)
        print('Axo length in:',brName)
        return self.arborIpsi, self.arborContra
    
    def getArborCentroid(self,neuronList=[],regionName=[],ipsi=True):
        if not neuronList:
            neuronList = self.nList
        self.centroid = []
        self.centroidList = []
        self.nList_ = []
        self.somaP_ = []
        if regionName:
            brName = regionName
        else:
            brName = self.targetRegion
        br_= self.br.getRegion(brName)
        for neuron in tqdm(neuronList):
            tree = self.iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
            centroid = NeuronProcess.getCentroid(tree,br_,ipsi)
            if centroid is None:
                print(centroid)
            elif np.isnan(centroid[0]):
                print(centroid)
            else:
                self.centroid.append(centroid)
                self.centroidList.append([np.array(tree.root.xyz),centroid])
                self.nList_.append(neuron)
                self.somaP_.append(np.array(tree.root.xyz))
        print('Array[0]: soma xyz in',self.sourceRegion, '\nArray[1]: centroid in',brName)
        return self.centroidList
    
    def getIntersectionFace(self,region1,region2,um=[]):
        br1 = self.br.getRegion(region1)
        br2 = self.br.getRegion(region2) # PLA: Pallidum
        # mergebr = RegionProcess.mergeRegion(br1,br2)
        self.IFpoints = RegionProcess.getIntersectionFacePoints(br1,br2)        
        if um: # 1, 10, 100 micron
            image_br = np.zeros([int(13200/um), int(8000/um), int(5700/um)])
            for p in self.IFpoint:
                p = [int(i) for i in np.divide(p, um)]
                image_br[p[0]][p[1]][p[2]] = 1            
            fn = ('../resource/intersectionFace_of_{:s}And{:s}_{:0>d}um.nrrd').format(region1,region2,um)
            nrrd.write(fn,image_br)
            print('Points have been written in',fn)
        print('Points in the intersection face of',region1,'and',region2)
        return self.IFpoints
    
    def getMinDistance(self,points=[],facePoints=[]):
        if not points:
            points = self.centroidList
        if not facePoints:
            facePoints = self.IFpoints
        distance_ = []
        for neuronP in points:
            mindist=1000000
            for p in facePoints:
                dist = np.sqrt(np.sum(np.square(np.array(neuronP[1])-p)))
                mindist = dist if dist < mindist else mindist
            distance_.append(mindist)
    
    
    
    
    
    
    