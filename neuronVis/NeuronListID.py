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
import requests, time, json
from tqdm import tqdm


class NeuronListID:
    
    def __init__(self):
        self.iondata = IONData.IONData()
        self.ip='10.10.48.110'
        #bap.cebsit.ac.cn
        self.localResourcePath=CURRENT_FILE_PATH+"/../resource"
        
    def list2ID(self,neuronList,index=False):
        neuronListID = []
        for n in neuronList:
            # if len(str(n['sampleid'])) != 6 or len(str(n['name'])) != 7:
            #     print (n)
            #     continue
            if index:
                # neuronListID.append(n['sampleid']+'-'+n['name'][:-4])
                neuronListID.append(n['sampleid']+'-'+n['name'])
            else:
                neuronListID.append(n['sampleid']+n['name'])            
        return neuronListID
    
    def ID2List(self,neuronListID,sampleidRange=[0,6],neuronidRange=[6,9]):
        neuronList = []
        for n in neuronListID:            
            try:
                n[neuronidRange[1]+3]
                neuron = {}
                neuron['sampleid'] = n[sampleidRange[0]:sampleidRange[1]]
                neuron['name'] = n[neuronidRange[0]:neuronidRange[1]]+'.swc'
                neuronList.append(neuron)
            except : # case: len(sampleid) = 5
                neuron = {}
                neuron['sampleid'] = n[sampleidRange[0]:sampleidRange[1]-1]
                neuron['name'] = n[neuronidRange[0]-1:neuronidRange[1]-1]+'.swc'
                print(neuron)
                neuronList.append(neuron)
                
        return neuronList
    
    def listAddRegion(self,neuronList):
        neuronList_ = []
        for n in neuronList:
            url='http://'+self.ip+'/neuronbrowser/api/user/selectNeurons?id='+n['sampleid']
            res=requests.get(url) #返回一个消息实体
            while res.status_code!=200:
                print("try again")
                time.sleep(1)
                res=requests.get(url) 
            ns= json.loads(res.text)
            for ns_ in ns:
                if ns_['name'] == n['name']:
                    info = self.iondata.getSampleInfo(n['sampleid'])
                    ns_['mouseline'] = info[0]['transgenic_line']
                    ns_['projectid'] = info[0]['project_id']
            # property_ = self.iondata.getNeuronPropertyByID(n['sampleid'],n['name'])
            # n['region'] = property_['somaregion']
                    neuronList_.append(ns_)
                    break
        return neuronList_
    
    def listAddInfo(self,neuronList,neuronType=None,classi=None): # the same as listAddRegion
        neuronList_ = []
        for n in tqdm(neuronList):
            url='http://'+self.ip+'/neuronbrowser/api/user/selectNeurons?id='+n['sampleid']
            res=requests.get(url) #返回一个消息实体
            while res.status_code!=200:
                print("try again")
                time.sleep(1)
                res=requests.get(url) 
            ns= json.loads(res.text)
            for ns_ in ns:
                if ns_['name'] == n['name']:
                    info = self.iondata.getSampleInfo(n['sampleid'])
                    ns_['mouseline'] = info[0]['transgenic_line']
                    if ns_['mouseline']:
                        if 'Cux2' in ns_['mouseline'] or 'Wfs1' in ns_['mouseline'] or 'PlexinD1' in ns_['mouseline']:
                            ns_['genelayer'] = '123'
                        elif 'Rorb' in ns_['mouseline'] or 'Scnn1a' in ns_['mouseline']:
                            ns_['genelayer'] = '4'
                        elif 'Rbp4' in ns_['mouseline'] or 'Tlx3' in ns_['mouseline']:
                            ns_['genelayer'] = '5'
                        elif 'Ntsr1' in ns_['mouseline'] or 'Tle4' in ns_['mouseline']:
                            ns_['genelayer'] = '6'
                        else:
                            ns_['genelayer'] = '0'
                    else:
                        ns_['genelayer'] = '0'
                        ns_['mouseline'] = 'C57BL/6J'
                    ns_['projectid'] = info[0]['project_id']
                    if neuronType:
                        ns_['newType'] = neuronType
                    if classi:
                        ns_['classification'] = classi
            # property_ = self.iondata.getNeuronPropertyByID(n['sampleid'],n['name'])
            # n['region'] = property_['somaregion']
                    neuronList_.append(ns_)
                    break
        return neuronList_

if __name__=="__main__":
    import NeuronListID as NLID
    nlID = NLID.NeuronListID()
    a = [{'name': '138.swc','sampleid': '221476'}]
    a2 = nlID.listAddRegion(a[0:1])