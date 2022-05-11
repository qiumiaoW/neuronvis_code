import requests
import os
from pathlib import Path
from SwcLoader import NeuronTree
import codecs
class IONData:
    def __init__(self):
        self.ip='10.10.48.110'

    def getNeuronListByProjectRegion(self,regionName):
        url='http://'+self.ip+'/neuronbrowser/api/user/projectRegion?region='+regionName
        res=requests.get(url) #返回一个消息实体
        return  res.text

    def getNeuronListByTerminalRegion(self,regionName):
        url='http://'+self.ip+'/neuronbrowser/api/user/terminalRegion?region='+regionName
        res=requests.get(url) #返回一个消息实体
        return  res.text


    def getNeuronListBySomaRegion(self,regionName):
        url='http://'+self.ip+'/neuronbrowser/api/user/neuronsBySoma?region='+regionName
        res=requests.get(url) #返回一个消息实体
        return  res.text
        pass

    def getNeuronListBySampleID(self,sampleid):
        url='http://'+self.ip+'/neuronbrowser/api/user/selectNeurons?id='+sampleid
        res=requests.get(url) #返回一个消息实体
        return  res.text

    def getNeuronPropertyByID(self,sampleid,neuronid):
        pathstr=os.path.dirname(__file__)+"/../resource/json/"+sampleid+'/'
        path = Path(pathstr)
        file = Path(pathstr+neuronid+'.json')
        if  file.exists():
            with open(file) as f:
                print('exist ',pathstr+neuronid+'.json')
                swccontext=f.read()
                swccontext=swccontext[1:]
                swccontext=swccontext[:-1]
                f.close()
                return swccontext
        else:
            Path(pathstr).mkdir(parents=True, exist_ok=True)
            url='http://'+self.ip+'/neuronbrowser/api/user/neuronProperty?sampleid='+sampleid+'&&neuronid='+neuronid
            res=requests.get(url) 
            with open(pathstr+neuronid+'.json','w+') as f:
                print('write ',pathstr+neuronid+'.json')
                swccontext=res.text[1:]
                swccontext=swccontext[:-1]
                swccontext = codecs.decode(swccontext,'unicode_escape')
                f.write(swccontext)
                f.close()
                return swccontext
        pass

    def getNeuronByID(self,sampleid,neuronid):
        pathstr=os.path.dirname(__file__)+"/../resource/swc/"+sampleid+'/'
        path = Path(pathstr)
        file = Path(pathstr+neuronid)
        if  file.exists():
            with open(file) as f:
                print('exist ',pathstr+neuronid)
                swccontext=f.read()
                f.close()
                return swccontext
        else:
            Path(pathstr).mkdir(parents=True, exist_ok=True)
            url='http://'+self.ip+'/neuronbrowser/api/user/getSWC?sampleid='+sampleid+'&&neuronid='+neuronid
            res=requests.get(url) 
            with open(pathstr+neuronid,'w+') as f:
                print('write ',pathstr+neuronid)
                f.write(res.text)
                f.close()
                return res.text
        pass

if __name__=="__main__":

    iondata =IONData()
    neuronlist=iondata.getNeuronListBySampleID('192106')
    CA1Neuronlist=iondata.getNeuronListBySomaRegion('CA1')
    terminalPAGNeuronlist=iondata.getNeuronListByTerminalRegion('PAG')
    projectPAGNeuronlist=iondata.getNeuronListByProjectRegion('SO')
    print(projectPAGNeuronlist)
    
    swc = iondata.getNeuronByID('192106', '001.swc')
    pro = iondata.getNeuronPropertyByID('192106', '001.swc')
    loader = NeuronTree()
    loader.readSWC(swc)
    # print(pro)
    pass