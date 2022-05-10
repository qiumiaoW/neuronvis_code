import requests
from pathlib import Path
import swcloader
class IONData:
    def __init__(self):
        self.ip='10.10.48.110'
        pass
    def getNeuronListBySampleID(self,sampleid):
        url='http://'+self.ip+'/neuronbrowser/api/user/selectNeurons?id='+sampleid
        res=requests.get(url) #返回一个消息实体
        return  res.text
    def getNeuronByID(self,sampleid,neuronid):
        pathstr="./resource/swc/"+sampleid+'/'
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
    #get请求 不带参数
    iondata =IONData()
    neuronlist=iondata.getNeuronListBySampleID('192106')
    swc = iondata.getNeuronByID('192106', '001.swc')
    loader = swcloader.NeuronTree()
    loader.readSWC(swc)
    pass