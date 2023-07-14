import requests
import os,json,time
from pathlib import Path
from SwcLoader import NeuronTree
import codecs
import pandas as pd
import sys
import os
import BrainRegion
import random
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)

class IONData:
    def __init__(self):
        self.ip='10.10.48.110'
        #bap.cebsit.ac.cn
        self.localResourcePath=CURRENT_FILE_PATH+"/../resource"
    
    def check_valid_encoding(self,content):
        try:
            content.encode('utf-8')  # 尝试使用 UTF-8 解码
            return True
        except UnicodeDecodeError:
            return False

    def reconnect(self,url):
        max_retries = 3
        retry_delay = 2  # 重试之间的延迟时间（秒）

        for i in range(max_retries):
            try:
                res = requests.get(url)
            
                if res.status_code == 502:
                    raise Exception("状态码：502")
                elif 'status' in res.json():
                    raise Exception("Wrong file downloaded")
                # 如果状态码为200，执行你的处理逻辑
                break  # 请求成功，跳出循环

            except Exception as e:
                if i < max_retries - 1:
                    print(f"请求失败，尝试次数：{i + 1}/{max_retries}，错误信息：{e}")
                    print(f"等待{retry_delay}秒后重试")
                    time.sleep(retry_delay)
                else:
                    print(f"重试{max_retries}次后请求仍然失败，错误信息：{e}")
                    # 在这里处理错误，例如记录日志、通知等
        return res

    def getSoma(self,sampleid):
        url='http://'+self.ip+'/neuronbrowser/api/user/getSoma?fMOST_id='+str(sampleid)
        res=requests.get(url) #返回一个消息实体
        while res.status_code!=200:
            print("try again")
            time.sleep(1)
            res=self.reconnect(url) 
        return  json.loads(res.text)

    def getSampleInfo(self,fMOSTID=None,projectID=''):
        if fMOSTID==None and projectID!='':
            url='http://'+self.ip+'/neuronbrowser/api/user/getSampleInfo?project_id='+projectID
        else:
            url='http://'+self.ip+'/neuronbrowser/api/user/getSampleInfo?project_id='+projectID+'&fMOST_id='+fMOSTID

        res=self.reconnect(url) #返回一个消息实体
        return  json.loads(res.text)

    def getNeuronListByProjectRegion(self,regionName):
        url='http://'+self.ip+'/neuronbrowser/api/user/projectRegion?region='+regionName
        res=self.reconnect(url) #返回一个消息实体 
        return  json.loads(res.text)

    def getNeuronListByTerminalRegion(self,regionName):
        url='http://'+self.ip+'/neuronbrowser/api/user/terminalRegion?region='+regionName
        res=self.reconnect(url) #返回一个消息实体
        return  json.loads(res.text)


#       fuzzy search
    def getNeuronListBySomaRegion(self,regionName,fuzzy=True): # fuzzy=True 模糊搜索
        url='http://'+self.ip+'/neuronbrowser/api/user/neuronsBySoma?region='+regionName
        res=self.reconnect(url) #返回一个消息实体
        if fuzzy:
            return  json.loads(res.text)
        else:
            ns= json.loads(res.text)
            neurons=[]
            for neuron in ns:
                if neuron['region']==regionName:
                    neurons.append(neuron)
            return neurons

    def getNeuronListBySomaBrainRegion(self,regionName): # 可以搜索大脑区神经元
        br = BrainRegion.BrainRegion()
        br.praseJson()
        subbrlist=br.getRegionList(regionName)
        neurons=[]
        for subregion in subbrlist:
            ns = self.getNeuronListBySomaRegion(subregion[0],False)
            if len(ns)>0:
                neurons.extend(ns)
        return neurons
    
    def getNeuronListByProjectBrainRegion(self,regionName): # 可搜索投射到大脑区的神经元
        br = BrainRegion.BrainRegion()
        br.praseJson()
        subbrlist=br.getRegionList(regionName)
        neurons=[]
        for subregion in subbrlist:
            ns = self.getNeuronListByProjectRegion(subregion[0])
            if len(ns)>0:
                neurons.extend(ns)
        return neurons

    def getNeuronListBySampleID(self,sampleid):
        url='http://'+self.ip+'/neuronbrowser/api/user/selectNeurons?id='+sampleid
        res=self.reconnect(url) #返回一个消息实体
        return  json.loads(res.text)

    def getNeuronPropertyByID(self,sampleid,neuronid):
        pathstr=self.localResourcePath+"/json/"+sampleid+'/'
        path = Path(pathstr)
        file = Path(pathstr+neuronid+'.json')
        if  file.exists():
            with open(file) as f:
                # print('exist ',pathstr+neuronid+'.json')
                swccontext=f.read()
                f.close()
                return json.loads(swccontext)
        else:
            Path(pathstr).mkdir(parents=True, exist_ok=True)
            url='http://'+self.ip+'/neuronbrowser/api/user/neuronProperty?sampleid='+sampleid+'&&neuronid='+neuronid
            res=self.reconnect(url)

            with open(pathstr+neuronid+'.json','w+') as f:
                #print('write ',pathstr+neuronid+'.json')
                swccontext=res.text[1:]
                swccontext=swccontext[:-1]
                swccontext = codecs.decode(swccontext,'unicode_escape')
                f.write(swccontext)
                f.close()
               
                try:
                    text=json.loads(swccontext)
                except json.JSONDecodeError as e:
                    os.remove(pathstr+neuronid+'.json')
                    print(pathstr+neuronid+'.json')
                    print(res.status_code)
                    print(res.json())
                    print(res.headers)
                    return json.loads(swccontext)
                return text
        pass
    
    
    def getPropertiesDF(self,neurons,savetocsv=False):
        propertyJson={}
        for neuron in neurons:
            propertyJson[neuron['sampleid']+'-'+neuron['name']]=self.getNeuronPropertyByID(neuron['sampleid'], neuron['name'])
        
        projectmat = pd.DataFrame()
        columns = []
        for neuron,property in propertyJson.items():
            items = property.items()
            neuronpropertydict = {}
            columns.append(neuron)
            for key, value in items:
                if type(value) ==dict:
                    for subkey, subvalue in value.items():
                        neuronpropertydict[str(key)+"."+str(subkey)] = subvalue
                elif type(value) ==list:
                    for i in value:
                        neuronpropertydict[str(key)+"."+str(value.index(i))] = str(i)
                elif str(key)!='somaregion':
                    neuronpropertydict[str(key)] = value

            neuronproperty = pd.DataFrame.from_dict(neuronpropertydict, orient='index').sort_index()
            projectmat = pd.concat([projectmat, neuronproperty], axis=1)
        # print(columns)
        projectmat.sort_index(axis = 0, ascending = True)
        projectmat.fillna(0, inplace = True)
        projectmat.index.name='property'
        projectmat.columns = columns
        projectmat=projectmat.reset_index()

        if savetocsv:
            projectmat.to_csv(self.localResourcePath+"/test.csv")
        return projectmat
        # pass

    def getNeuronsBySampleID(self,sampleid):
        neuronlist = self.getNeuronListBySampleID(sampleid)
        neuronswc=[]
        for neuron in neuronlist:
            neuronswc.append(self.getNeuronByID(sampleid,neuron['name']))
        return neuronswc

    def getNeuronTreeBySampleID(self,sampleid):
        neuronlist = self.getNeuronListBySampleID(sampleid)
        neurontrees=[]
        for neuron in neuronlist:
            neurontrees.append(self.getNeuronTreeByID(sampleid,neuron['name']))
        return neurontrees

    def getNeuronByID(self,sampleid,neuronid):
        pathstr=self.localResourcePath+"/swc/"+sampleid+'/'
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
            res=self.reconnect(url)
                
            with open(pathstr+neuronid,'w+') as f:
                print('write ',pathstr+neuronid)
                f.write(res.text)
                f.close()
                return res.text
        pass
    
    def getNeuronTreeByID(self,sampleid,neuronid):
        swc = self.getNeuronByID(sampleid,neuronid)
        tree = NeuronTree()
        tree.readSWC(swc)
        return tree
    
    def getRawNeuronTreeByID(self,sampleid,neuronid):
        info = self.getSampleInfo(sampleid)
        url = 'http://10.10.31.31/swc/newswc/'+info[0]['project_id']+'/'+sampleid+'/swc_raw/'+neuronid
        filename = '../resource/swc_raw/'+sampleid+'/'+neuronid
        self.downloadfile(url,filename)
        tree = NeuronTree()
        tree.readFile(filename)
        return tree

    def downloadfile(self,url,filename=None):
        if(not filename):                         #如果参数没有指定文件名
            filename=os.path.basename(url)          #取用url的尾巴为文件名
        Path(os.path.dirname(filename)).mkdir(parents=True, exist_ok=True)
        leng=1
        while(leng==1):
            torrent=requests.get(url)
            leng=len(list(torrent.iter_content(1024)))  #下载区块数
            if(leng==1):                                #如果是1 就是空文件 重新下载
                print(filename,' download failed and will download again',url)
                time.sleep(1)
            else:
                pass
            print(filename,' downloaded')
        with open(filename,'wb') as f:                
            for chunk in torrent.iter_content(1024):    #防止文件过大，以1024为单位一段段写入
                f.write(chunk)
        

    def getAnnotation(self):
        res,filepath=self.getFileFromServer('annotation_10_2017.nrrd')
        return res,filepath

    def getFileFromServer(self,filename):
        pathstr=self.localResourcePath+"/"+filename
        filepath = Path(pathstr)
        if  filepath.exists():
            return True,pathstr
        else:
            url='http://'+self.ip+'/bap/neuronVis/'+filename
            self.downloadfile(url,pathstr)
            return True,pathstr

    def getStructureMask(self,id):
        pathstr=self.localResourcePath+"/strcture/"
        filepathstr=pathstr+"structure_"+str(id)+".nrrd"
        path = Path(pathstr)
        path.mkdir(parents=True, exist_ok=True)
        filepath=Path(filepathstr)
        if  filepath.exists():
            return [True,filepathstr]
        else:
            url='http://'+self.ip+'/bap/neuronVis/allen-structure/'+"structure_"+str(id)+".nrrd"
            self.downloadfile(url,filepathstr)
            return [True,filepathstr]
        
    def getStructureMask25(self,id):
        pathstr=self.localResourcePath+"/strcture25/"
        filepathstr=pathstr+"structure_"+str(id)+".nrrd"
        path = Path(pathstr)
        path.mkdir(parents=True, exist_ok=True)
        filepath=Path(filepathstr)
        if  filepath.exists():
            return [True,filepathstr]
        else:
            url='http://download.alleninstitute.org/informatics-archive/current-release/mouse_ccf/annotation/ccf_2017/structure_masks/structure_masks_25/'+"structure_"+str(id)+".nrrd"
            self.downloadfile(url,filepathstr)
            return [True,filepathstr]

if __name__=="__main__":
    from scipy.cluster.hierarchy import linkage ,fcluster,fclusterdata,dendrogram
    from scipy import spatial

    import numpy as np
    from scipy.spatial import Delaunay
    import matplotlib.pyplot as plt

    iondata =IONData()
    # neuronlist=iondata.getNeuronListBySampleID('000002')
    # neuronlist=iondata.getNeuronListBySomaRegion('AI')
    info = iondata.getSampleInfo('221043')
    neuronlist=iondata.getNeuronListBySomaBrainRegion('PTLp')
    # print(AINeuronlist)
    # terminalPAGNeuronlist=iondata.getNeuronListByTerminalRegion('PAG')
    # projectPAGNeuronlist=iondata.getNeuronListByProjectRegion('SO')
    # print(projectPAGNeuronlist)

    prodf = iondata.getPropertiesDF(neuronlist,True)
    
    matData = prodf.values[:,1:].transpose()
    print(matData)

    # distance = spatial.distance.pdist(matData.astype(float))
    # linkresult = linkage(distance,method='average',metric='euclidean')
    # fcluster(linkresult,t=0.99,criterion='inconsistent',depth=2,R=None,monocrit=None)#这个需要先计算linkage，再出结果
    # print(linkresult)
    # dendrogram(linkresult,labels=prodf.columns[1:])
    # plt.xticks(fontsize=12,rotation = 30, ha = 'right')
    # plt.show()
    # # g= sns.clustermap(prodf)
    # swc = iondata.getNeuronByID('192106', '001.swc')
    # pro = iondata.getNeuronPropertyByID('192106', '001.swc')
    # iondata.getAnnotation()
    # loader = NeuronTree()
    # loader.readSWC(swc)
    # print(pro)
    pass