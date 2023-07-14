import importlib
importlib.invalidate_caches()

import os,sys,re
sys.path.append(r'../scripts')
from brain_area import *
from info import *
from mergearea import *
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.decomposition import PCA
from sklearn.cluster import  KMeans
from sklearn import preprocessing
from sklearn.preprocessing import *

from IONData import IONData
from SwcLoader import *

from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, dendrogram, set_link_color_palette,fcluster
from scipy import cluster 
from scipy.stats import zscore

ba=BrainArea()
inf=Info()
ion=IONData()



def search_areaList(area):
    all_level_list=[]
    for i in ba.all_lists:
        regions=[]
        for a in i:
            regions.append(a[-2])
        all_level_list.append(regions)
    for i in all_level_list:
        if area in i:
            print(i)

def merge_DF(data,dct = inf.superArea):
    col_name=[]
    if 'unknow' in  data.columns:
        data.drop('unknow',axis=1, inplace=True)
    for i in data:
        a=merge_area(i,dct)
        if a ==None:
            data.drop(i,axis=1, inplace=True)
        else:
            col_name.append(a)
    #if 'unknow' in  col_name:
        #data.drop('unknow',axis=1, inplace=True)
        #col_name.remove('unknow')
    data.columns=col_name
    data=data.T
    data['']=col_name
    data=data.groupby('').sum()
    data=data.T
    return data

# 删除低于最大投射强度2%的数据
def filter(data,neuron):
    data=data.sort_values(by =neuron,ascending=False,axis=1)
    #num = data.iloc[0,0]
    #check_num = num*0.05
    check_num = 100
    drop_list=[]
    
    for colunm in data:    
        if data[colunm][neuron] < check_num and colunm!='ipsi-ENT':
            drop_list.append(colunm)

    for i in drop_list:
        data.drop(i,axis=1,inplace=True)
    return data

def defineProjection(cable,terminal,neuron_id):
    cable=pd.DataFrame(cable,index=['cable'])
    terminal=pd.DataFrame(terminal,index=['terminal'])
    data=pd.concat([cable.T,terminal.T],axis=1)
    data.fillna(0,inplace=True)
    #print(data)
    proj_col=list(data[(data["cable"]>0)&(data["terminal"]>0)].index)
    proj_data = cable[proj_col]
    proj_data.index=[neuron_id]
    proj_data = filter(proj_data,neuron_id)
    return proj_data

def getStdData(data):
    std_data = preprocessing.scale(data)
    std_data=std_data+abs(std_data.min())
    data=pd.DataFrame(std_data,index=data.index,columns=data.columns)
    return data

def getMinMaxData(data):
    data=data.T
    scaler = MinMaxScaler()
    df_norm = pd.DataFrame(scaler.fit_transform(data),columns=data.columns,index=data.index)
    df_norm = df_norm.T
    return df_norm

def filter_columns(df,threshold=3):
    # 计算每列大于0的元素数目
    num_positive = df[df > 0].count()
    
    # 计算行数的1%
    #threshold = len(df) * 0.01
    
    # 获取需要删除的列名
    columns_to_drop = num_positive[num_positive < threshold].index
    
    # 删除列
    df_filtered = df.drop(columns_to_drop, axis=1)
    
    return df_filtered

def getC_Idataframe(sampleid, neuronid, merge=True, standardize=True):
    neuronProperty = ion.getNeuronPropertyByID(sampleid, neuronid)
    area = neuronProperty['somaregion']
    if merge_area(area, dct=inf.superArea) != 'ENT':
        return None

    somaPosition = 'right' if neuronProperty['somapoint'][2] > 5695 else 'left'
    
    if somaPosition == 'right':
        ipsiCable, contraCable = (neuronProperty['projectrightregion'], neuronProperty['projectleftregion'])
        ispiTerminal,contraTerminal = (neuronProperty['terminalrightregion'], neuronProperty['terminalleftregion'])
    else:
        ipsiCable, contraCable =(neuronProperty['projectleftregion'], neuronProperty['projectrightregion'])
        ispiTerminal,contraTerminal = (neuronProperty['terminalleftregion'], neuronProperty['terminalrightregion'])

    if merge == True:
        ipsidata = merge_DF(filter(defineProjection(ipsiCable,ispiTerminal,f"{sampleid}_{neuronid}"),f"{sampleid}_{neuronid}"),dct=inf.superArea)
        ipsidata.columns = [f"ipsi-{col}" for col in ipsidata.columns]

        contradata= merge_DF(defineProjection(contraCable,contraTerminal,f"{sampleid}_{neuronid}"),dct=inf.superArea)
        contradata.columns = [f"contra-{col}" for col in contradata.columns]

        data = pd.concat([ipsidata, contradata], axis=1)

        #if not data.empty:
            #data = filter(data, f"{sampleid}_{neuronid}")
        return data
    
    else:
        ipsidata = defineProjection(ipsiCable,ispiTerminal,f"{sampleid}_{neuronid}")
        ipsidata.columns = [f"ipsi-{col}" for col in ipsidata.columns]

        contradata= defineProjection(contraCable,contraTerminal,f"{sampleid}_{neuronid}")
        contradata.columns = [f"contra-{col}" for col in contradata.columns]

        data = pd.concat([ipsidata, contradata], axis=1)
        return data