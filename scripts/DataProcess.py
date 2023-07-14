from database import database
from brain_area import BrainArea as BA
from Ntype import neuron_type
import pandas as pd
from info import *
from mergearea import *
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, dendrogram, set_link_color_palette,fcluster
from scipy import cluster
from scipy.stats import zscore
from sklearn import preprocessing
from sklearn.preprocessing import *
from neuronVis import IONData

ion = IONData()
nt = neuron_type()
ba = BA()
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

def getCableDataFrame(cable,neuron_id):
    data = pd.DataFrame(cable,index=[neuron_id])
    data = merge_DF(data,dct = inf.balists_superArea)
    return data


def merge_DF(data, dct=inf.balists_ENT):
    '''
    this function can transform the columns of a dataframe to another kind of columns according to the
    information in info.py, and the columns which have same names after transforming will be summed up
    '''
    col_name = []
    for i in data:
        a = merge_area(i, dct)
        if a == None:
            col_name.append(i)
        else:
            col_name.append(a)
    if 'unknow' in col_name:
        data.drop('unknow', axis=1, inplace=True)
        col_name.remove('unknow')
    data.columns = col_name
    data = data.T
    data[''] = col_name
    data = data.groupby('').sum()
    data = data.T
    return data


# 删除低于最大投射强度2%的数据
def filter(data, neuron, drop_col=0, filter_num=0.05):
    '''
    the parameter drop_col is a  column in a dataframe
    which contains the data you do not want to be filtered
    '''
    data = data.sort_values(by=neuron, ascending=False, axis=1)
    num = data.iloc[0, 0]
    check_num = num * filter_num
    drop_list = []

    if drop_col:
        for colunm in data:
            if data[colunm][neuron] < check_num and colunm != drop_col:
                drop_list.append(colunm)

    for i in drop_list:
        data.drop(i, axis=1, inplace=True)
    print(drop_list)
    return data

def getStdData(data):
    std_data = preprocessing.scale(data)
    std_data=std_data+abs(std_data.min())
    data=pd.DataFrame(std_data,index=data.index,columns=data.columns)
    return data


def getC_Idataframe(sampleid, neuronid, standardize=True):
    '''
    processing data downloaded from ION server, if you are not connecting to LAN, you will need a VPN

    '''
    neuronProperty = ion.getNeuronPropertyByID(sampleid, neuronid)
    area = neuronProperty['somaregion']
    if merge_area(area, dct=inf.balists_superArea) != 'ENT':
        return None

    somaPosition = 'right' if neuronProperty['somapoint'][2] > 5695 else 'left'

    if somaPosition == 'right':
        ipsiCable, contraCable = (neuronProperty['projectrightregion'], neuronProperty['projectleftregion'])
    else:
        ipsiCable, contraCable = (neuronProperty['projectleftregion'], neuronProperty['projectrightregion'])

    ipsidata = getCableDataFrame(ipsiCable, f"{sampleid}_{neuronid}")
    ipsidata.columns = [f"ipsi-{col}" for col in ipsidata.columns]

    contradata = getCableDataFrame(contraCable, f"{sampleid}_{neuronid}")
    contradata.columns = [f"contra-{col}" for col in contradata.columns]

    data = pd.concat([ipsidata, contradata], axis=1)

    if not data.empty:
        data = filter(data, f"{sampleid}_{neuronid}")
        return data