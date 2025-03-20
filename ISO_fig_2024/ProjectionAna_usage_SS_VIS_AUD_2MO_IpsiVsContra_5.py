# -*- coding: utf-8 -*-
"""
Created on Thu Apr 11 15:12:56 2024

@author: pc
"""
import sys,os,inspect,copy
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")
import ProjectionAna as PA
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
from scipy.stats.stats import pearsonr
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from scipy.cluster import hierarchy
import Visual as nv
import json
import GeometryAdapter
import BrainRegion as BR 
br = BR.BrainRegion()
br.praseJson()
pa_0 = PA.ProjectionAna()
pa_1 = PA.ProjectionAna()
import tensorflow as tf
import pickle
from tqdm import tqdm
import NeuronProcess
from scipy.stats import stats
import NeuronListID as NLID
nlID = NLID.NeuronListID()
from collections import Counter
import RenderEdges
re = RenderEdges.RenderEdges()
import IONData
iondata = IONData.IONData()
import Flatmap
flatenPara = Flatmap.createSurfaceGraph()
import cv2
from skimage import draw, io, filters
import plotly.express as pex
import SankeyDiagram as sd
import KDEFlatmap as KF
from scipy.stats import zscore
import time


def distance_(p1,p2):
    try:
        return ((p1[0]-p2[0])**2+(p1[1]-p2[1])**2+(p1[2]-p2[2])**2)**0.5
    except:
        return ((p1.x-p2.x)**2+(p1.y-p2.y)**2+(p1.z-p2.z)**2)**0.5

def distance_2(p1,p2):
    return ((p1[0]-p2[0])**2+(p1[1]-p2[1])**2)**0.5

layer = [120, 400, 570, 850, 1200] # in micron, SS results employing ../neuronVis/LayerThickness.py
layerName = ['L1','L2/3','L4','L5','L6']

regionColor_all_vs = [ [[0.8,0.3,0],[1,0.7,0.2]],[[0.0,0.6,0.0],[0.4,1,0.4]],[[0,0.3,0.8],[0.2,0.7,1]] ]
regionNameColor_all = [ ['SS',[1,0.5,0]],['VIS',[0.2,0.8,0.2]],['AUD',[0,0.5,1]] ]
cmap = ['darkorange','limegreen','dodgerblue']
regionName_all = 'SS_VIS_AUD'
regionNameColor_t = pa_0.setTargetRegion('MO',color = [0.5, 0.5, 0.5])
thresholdNum = 5
thresholdNum_ = 2
prop_ = 'terminal'
pa = copy.deepcopy(pa_0)

# In[0-0]
dirName = '../resource/2024_Ana_1/'+'SS_VIS_AUD_2_'+regionNameColor_t[0]+'_IpsiVsContra_20241211/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
# In[0-1] get ipsi/contra terminal num
# ipsi_mean = []
# contra_mean = []
# df_all = []
# nList_all = []
# for ii in range(3):
#     pa = copy.deepcopy(pa_0)
#     regionNameColor_s = pa.setSourceRegion(regionNameColor_all[ii][0],regionNameColor_all[ii][1])
#     neuronList = pa.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=thresholdNum,prop_=prop_)
#     pa.getParentbr(['MO'])
#     df_ = pa.getTargetProperty(prop_=prop_)
#     df_all.append(df_)
#     nList_all.append(pa.nList)
#     ipsi_ = df_.iloc[0,:]
#     contra_ = df_.iloc[1,:]
#     ipsi_mean.append(ipsi_.mean())
#     contra_mean.append(contra_.mean())

# with open((dirName+'neuronList_terminalNum.pkl'), 'wb') as f:
#     pickle.dump((nList_all,df_all,ipsi_mean,contra_mean), f) 

with open((dirName[:-9]+'20240411/neuronList_terminalNum.pkl'), 'rb') as f:
    nList_all,df_all,ipsi_mean,contra_mean = pickle.load(f)

# In[7-5] relationship with the classification
with open(('../resource/2024_Ana_1/IT_classification.pkl'), 'rb') as result_file:
    IT_classi = pickle.load(result_file)
with open(('../resource/2024_Ana_1/PT_classification.pkl'), 'rb') as result_file:
    PT_classi = pickle.load(result_file)
with open(('../resource/2024_Ana_1/CT_classification.pkl'), 'rb') as result_file:
    CT_classi = pickle.load(result_file)
    
# In[7-5-1]
nL__ = []
for c_ in tqdm(IT_classi):
    nID = IT_classi[c_]
    nL_ = nlID.ID2List(nID,sampleidRange=[0,6],neuronidRange=[6,9])
    nL_ = nlID.listAddInfo( nL_,neuronType='IT',classi=c_[:3]+'{:0>2d}'.format(eval(c_[3:])) )
    nL__.extend(nL_)
for c_ in tqdm(PT_classi):
    nID = PT_classi[c_]
    nL_ = nlID.ID2List(nID,sampleidRange=[0,6],neuronidRange=[6,9])
    nL_ = nlID.listAddInfo( nL_,neuronType='PT',classi=c_[:3]+'{:0>2d}'.format(eval(c_[3:])) )
    nL__.extend(nL_)
for c_ in tqdm(CT_classi):
    nID = CT_classi[c_]
    nL_ = nlID.ID2List(nID,sampleidRange=[0,6],neuronidRange=[6,9])
    nL_ = nlID.listAddInfo( nL_,neuronType='CT',classi=c_[:3]+'{:0>2d}'.format(eval(c_[3:])) )
    nL__.extend(nL_)

with open((dirName[:-17]+'all_neuron_classification.pkl'), 'wb') as f:
    pickle.dump(nL__, f) 

# In[7-5-2]
nType = []
classification = []
neurons = [item for sublist in nList_all for item in sublist]
jj = 0
for n in tqdm(neurons):
    ii = 0
    for ns in nL__:
        if n['sampleid'] == ns['sampleid'] and n['name'] == ns['name']:
            nType.append(ns['newType'])
            classification.append(ns['classification'])
            break
        ii += 1
        if ii >= len(nL__):
            nType.append('')
            classification.append(0)
    jj += 1

modality = [0]*len(nList_all[0])+[1]*len(nList_all[1])+[2]*len(nList_all[2])

df = pd.DataFrame(neurons)
df['nType'] = nType
df['Classification'] = classification
df['Modality'] = modality

# In[7-5-4] bar plot
colors_ = sns.color_palette("hsv",85)
colors = []
jj = 0
for c in colors_:
    if jj%3 == 0:
        colors.append(c)
    jj += 1
jj = 0
for c in colors_:
    if jj%3 == 1:
        colors.append(c)
    jj += 1
jj = 0
for c in colors_:
    if jj%3 == 2:
        colors.append(c)
    jj += 1

data_ = copy.deepcopy(df)
data_ = data_.loc[data_['Classification'] != 0]
data_pct = data_.groupby('Modality')['Classification'].value_counts(normalize=True).mul(100).rename('Percent').reset_index()
data_pct = data_pct.T.sort_values(by=['Classification','Modality'],ascending=True,axis = 1).T

fig1 = plt.figure(figsize=(2,3))
# sns.barplot(x='Module', y='Percent', hue='Classification', data=data_pct, palette="hsv")
# plt.ylabel("Percentage (%)")
# fig1.savefig(dirName5+'classi_precentage.pdf')
df_ = data_pct.T.sort_values(by=['Modality','Classification'],ascending=True,axis = 1).T
bottom = np.zeros(3)
for ii in df_.index:
    ser_ = df_.loc[ii]
    if 'IT' in ser_['Classification']:
        colorInd = int(ser_['Classification'][-2:])-1
    elif 'CT' in ser_['Classification']:
        colorInd = int(ser_['Classification'][-2:])+69-1
    else:
        colorInd = int(ser_['Classification'][-2:])+71-1
    plt.bar(ser_['Modality'],ser_['Percent'],bottom=bottom[int(ser_['Modality'])],color=colors[colorInd],label=ser_['Classification'])
    bottom[int(ser_['Modality'])] += ser_['Percent']
    
plt.legend(title='Classification')
plt.ylabel("Percentage (%)")
plt.xticks(ticks=[0,1,2],labels=["SS","VIS","AUD"])
fig1.savefig(dirName+'classi_precentage_1.pdf')

# In[7-5-5] bar plot
# data_ = copy.deepcopy(dfT_1T)
# data_ = data_.loc[data_['Classification'] != 0]
data_pct = data_.groupby('nType')['Classification'].value_counts(normalize=True).mul(100).rename('Percent').reset_index()
data_pct = data_pct.T.sort_values(by=['Classification','nType'],ascending=True,axis = 1).T

fig1 = plt.figure(figsize=(2,3))
# sns.barplot(x='nType', y='Percent', hue='Classification', data=data_pct, palette="hsv")
# plt.ylabel("Percentage (%)")
# fig1.savefig(dirName5+'type_precentage.pdf')
df_ = data_pct.T.sort_values(by=['nType','Classification'],ascending=True,axis = 1).T
bottom = np.zeros(3)
for ii in df_.index:
    ser_ = df_.loc[ii]
    if 'IT' in ser_['Classification']:
        colorInd = int(ser_['Classification'][-2:])-1
        xTick = 2
    elif 'CT' in ser_['Classification']:
        colorInd = int(ser_['Classification'][-2:])+69-1
        xTick = 1
    else:
        colorInd = int(ser_['Classification'][-2:])+71-1
        xTick = 3
    plt.bar(xTick,ser_['Percent'],bottom=bottom[int(xTick)-1],color=colors[colorInd],label=ser_['Classification'])
    bottom[xTick-1] += ser_['Percent']
    
plt.legend(title='Classification')
plt.ylabel("Percentage (%)")
plt.xticks(ticks=[1,2,3],labels=["CT","IT","PT"])
fig1.savefig(dirName+'type_precentage_1.pdf')

# In[1] bar plot
fig1 = plt.figure(figsize=(6,3))
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.4
for ii in range(3):
    ax1.bar(x=ii-0.5*bar_width,height=np.array(ipsi_mean[ii]),width=bar_width
            ,label=regionNameColor_all[ii][0]+'_ipsi',color=regionColor_all_vs[ii][0])
    ax1.bar(x=ii+0.5*bar_width,height=np.array(contra_mean[ii]),width=bar_width
            ,label=regionNameColor_all[ii][0]+'_contra',color=regionColor_all_vs[ii][1])
plt.xticks(range(3), [regionNameColor_all[0][0],regionNameColor_all[1][0],regionNameColor_all[2][0]])
plt.ylabel('Mean terminal number')
# plt.title('p = {:.3f} {:.3f} {:.3f} (Fisher exact test)'.format(p0,p1,p2))
plt.legend()
plt.savefig(dirName+'barGraph_SS_VIS_AUD_2_MO_ipsiVsContra_terminalNum.pdf',format='pdf')

# In[2-1] cre analysis
colorSet = ['grey','darkred','r','lightcoral','orange','gold','darkgreen','limegreen','cyan','b']
# num_all = []
# value_counts_all = []
# nList_all_ = []
# for ii in range(3)[:]:
#     nList = nList_all[ii]
#     nList = nlID.listAddInfo(nList)
#     nList_all_.append(nList)
#     # mouseline = []
#     # genelayer = []
#     # for n_ in nList:
#     #     mouseline.append(n_['mouseline'])
#     #     genelayer.append(n_['genelayer'])
#     # # mouseline_set = sorted(set(mouseline))
#     # df_ = df_all[ii]
#     # df_T = df_.T
#     # df_T['Cre'] = mouseline
#     # df_T['Layer'] = genelayer
#     # df_T = df_T.sort_values(by=['Layer','Cre'],ascending=True,axis = 0)
#     # num_ = df_T.shape[0]
#     # num_all.append( num_ )
    
#     # # cre_ = list(set(df_T['Cre']))
#     # # cre_.sort(key=list(df_T['Cre']).index)    
    
#     # counter_ = Counter(df_T['Cre'])
#     # cre_ = list(counter_)
#     # count_ = counter_.values()
    
#     # fig = plt.figure(figsize=(3, 3))
#     # plt.pie(count_,labels=cre_,autopct='%1.1f%%',colors=colorSet)
#     # plt.axis('equal')
#     # plt.title(('{} projecting to MO ({} neurons)').format(regionNameColor_all[ii][0],num_))
#     # fig.savefig(dirName+'pieGraph_{}_2_MO_crePercentage.pdf'.format(regionNameColor_all[ii][0]),format='pdf')
    
#     # value_counts = pd.DataFrame(count_)
#     # value_counts.set_index(pd.Index(cre_),inplace=True)
    
#     # # value_counts = df_T['Cre'].value_counts(normalize=True) * 100
#     # # value_counts = value_counts.sort_index(ascending=True,axis = 0)
#     # value_counts_all.append( value_counts )
    
# with open((dirName+'nList_all_.pkl'), 'wb') as f:
#     pickle.dump(nList_all_, f) 

with open((dirName[:-9]+'20240411/nList_all_.pkl'), 'rb') as f:
    nList_all_ = pickle.load(f)
    
# In[2-2] remove c57
for ii in range(3)[:]:
    nList = nList_all_[ii]
    mouseline = []
    genelayer = []
    for n_ in nList:
        mouseline.append(n_['mouseline'])
        genelayer.append(n_['genelayer'])
    df_ = df_all[ii]
    df_T = df_.T
    df_T['Cre'] = mouseline
    df_T['Layer'] = genelayer
    df_T = df_T.sort_values(by=['Layer','Cre'],ascending=True,axis = 0)
    num_ = df_T.shape[0]
    
    counter_ = Counter(df_T['Cre'])
    cre_ = list(counter_)
    count_ = list(counter_.values())
    
    pa_1.setSourceRegion(regionNameColor_all[ii][0])
    neuronList = pa_1.getNeuronList()
    nList = nlID.listAddInfo(neuronList)
    df__ = pd.DataFrame(nList)
    df__ = df__.sort_values(by=['genelayer','mouseline'],ascending=True,axis = 0)    
    counter__ = Counter(df__['mouseline'])
    count_total = []
    for cre__ in cre_:
        count_total.append(counter__[cre__])
    
    fig = plt.figure(figsize=(3, 3))
    plt.pie(np.array(count_[1:])/np.array(count_total[1:]),labels=cre_[1:],autopct='%1.1f%%',colors=colorSet[1:])
    plt.axis('equal')
    plt.title(('{} projecting to MO ({} neurons)').format(regionNameColor_all[ii][0],num_-count_[0]))
    fig.savefig(dirName+'pieGraph_{}_2_MO_crePercentage_rmC57_normalized.pdf'.format(regionNameColor_all[ii][0]),format='pdf')
    
# In[3] terminal layer analysis
for ii in range(3)[0:3]:
    # # pa.getTargetRegion(neuronList=nList_all_[ii],st_level=11,root='MO',higherLevel=False)
    # # df_ = pa.getTargetProperty(prop_=prop_)
    # pa = copy.deepcopy(pa_0)
    # pa.getSomaDepth(neuronList=nList_all_[ii])
    # pa.getEndPosition()
    # endD = pa.getEndDepth()
    # endP = pa.endPosition
    # somaD = pa.somaDepth
    # somaP = pa.somaPosition
    # somaRegion = pa.somaRegion
    # nList = pa.nList
    
    with open(dirName[:-9]+('20240411/{}_2_MO_somaD_endP_endD_somaP_somaRegion_nList.pkl').format(regionNameColor_all[ii][0]), 'rb') as f:
        somaD,endP_,endD,somaP_,somaRegion,nList = pickle.load(f)
    jj = 0
    endD_ipsi = [];    endD_contra = []
    somaD_ipsi = [];    somaD_contra = []
    # endP_ = [];     somaP_ = []
    for points in endP_:
        contra_Tag = False
        ipsi_Tag = False
        # somaP_.append(somaP[jj].xyz)
        # endP__ = []
        kk = 0
        for p in points:
            # endP__.append(p.xyz)
            if p[2] < 5700:
                endD_contra.append(endD[jj][kk])
                contra_Tag = True
            else:
                endD_ipsi.append(endD[jj][kk])
                ipsi_Tage = True                    
            kk += 1
            
        if contra_Tag:
            somaD_contra.append(somaD[jj])
            if ipsi_Tage:
                somaD_ipsi.append(somaD[jj])
        else:
            somaD_ipsi.append(somaD[jj])
        # endP_.append(endP__)
        jj += 1
    
    # with open((dirName+'{}_2_MO_somaD_endP_endD_somaP_somaRegion_nList.pkl').format(regionNameColor_all[ii][0]), 'wb') as f:
    #     pickle.dump((somaD,endP_,endD,somaP_,somaRegion,nList), f)
            
    fig = plt.figure(figsize=(1, 3))
    ax1 = fig.add_subplot(1, 1, 1)  
    data = pd.DataFrame(endD_ipsi, columns=['Depth'])
    ax1 = sns.kdeplot( data=data,y='Depth',shade=None,color=regionColor_all_vs[ii][0]
                      ,label=('Ipsi. ({} neurons)').format(len(somaD_ipsi)) )
    # plt.scatter(-0.0008*np.ones(len(somaD_ipsi)), somaD_ipsi,c=regionColor_all_vs[ii][0],s=1)
    data = pd.DataFrame(endD_contra, columns=['Depth'])
    ax1 = sns.kdeplot( data=data,y='Depth',shade=None,color=regionColor_all_vs[ii][1]
                      ,label=('Contra. ({} neurons)').format(len(somaD_contra)) )
    # plt.scatter(-0.0004*np.ones(len(somaD_contra)), somaD_contra,c=regionColor_all_vs[ii][1],s=1)
    ax1.set_ylabel("Depth ($\mu$m)")  
    ax1.set_ylim([0,1250])
    ax1.invert_yaxis()    
    ax1.set_xlim([-0.001,0.008])
    ax1.set_title(regionNameColor_all[ii][0]+' projecting to '+regionNameColor_t[0])
    ax1.legend()
    fig.savefig(dirName+'kdeplot_{}_2_MO_terminal_{}.pdf'.format(regionNameColor_all[ii][0],len(somaP_)),format='pdf')
    
    fig = plt.figure(figsize=(1, 3))
    ax1 = fig.add_subplot(1, 1, 1)  
    data = pd.DataFrame(somaD_ipsi, columns=['Depth'])
    ax1 = sns.kdeplot( data=data,y='Depth',shade=None,color=regionColor_all_vs[ii][0]
                      ,label=('Ipsi. ({} neurons)').format(len(somaD_ipsi)) )
    # plt.scatter(-0.0008*np.ones(len(somaD_ipsi)), somaD_ipsi,c=regionColor_all_vs[ii][0],s=1)
    data = pd.DataFrame(somaD_contra, columns=['Depth'])
    ax1 = sns.kdeplot( data=data,y='Depth',shade=None,color=regionColor_all_vs[ii][1]
                      ,label=('Contra. ({} neurons)').format(len(somaD_contra)) )
    # plt.scatter(-0.0004*np.ones(len(somaD_contra)), somaD_contra,c=regionColor_all_vs[ii][1],s=1)
    ax1.set_ylabel("Depth ($\mu$m)")  
    ax1.set_ylim([0,1250])
    ax1.invert_yaxis()    
    ax1.set_xlim([-0.001,0.008])
    ax1.set_title(regionNameColor_all[ii][0]+' projecting to '+regionNameColor_t[0])
    ax1.legend()
    fig.savefig(dirName+'kdeplot_{}_2_MO_soma_{}.pdf'.format(regionNameColor_all[ii][0],len(somaP_)),format='pdf')

# In[4] soma region analysis
for ii in range(3)[0:1]:
    with open((dirName+'{}_2_MO_somaD_endP_endD_somaP_somaRegion_nList.pkl').format(regionNameColor_all[ii][0]), 'rb') as f:
        somaD,endP_,endD,somaP_,somaRegion,nList = pickle.load(f)
    somaRegion_ = []
    for regi in somaRegion:
        if regionNameColor_all[ii][0] in regi:
            somaRegion_.append(regi)
    counter_ = Counter(sorted(somaRegion_))
    cre_ = list(counter_)
    # cre_[0],cre_[1] = cre_[1],cre_[0] # _____________________need to manually adjust_____________________________AUD
    # cre_[0],cre_[1],cre_[4] = cre_[4],cre_[0],cre_[1] # _____________________need to manually adjust_____________________________VIS
    count_ = list( counter_.values() )
    # count_[0],count_[1] = count_[1],count_[0]# _____________________need to manually adjust_____________________________AUD
    # count_[0],count_[1], count_[4] = count_[4], count_[0],count_[1]# _____________________need to manually adjust____________________________VIS
    
    num_ = []
    for regi in cre_:
        pa_1.setSourceRegion(regi)
        neuronList = pa_1.getNeuronList()
        num_.append(len(neuronList))
    
    fig = plt.figure(figsize=(3, 3))
    plt.pie(np.array(count_)/np.array(num_),labels=cre_,autopct='%1.1f%%',colors=colorSet[1:])
    plt.axis('equal')
    plt.title(('{} projecting to MO ({} neurons)').format(regionNameColor_all[ii][0],len(somaRegion_)))
    fig.savefig(dirName+'pieGraph_{}_2_MO_somaRegion_normalized.pdf'.format(regionNameColor_all[ii][0]),format='pdf')

# In[4-1] flatmap
with open(('../resource/2024_Ana_1/SS_VIS_AUD_2_TH_20240522/neuronList_SS_VIS_AUD.pkl'), 'rb') as result_file:
    neuronList_SS,neuronList_SS2TH,neuronList_SS2RT,neuronList_VIS,neuronList_VIS2TH,neuronList_VIS2RT,\
        neuronList_AUD,neuronList_AUD2TH,neuronList_AUD2RT = pickle.load(result_file) 
nList_all__ = [neuronList_SS, neuronList_VIS, neuronList_AUD]

for ii in range(3)[0:3]:    
    # pa = copy.deepcopy(pa_0)
    # somaP_total,_ = pa.getSomaPosition(neuronList=nList_all__[ii])    
    # pa.p2d(somaP_total)
    # position = pa.pointOut20
    # flattened_position_total=[]
    # for p in position:
    #     flattened_position_total.append(Flatmap.map2Flatmap(flatenPara,np.array(p)*2,findNearest=True))
        
    # with open((dirName[:-9]+'20240411/{}_2_MO_somaD_endP_endD_somaP_somaRegion_nList.pkl').format(regionNameColor_all[ii][0]), 'rb') as f:
    #     somaD,endP_,endD,somaP_,somaRegion,nList = pickle.load(f)
    
    # pa.p2d(somaP_)
    # position = pa.pointOut20
    # flattened_position=[]
    # for p in position:
    #     flattened_position.append(Flatmap.map2Flatmap(flatenPara,np.array(p)*2,findNearest=True))
    # # flatmapedge=cv2.imread('../resource/flatmapedge.png',1) # 20 um
    # # for p in flattened_position:
    # #     if p:
    # #         cv2.circle(flatmapedge, (int(p[0]), int(p[1])),4,np.array(regionNameColor_all[ii][1])*255,-1)
        
    # # for endP__ in endP_:
    # #     pa.p2d(endP__)
    # #     position = pa.pointOut20
    # #     flattened_position=[]
    # #     for p in position:
    # #         flattened_position.append(Flatmap.map2Flatmap(flatenPara,np.array(p)*2,findNearest=True))
    # #     for p in flattened_position:
    # #         if p:
    # #             cv2.circle(flatmapedge, (int(p[0]), int(p[1])),4,255-np.array(regionNameColor_all[1][1])*255,-1)
    
    # # fig1 = plt.figure()
    # # plt.imshow(flatmapedge)
    # # plt.box(on=False)
    # # plt.xticks(ticks=[])
    # # plt.yticks(ticks=[])
    # # plt.savefig((dirName+regionNameColor_all[ii][0]+'_{:0>3d}soma_end_flatmap.pdf').format(len(somaP_)),format='pdf' )
    
    # with open(dirName+'flattened_somaP_{}.pkl'.format(regionNameColor_all[ii][0]), 'wb') as f:
    #     pickle.dump((flattened_position_total,flattened_position), f) 
    
    with open(dirName[:-9]+'20240605/flattened_somaP_{}.pkl'.format(regionNameColor_all[ii][0]), 'rb') as f:
        flattened_position_total,flattened_position = pickle.load(f)
        
    a = np.array(flattened_position).astype(int)
    b = np.array(flattened_position_total).astype(int)    
    img0 = io.imread('../resource/flatmapedge2.png')
    # # In[4-2] flatmap
    r_ = 5
    size_ = [10,10]
        
    img1 = copy.deepcopy(img0)
    img1[:] = 255
    for p1 in a:
        num_ = 0
        for p2 in b:
            if distance_2(p1,p2) < r_:
                num_ += 1
        if num_ > 0:
            img1[ p1[1]-size_[1]:p1[1]+size_[1]+1,p1[0]-size_[0]:p1[0]+size_[0]+1,: ] =\
                255/num_*np.array(regionNameColor_all[ii][1])
            
    img2 = filters.gaussian(img1,sigma=5)
    img3 = img0 + img2*255
    img3[img3<255] = 255
    io.imsave(dirName+regionNameColor_all[ii][0]+'_{:0>4d}soma_gaussian_flatmap.png'.format(len(somaP_)),img3)

# In[4-2]
r_ = 10
size_ = [10,10]
img0 = io.imread('../resource/flatmapedge2.png')
img2 = copy.deepcopy(img0)
img2[:] = 0
img2 = img2.astype('float64')

for ii in range(3)[0:]:
    with open(dirName+'flattened_somaP_{}.pkl'.format(regionNameColor_all[ii][0]), 'rb') as f:
        flattened_position_total,flattened_position = pickle.load(f)
    a = np.array(flattened_position).astype(int)
    b = np.array(flattened_position_total).astype(int)

    img1 = copy.deepcopy(img0)
    img1[:] = 255
    img1 = img1.astype('float64')
    for p1 in a:
        num_ = 0
        num_1 = 0
        for p2 in b:
            if distance_2(p1,p2) < r_:
                num_ += 1
        for p3 in a:
            if distance_2(p1,p3) < r_:
                num_1 += 1
        if num_ > 0:
            arr_ = img1[ p1[1]-size_[1]:p1[1]+size_[1]+1,p1[0]-size_[0]:p1[0]+size_[0]+1,: ]
            color_ = 255*num_1/num_*np.array(regionNameColor_all[ii][1])
            for jj in range(arr_.shape[0]):
                for kk in range(arr_.shape[1]):
                    if arr_[jj,kk,:].sum() == 255*3:
                        img1[ p1[1]-size_[1]+jj,p1[0]-size_[0]+kk,: ] = color_
                    else:
                        img1[ p1[1]-size_[1]+jj,p1[0]-size_[0]+kk,: ] = np.mean( np.array([arr_[jj,kk,:],color_]),axis=0 )
            
    img2 += 1-filters.gaussian(img1,sigma=5)/255
    
img2[img2>1] = 1
img2 = 1 - img2
img3 = img0 + img2*255
img3[img3<255] = 255
io.imsave(dirName+regionName_all+'_soma_gaussian_flatmap_1.png',img3)

# In[4-3] ked
mask0 = io.imread('../resource/flatmap32_1.tif',as_gray=True)
SS_label = [558,981,1030,878,450,1006,182305696,873] #['SSp-n', 'SSp-bfd', 'SSp-ll', 'SSp-m', 'SSp-ul', 'SSp-tr', 'SSp-un','SSs']
VIS_label = [1074,281,421,593,750,805,312782592,312782624] #['VISal', 'VISam', 'VISl', 'VISp', 'VISpl', 'VISpm', 'VISli', 'VISpor']
AUD_label = [527,735,696,959] #['AUDd', 'AUDp', 'AUDpo', 'AUDv']
def getMask(mask0,label):    
    mask_ = copy.deepcopy(mask0)
    mask_[mask_ == 0] = 1
    for val_ in label:
        mask_[mask_ == val_] = 0
    mask_[mask_ > 0 ] = 1
    mask_ = 1 - mask_
    return mask_
mask_SS = getMask(mask0,SS_label)
mask_VIS = getMask(mask0,VIS_label)
mask_AUD = getMask(mask0,AUD_label)
fig1 = plt.figure()
plt.imshow(mask_AUD+mask_VIS+mask_SS)

mask_all = [mask_SS,mask_VIS,mask_AUD]

# In[4-3-1]
r_ = 10
img0 = io.imread('../resource/flatmapedge2.png')
img1 = copy.deepcopy(img0)
img1[:] = 255

img3_all = 0
for ii in range(3)[0:3]:
    with open(dirName[:-9]+'20240605/flattened_somaP_{}.pkl'.format(regionNameColor_all[ii][0]), 'rb') as f:
        flattened_position_total,flattened_position = pickle.load(f)
    
    weights = []
    for p1 in flattened_position:
        num_ = 0
        num_1 = 0
        for p2 in flattened_position_total:
            if distance_2(p1,p2) < r_:
                num_ += 1
        for p3 in flattened_position:
            if distance_2(p1,p3) < r_:
                num_1 += 1
        if num_ > 0:
            weights.append(num_1/num_)
        else:
            weights.append(0)
    P_ = np.array(flattened_position)
    fig1 = plt.figure(figsize=(7.5,7.5),dpi=100,constrained_layout=False)
    plt.subplots_adjust(left=0,bottom=0,right=1,top=1,wspace=1,hspace=1)
    plt.imshow(img1,zorder=1)
    g = sns.kdeplot(P_[:,0],P_[:,1],weights=weights,fill=True,color=cmap[ii],
                common_norm=True,thresh=0.0005,cumulative=False,zorder=2)
    plt.box(on=False)
    plt.xticks(ticks=[])
    plt.yticks(ticks=[])
    plt.savefig(dirName+regionNameColor_all[ii][0]+'_soma_density_kedplot_flatmap.png')
    img2 = io.imread(dirName+regionNameColor_all[ii][0]+'_soma_density_kedplot_flatmap.png')
    img3 = cv2.resize(img2[:,:,:3],[1500,1500])
    mask = copy.deepcopy(img3)
    for jj in range(img3.shape[2]):
        mask[:,:,jj] = mask_all[ii]
    img3 = img3*mask
    io.imsave(dirName+regionNameColor_all[ii][0]+'_soma_density_kedplot_flatmap.png',img3)
    img3_all += img3
img4 = copy.deepcopy(img3_all)
mask_sum = 0
for jj in range(len(mask_all)):
    mask_sum += mask_all[jj]
mask_sum[mask_sum>1] = 1
mask_ = copy.deepcopy(img0)
for jj in range(img0.shape[2]):
    mask_[:,:,jj] = mask_sum
img4 = img4 + img0*(1-mask_)
img4[img0 == 0] = 0
io.imsave(dirName+regionName_all+'_soma_density_kedplot_flatmap.png',img4)



# In[5] symmetry analysis
dirName2 = dirName+'symmetryAna/'
if not os.path.exists(dirName2):
    os.mkdir(dirName2)
    
for ii in range(3)[:]:
    with open((dirName+'{}_2_MO_somaD_endP_endD_somaP_somaRegion_nList.pkl').format(regionNameColor_all[ii][0]), 'rb') as f:
        somaD,endP_,endD,somaP_,somaRegion,nList = pickle.load(f)
    overlap_ = []
    nList_bi = []
    jj = 0
    for points in endP_:
        endP_contra = [];   endP_ipsi = []
        for p in points:
            if p[2] < 5700:
                p[2] = 11400 - p[2]
                endP_contra.append(p)
            else:
                endP_ipsi.append(p)
        if endP_contra and endP_ipsi:
            if len(endP_contra) >= thresholdNum and len(endP_ipsi) >= thresholdNum:
                density_contra = NeuronProcess.densityEstimation3D( np.array(endP_contra) )
                density_ipsi = NeuronProcess.densityEstimation3D( np.array(endP_ipsi) )
                overlap_.append(NeuronProcess.getOverlap(density_contra, density_ipsi))
                nList_bi.append(nList[jj])
        jj += 1
    with open((dirName2+'{}_2_MO_overlap_nList_bi_.pkl').format(regionNameColor_all[ii][0]), 'wb') as f:
        pickle.dump((overlap_,nList_bi), f) 
        
# In[5-1] 
for ii in range(3)[0:1]:
    with open((dirName2+'{}_2_MO_overlap_nList_bi_.pkl').format(regionNameColor_all[ii][0]), 'rb') as f:
        overlap_,nList_bi = pickle.load(f) 
        
    fig = plt.figure(figsize=(3, 3))
    h = plt.hist(overlap_,bins=10,color=regionNameColor_all[ii][1],log=True)
    plt.title(('{} projecting to MO').format(regionNameColor_all[ii][0]))
    plt.xlabel('Symmetry')
    plt.ylabel('The number of neurons')
    fig.savefig(dirName2+'histPlot_{}_2_MO_overlap.pdf'.format(regionNameColor_all[ii][0]),format='pdf')
    
    jj = 0
    for neuron in nList_bi:
        if overlap_[jj] > 0.4:
            pngName = neuron['sampleid']+'_'+neuron['name']
            neuronvis = nv.neuronVis((800,600))
            neuronvis.addRegion(regionNameColor_all[ii][0],[(0.5,0.5,0.5)])
            neuronvis.addRegion(regionNameColor_t[0],[(0.5,0.5,0.5)])
            neuronvis.addNeuronByID(neuron['sampleid'], neuron['name'],somaColor=1-np.array(regionNameColor_all[ii][1])
                                    ,axonColor=regionNameColor_all[ii][1],somaHide=False,mirrorToRight=True
                                    ,axonHide=False,dendriteHide=True)
            neuronvis.render.setBackgroundColor([1,1,1])
            neuronvis.render.setLineWidth(3)
            re.save3View(dirName,pngName,15000,neuronvis)
            neuronvis.render.run()
            neuronvis.render.savepng(dirName2+'manual_'+pngName+'.png')
            neuronvis.render.closeWindow()
        jj += 1
        
# In[5-2] centroid
def centroid(points):
    centroid=np.array([0,0,0])
    for p in points:
        centroid[0]=centroid[0]+p[0]
        centroid[1]=centroid[1]+p[1]
        centroid[2]=centroid[2]+p[2]
    centroid=centroid/len(points)
    return centroid

for ii in range(3)[:]:
    with open((dirName[:-9]+'20240411/{}_2_MO_somaD_endP_endD_somaP_somaRegion_nList.pkl').format(regionNameColor_all[ii][0]), 'rb') as f:
        somaD,endP_,endD,somaP_,somaRegion,nList = pickle.load(f)
    dist_ = []
    nList_bi = []
    jj = 0
    for points in endP_:
        endP_contra = [];   endP_ipsi = []
        for p in points:
            if p[2] < 5700:
                p[2] = 11400 - p[2]
                endP_contra.append(p)
            else:
                endP_ipsi.append(p)
        if endP_contra and endP_ipsi:
            if len(endP_contra) >= thresholdNum and len(endP_ipsi) >= thresholdNum:
                centroid_contra = centroid(endP_contra)
                centroid_ipsi = centroid(endP_ipsi)
                # # # # # # # centroid_contra[2] = 11400 - centroid_contra[2]
                dist_.append(distance_(centroid_ipsi,centroid_contra))
                nList_bi.append(nList[jj])
        jj += 1
    with open((dirName2+'{}_2_MO_dist_nList_bi_.pkl').format(regionNameColor_all[ii][0]), 'wb') as f:
        pickle.dump((dist_,nList_bi), f) 

# In[5-3] 
dirName2_1 = dirName2+'example/'
if not os.path.exists(dirName2_1):
    os.mkdir(dirName2_1)
    
for ii in range(3)[:]:
    with open((dirName2+'{}_2_MO_dist_nList_bi_.pkl').format(regionNameColor_all[ii][0]), 'rb') as f:
        dist_,nList_bi = pickle.load(f) 
        
    # fig = plt.figure(figsize=(3, 3))
    # h = plt.hist(np.array(dist_)/1000,bins=list( np.array(range(0,32,1))/10 ),color=regionNameColor_all[ii][1],log=False)
    # plt.title(('{} projecting to MO').format(regionNameColor_all[ii][0]))
    # plt.xlabel('Distance between bi-centroid (mm)')
    # plt.ylabel('The number of neurons')
    # fig.savefig(dirName2+'histPlot_{}_2_MO_dist.pdf'.format(regionNameColor_all[ii][0]),format='pdf')
    
    if nList_bi:
        jj = 0
        neuronvis = nv.neuronVis((800,600))
        neuronvis.addRegion(regionNameColor_all[ii][0],[(0.5,0.5,0.5)])
        neuronvis.addRegion(regionNameColor_t[0],[(0.5,0.5,0.5)])
        for neuron in nList_bi:
            if dist_[jj] < 300 and dist_[jj] >= 250:
                pngName = neuron['sampleid']+'_'+neuron['name'][:-4]
                neuronvis.addNeuronByID(neuron['sampleid'], neuron['name'],somaColor=1-np.array(regionNameColor_all[ii][1])
                                        ,axonColor=regionNameColor_all[ii][1],somaHide=False,mirrorToRight=True
                                        ,axonHide=False,dendriteHide=True)
                neuronvis.render.setBackgroundColor([1,1,1])
                neuronvis.render.setLineWidth(3)
                re.save3View(dirName2_1,pngName,15000,neuronvis)
                neuronvis.clear(root=False,neurons=True,regions=False)
            jj += 1
        neuronvis.render.closeWindow()

# In[6] to STR
dirName1 = dirName+'2STR_2/'
if not os.path.exists(dirName1):
    os.mkdir(dirName1)

with open(('../resource/2024_Ana_1/neuronList_IT_filtered_deleted_final_3870.pckl'), 'rb') as result_file:
    IT_all = pickle.load(result_file)
with open(('../resource/2024_Ana_1/neuronList_PT_deleted_final_769.pckl'), 'rb') as result_file:
    PT_all = pickle.load(result_file)
with open(('../resource/2024_Ana_1/neuronList_CT_deleted_final_719.pckl'), 'rb') as result_file:
    CT_all = pickle.load(result_file)

IT_all_id = nlID.list2ID(IT_all)
PT_all_id = nlID.list2ID(PT_all)
CT_all_id = nlID.list2ID(CT_all)

# In[6-0]
regionNameColor_t = pa_0.setTargetRegion('STR',color = [0.5, 0.5, 0.5])
# with open((dirName[:-9]+'20240411/nList_all_.pkl'), 'rb') as f:
#     nList_all_ = pickle.load(f)
# nList_2STR = []
# for ii in range(3)[:]: 
#     pa = copy.deepcopy(pa_0)
#     regionNameColor_s = pa.setSourceRegion(regionNameColor_all[ii][0],regionNameColor_all[ii][1])
#     neuronList = pa.getNeuronList(neuronList=nList_all_[ii],checkSwc=False,side='bilateral'
#                                   ,thresholdNum=thresholdNum,prop_=prop_)
#     nList_2STR.append(neuronList)
    
#     # pngName = regionNameColor_all[ii][0]+'2'+regionNameColor_t[0]
#     # neuronvis = nv.neuronVis((800,600))
#     # neuronvis.addRegion(regionNameColor_all[ii][0],[(0.5,0.5,0.5)])
#     # neuronvis.addRegion('MO',[(0.5,0.5,0.5)])
#     # neuronvis.addRegion(regionNameColor_t[0],[(0.5,0.5,0.5)])
#     # neuronvis.addNeuronByList(neuronList,somaColor=1-np.array(regionNameColor_all[ii][1])
#     #                         ,axonColor=regionNameColor_all[ii][1],somaHide=False,mirrorToRight=True
#     #                         ,axonHide=False,dendriteHide=True)
#     # neuronvis.render.setBackgroundColor([1,1,1])
#     # re.save3View(dirName1,pngName,15000,neuronvis)
#     # neuronvis.render.run()
#     # neuronvis.render.savepng(dirName1+'manual_'+pngName+'.png')
#     # neuronvis.render.closeWindow()
# with open((dirName1+'{}_nList_2ST.pkl').format(regionName), 'wb') as f:
#     pickle.dump(nList_2STR, f)
with open(('../resource/2024_Ana_1/SS_VIS_AUD_2_MO_IpsiVsContra_20241015/2STR_2/{}_nList_2ST.pkl').format(regionName_all), 'rb') as f:
    nList_2STR = pickle.load(f)
    
# In[6-1]
st_level = 8
higherLevel = True
dirName1_1 = dirName+'2STR_2/st_level{}_{}'.format(st_level,higherLevel)+'/'
if not os.path.exists(dirName1_1):
    os.mkdir(dirName1_1)
with open((dirName1+'{}_nList_2ST.pkl').format(regionName_all), 'rb') as f:
    nList_2STR = pickle.load(f)

nList_IT = []
nList_2STR_IT = []
for ii in range(3)[0:3]:
    IT_ = []
    nL_= nList_2STR[ii]
    for n in nL_:
        n_id= nlID.list2ID([n])[0]
        if n_id in IT_all_id:
            IT_.append(n)
    
    IT__ = []
    nL_= nList_all[ii]
    for n in nL_:
        n_id= nlID.list2ID([n])[0]
        if n_id in IT_all_id:
            IT__.append(n)
    
    nList_IT.append(IT__)
    nList_2STR_IT.append(IT_)
                    
# color_list = ['darkred', 'r', 'lightcoral', 'saddlebrown', 'orangered', 'chocolate','orange',
#               'gold', 'y', 'yellow','darkgreen','limegreen','yellowgreen', 'g', 'lawngreen',
#               'palegreen','cyan','b', 'dodgerblue','c','skyblue','navy', 'indigo','slateblue',
#               'm','blueviolet', 'deeppink','violet', 'hotpink','pink']
for ii in range(3)[0:3]:
    subbrUnique,parentbrUnique = pa.getTargetRegion(neuronList=nList_2STR_IT[ii],st_level=st_level,root='root',higherLevel=higherLevel)
    df1 = pa.getTargetProperty(neuronList=nList_2STR_IT[ii], prop_=prop_)  
    # with open((dirName1_1+'{}_df1_dataSum.pkl').format(regionNameColor_all[ii][0]), 'rb') as f:
    #     df1,dataSum = pickle.load(f)
    df1_0 = copy.deepcopy(df1)
    df1_0['Parent'] = pa.parentbrIpsi + pa.parentbrContra
    parent_ = df1_0.pop('Parent')
    df1_mean = df1.mean(axis=1)
    df1_0[df1_mean<thresholdNum_] = 0
    df1_0_rm0 = df1_0[(df1_0.T != 0).any()]
    df1_0_rm0[df1_0_rm0<thresholdNum_] = 0
    parent__ = parent_[df1_mean>=thresholdNum_]
    df1_0_rm0['Parent'] = parent__
    
    rmSub = []
    for parent in parent__:
        for sub in df1_0_rm0.index:
            if sub == parent:
                rmSub.append(sub)
    if rmSub:
        df1_0_rm0 = df1_0_rm0.drop(rmSub,axis=0)
    parent__ = df1_0_rm0.pop('Parent')
    
    # rgb = sns.color_palette("tab10",1+len(parent__.unique()))
    # if len(rgb) > 3:
    #     rgb.pop(3)
    rgb = sns.color_palette("tab20",2+len(parent__.unique()))
    if len(rgb) > 7:
        rgb.pop(7)
        rgb.pop(6)
    elif len(rgb) == 7:
        rgb.pop(6)
    lut1 = dict(zip(parent__.unique(),rgb ))
    c_parent = parent__.map(lut1)
    g = sns.clustermap(df1_0_rm0, fmt="d", metric='euclidean', method='ward', cmap='Reds',vmax=100,
                        xticklabels=False, yticklabels=True, row_cluster=False,row_colors=c_parent)
    species = pd.Series(data = c_parent)
    lut = dict(zip(pd.Series(parent__).unique(), species.unique()))
    handles = [Patch(facecolor=lut[Key]) for Key in lut]
    plt.legend(handles, lut, title='Parent',
                bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
    fig = g.fig
    fig.savefig(dirName1_1+regionNameColor_all[ii][0]+('_heatmap_parentLegend_{}neurons.pdf').format(len(nList_2STR_IT[ii])),format='pdf')
    
    df1_0_rm0[df1_0_rm0>=thresholdNum_] = 1
    num_ser = df1_0_rm0.T.sum()
    num_ser = num_ser/num_ser.max()*100
    dataSum = pd.DataFrame(num_ser)
    dataSumT = dataSum.T
    dataSumT.set_index(pd.Index(['Percentage (%)']),inplace=True)
    dataSum = dataSumT.T
    dataSum['Parent area'] = parent__
    dataSum['Brain area'] = dataSum.index
    dataSum['Soma area'] = regionNameColor_all[ii][0]
    # dataSum = dataSum.sort_values(by=['Soma area','Percentage (%)','Parent area','Brain area'],ascending=False,axis = 0)
    
    dataSum = dataSum.sort_values(by=['Soma area','Percentage (%)','Parent area','Brain area'],ascending=False,axis = 0)
    # fig = pex.parallel_categories(dataSum,dimensions=['Soma area','Parent area', 'Brain area'],
    #                 color="Percentage (%)", color_continuous_scale=pex.colors.sequential.Inferno)
    # fig.write_image(dirName1_1+regionNameColor_all[ii][0]+'_projection_percentage_sankey.pdf',format='pdf')
    
    
    # with open((dirName1_1+'{}_df1_dataSum.pkl').format(regionNameColor_all[ii][0]), 'rb') as f:
    #     df1,dataSum = pickle.load(f)
    SD = sd.SankeyDiagram()
    SD.getNodes(dataSum,notValue=[3,2,1])
    SD.getLinkes(notValue=[3,1,2],value=0)
    pic = SD.pic(title=regionNameColor_all[ii][0]+' projecting to both MO and STR')
    pic.render(dirName1_1+regionNameColor_all[ii][0]+'_projection_percentage_sankey.html')
    
    fig = plt.figure(figsize=(1, 1))
    count_ = [len(nList_2STR_IT[ii]), len(nList_IT[ii])-len(nList_2STR_IT[ii])]
    plt.pie(count_,labels=['With STR collateral','No STR collateral'],autopct='%1.1f%%',colors=regionColor_all_vs[ii])
    plt.axis('equal')
    fig.savefig(dirName1_1+'pieGraph_{}_2_MO_STR_Percentage.pdf'.format(regionNameColor_all[ii][0]),format='pdf')

    
    with open((dirName1_1+'{}_df1_IT_dataSum.pkl').format(regionNameColor_all[ii][0]), 'wb') as f:
        pickle.dump((df1,dataSum), f)

# In[6-5-1]
with open((dirName1+'{}_nList_2ST.pkl').format(regionName_all), 'rb') as f:
    nList_2STR = pickle.load(f)

nList_IT = []
nList_2STR_IT = []
for ii in range(3)[0:3]:    
    IT_ = []
    nL_= nList_2STR[ii]
    for n in nL_:
        n_id= nlID.list2ID([n])[0]
        if n_id in IT_all_id:
            IT_.append(n)
    
    IT__ = []
    nL_= nList_all[ii]
    for n in nL_:
        n_id= nlID.list2ID([n])[0]
        if n_id in IT_all_id:
            IT__.append(n)
    
    nList_IT.append(IT__)
    nList_2STR_IT.append(IT_)
    
nList_noSTR_IT = []
for ii in range(3)[0:3]:
    noSTR_ = []
    nL_STR_id= nlID.list2ID(nList_2STR_IT[ii])
    nL_= nList_IT[ii]
    for n in nL_:
        n_id= nlID.list2ID([n])[0]
        if n_id not in nL_STR_id:
            noSTR_.append(n)
    nList_noSTR_IT.append(noSTR_)
    
    
# In[6-5-2] get brain areas
ii = 0
# _ = pa.getProjectionPercentage(neuronList=nList_2STR_IT[ii],brainRegion=[],st_level=8,higherLevel=True,prop_='terminal',thresholdNum_=2,thresholdNum = 5)
brainRegion = ['MO','CP','SS','AI','GU','VISC'] # for SS
# brainRegion = ['MO','CP','VIS','SS','HPF','ACA','ORB','RSP','TEa','PTLp','ENT'] # for VIS
# brainRegion = ['MO','CP','AUD','SS','VIS','LA','ACA','ECT','PL','RSP','TEa','PTLp'] # for AUD
# _ = pa.getProjectionPercentage(neuronList=nList_noSTR_IT[ii],brainRegion=[],st_level=8,higherLevel=True,prop_='terminal',thresholdNum_=2,thresholdNum = 5)
# brainRegion.append('VISC') # for AUD
perc_i = [];    perc_c = []
df1_all = []
for nL in [nList_2STR_IT[ii], nList_noSTR_IT[ii]]:
    p_i,p_c,br_ = pa.getProjectionPercentage(neuronList=nL,brainRegion=brainRegion,prop_='terminal',thresholdNum_=2,thresholdNum =5,sort_br=False)
    perc_i.append(p_i)
    perc_c.append(p_c)
    df1_all.append(pa.df1)
    
with open((dirName1+regionNameColor_all[ii][0]+'_2_STRvsNoSTR_projection_percentage_df1.pkl'), 'wb') as f:
    pickle.dump((perc_i,perc_c,br_,pa.parentbr_,df1_all), f)
    
# In[6-5-3] dot_bar plot
for ii in range(3):
    with open((dirName1+regionNameColor_all[ii][0]+'_2_STRvsNoSTR_projection_percentage_df1.pkl'), 'rb') as f:
        perc_i,perc_c,br_,parentbr_,df1_all = pickle.load(f)
    perc_i[1]['CP-ipsi'] = 0 #________________
    
    xTicks = [0,1]
    arr_ = np.ones(len(br_))
    xLabel = ['With STR\ncollateral','No STR\ncollateral']
    yTicks = list(range(len(br_)))
    
    fig = plt.figure(figsize=(1.5, 3))
    ax = fig.add_subplot(1, 1, 1) 
    for kk in range(len(xTicks)):
        scatter_ = plt.scatter((xTicks[kk]-0.3)*arr_, yTicks, s=perc_i[kk]*1, c=regionColor_all_vs[ii][kk])
        plt.scatter((xTicks[kk]+0.3)*arr_, yTicks, s=perc_c[kk]*1, c=regionColor_all_vs[ii][kk])
        for jj in range(len(br_)):
            # scatter_ = plt.scatter(xTicks[kk]-0.3, yTicks[jj], s=perc_i[kk][jj]*1, c=regionColor_all_vs[ii][kk])
            # plt.scatter(xTicks[kk]+0.3, yTicks[jj], s=perc_c[kk][jj]*1, c=regionColor_all_vs[ii][kk])
            if perc_i[kk][jj] != 0:
                plt.hlines(yTicks[jj], xTicks[kk]-0.3, xTicks[kk], linestyles='solid', linewidth=perc_i[kk][jj]*0.05, color=regionColor_all_vs[ii][kk])
            
            if perc_c[kk][jj] != 0:
                plt.hlines(yTicks[jj], xTicks[kk], xTicks[kk]+0.3, linestyles='solid', linewidth=perc_c[kk][jj]*0.05, color=regionColor_all_vs[ii][kk])
            plt.text(-0.5,yTicks[jj], br_[jj], ha='right', va='center', fontsize=10)
        plt.vlines(xTicks[kk], -0.5, len(br_)-0.5, color=regionColor_all_vs[ii][kk], linestyles='-', zorder=0, linewidth=2.0)
        plt.text(xTicks[kk],-0.5, xLabel[kk], ha='center', va='bottom', fontsize=10)
    plt.xlim([xTicks[0]-0.5, xTicks[-1]+0.5])
    plt.ylim([-0.5, 13.5])
    ax.invert_yaxis()
    plt.xticks([])
    plt.yticks([])
    plt.box(False)
    # plt.legend(*scatter_.legend_elements("sizes",2), loc="right", title="Percentage (%)")
    plt.savefig((dirName1+regionNameColor_all[ii][0]+'_2_STRvsNoSTR_projection_percentage.pdf'),format='pdf' )


# In[6-1-2] show soma in flatmap
img0 = io.imread('../resource/flatmapedge2.png')
flatmapedge = copy.deepcopy(img0)

for ii in range(3)[0:3]:
    nL_= nList_IT[ii]
    pa.getSomaPosition(neuronList = nL_)
    somaDepth = pa.getSomaDepth()
    somaPosition = pa.somaPosition
    somaRegion = pa.somaRegion
    somaOut = pa.pointOut20    
    nList_ = pa.nList
    
    somaP_ = [];    somaP_flattened = []
    jj = 0
    for p in somaOut:
        somaP_.append(somaPosition[jj].xyz)
        somaP_flattened.append(Flatmap.map2Flatmap(flatenPara,np.array(p)*2,findNearest=True))
        jj += 1
        
    nL_STR_id= nlID.list2ID(nList_2STR_IT[ii])
    s1 = [];    s2 = []
    d1 = [];    d2 = []
    jj = 0
    for n in nList_:
        n_id= nlID.list2ID([n])[0]
        if n_id in nL_STR_id:
            s1.append(somaP_flattened[jj])
            d1.append(somaDepth[jj])
        else:
            s2.append(somaP_flattened[jj])
            d2.append(somaDepth[jj])
        jj += 1
    
    for p in s2:
         if p:
            cv2.circle(flatmapedge, (int(p[0]), int(p[1])),5,np.array(regionColor_all_vs[ii][1])*255,-1)
    for p in s1:
         if p:
            cv2.circle(flatmapedge, (int(p[0]), int(p[1])),5,np.array(regionColor_all_vs[ii][0])*255,-1)    
    
    with open((dirName1+'{}_2MoIT_somaP_flattened.pkl').format(regionNameColor_all[ii][0]), 'wb') as f:
        pickle.dump((somaP_, somaP_flattened, somaDepth, nList_), f)
        
    fig = plt.figure(figsize=(1, 3))
    ax1 = fig.add_subplot(1, 1, 1)  
    data = pd.DataFrame(d1, columns=['Depth'])
    ax1 = sns.kdeplot( data=data,y='Depth',shade=None,color=regionColor_all_vs[ii][0]
                      ,label=('With STR collateral ({} neurons)').format(len(d1)) )
    # plt.scatter(-0.0008*np.ones(len(somaD_ipsi)), somaD_ipsi,c=regionColor_all_vs[ii][0],s=1)
    data = pd.DataFrame(d2, columns=['Depth'])
    ax1 = sns.kdeplot( data=data,y='Depth',shade=None,color=regionColor_all_vs[ii][1]
                      ,label=('No STR collateral ({} neurons)').format(len(d2)) )
    # plt.scatter(-0.0004*np.ones(len(somaD_contra)), somaD_contra,c=regionColor_all_vs[ii][1],s=1)
    ax1.set_ylabel("Depth ($\mu$m)")  
    ax1.set_ylim([0,1250])
    ax1.invert_yaxis()    
    # ax1.set_xlim([-0.001,0.008])
    ax1.set_title(regionNameColor_all[ii][0]+' projecting to '+regionNameColor_t[0])
    ax1.legend()
    fig.savefig(dirName1+'kdeplot_{}_2_MO_2STRvsNoSTR_soma_depth_{}neurons.pdf'.format(regionNameColor_all[ii][0],len(somaDepth)),format='pdf')
    
fig1 = plt.figure()
plt.imshow(flatmapedge)
plt.box(on=False)
plt.xticks(ticks=[])
plt.yticks(ticks=[])
plt.savefig((dirName1+'2STRvsNoSTR_soma_flatmap.pdf'),format='pdf' )

# In[6-1-3] ked flamap
kf = KF.KDEFlatmap()
mask_SS = kf.getMask(label=kf.SS_label)
mask_VIS = kf.getMask(label=kf.VIS_label)
mask_AUD = kf.getMask(label=kf.AUD_label)
mask_all = [mask_SS,mask_VIS,mask_AUD]

flattened_position = []
flattened_position_2STR = []
flattened_position_noSTR = []
flattened_position_total = []
name = []
for ii in range(3)[0:3]:
    with open('../resource/2024_Ana_1/flattened_somaP_{}.pkl'.format(regionNameColor_all[ii][0]), 'rb') as f:
        flattened_position_total_,_ = pickle.load(f)
    flattened_position_total.append(flattened_position_total_)
    name.append(regionNameColor_all[ii][0])
    with open((dirName1+'{}_2MoIT_somaP_flattened.pkl').format(regionNameColor_all[ii][0]), 'rb') as f:
        somaP_, somaP_flattened, somaDepth, nList_ = pickle.load(f)
    flattened_position.append(somaP_flattened)
    
    nL_STR_id= nlID.list2ID(nList_2STR_IT[ii])
    s1 = [];    s2 = []
    jj = 0
    for n in nList_:
        n_id= nlID.list2ID([n])[0]
        if n_id in nL_STR_id:
            s1.append(somaP_flattened[jj])
        else:
            s2.append(somaP_flattened[jj])
        jj += 1
    
    flattened_position_2STR.append(s1)
    flattened_position_noSTR.append(s2)

kf.kde_flatmap(flattened_position,flattened_position_total,mask_all,name,dirName1,cmap=cmap,r_=10,kdeThresh=0.001)

dirName1_1 = dirName1+'somaDensityKde_withSTR/'
if not os.path.exists(dirName1_1):
    os.mkdir(dirName1_1)
kf.kde_flatmap(flattened_position_2STR,flattened_position_total,mask_all,name,dirName1_1,cmap=cmap,r_=10,kdeThresh=0.001)

dirName1_2 = dirName1+'somaDensityKde_noSTR/'
if not os.path.exists(dirName1_2):
    os.mkdir(dirName1_2)
kf.kde_flatmap(flattened_position_noSTR,flattened_position_total,mask_all,name,dirName1_2,cmap=cmap,r_=10,kdeThresh=0.001)

# In[6-2]
regionName_1 = 'STR'
re.setRegion(regionName=regionName_1,regionColor=[0,0,0])
re.getRegionMask()
for ii in range(3)[0:]:
    pngName = '{}_2_'.format(regionNameColor_all[ii][0])+re.regionName
    neuronvis = nv.neuronVis((1200,900),renderModel=0) 
    neuronvis.addRegion(re.regionName,re.regionColor)
    
    for neuron in tqdm(nList_2STR[ii]):
        # pngName = neuronList_ID[ii]
        tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
        edges = re.tree2edges(tree,side='right',mirrorSomaTo='right')
        if edges:   
            re.buildTree(edges,somaHide=True)
            neuronvis = re.renderTree(lineWidth=1,color=regionNameColor_all[ii][1],somaColor=1-np.array(regionNameColor_all[ii][1]),
                                   backgroundColor=[1,1,1],clearRoot=True,clearRegion=False,axis_=False,
                                   neuronvis=neuronvis,clip=[])
            # re.render3D()
            # re.save3View(dirName, pngName)
            # neuronvis.render.closeWindow()        
    re.save3View(dirName1,pngName,dist=10000)
    re.addAxis()
    re.render3D()
    neuronvis.render.savepng(dirName1+'manual_'+pngName+'.png')
    neuronvis.render.closeWindow()

# In[6-3]
with open((dirName1+'{}_nList_2ST.pkl').format(regionName_all), 'rb') as f:
    nList_2STR = pickle.load(f)
    
regionName_1 = 'STR'
re.setRegion(regionName=regionName_1,regionColor=[0,0,0])
re.getRegionMask()
pngName = 'SS_VIS_AUD_2_'+re.regionName
neuronvis = nv.neuronVis((1200,900),renderModel=0) 
neuronvis.addRegion(re.regionName,re.regionColor)
for ii in range(3)[0:]:    
    for neuron in tqdm(nList_2STR[ii]):
        # pngName = neuronList_ID[ii]
        tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
        edges = re.tree2edges(tree,side='bilateral',mirrorSomaTo='right')
        if edges:   
            re.buildTree(edges,somaHide=True)
            neuronvis = re.renderTree(lineWidth=1,color=regionNameColor_all[ii][1],somaColor=1-np.array(regionNameColor_all[ii][1]),
                                   backgroundColor=[1,1,1],clearRoot=True,clearRegion=False,axis_=False,
                                   neuronvis=neuronvis,clip=[])
            # re.render3D()
            # re.save3View(dirName, pngName)
            # neuronvis.render.closeWindow()        
re.save3View(dirName1,pngName,dist=10000)
re.addAxis()
re.render3D()
neuronvis.render.savepng(dirName1+'manual_'+pngName+'.png')
neuronvis.render.closeWindow()

# In[6-4] volume, density
dirName2 = dirName1 + 'keepMainBranch/'
if not os.path.exists(dirName2):
    os.mkdir(dirName2)
regionList = ['STR']
ipsi = True
occupyRange = 20 # in um
neuronList__ = [item for sublist in nList_2STR_IT for item in sublist]

occupyVolume_ = []
axonLength_ = []
for regionName in tqdm(regionList):
    br1= br.getRegion(regionName)
    re.setRegion(regionName,[0.8,0.2,0.8])
    allBr = re.getRegionMask() # left mask only
    #In[5-0-0]
    occupyVolume = []
    axonLength = []
    for neuron in tqdm(neuronList__[:]):
        neuronTree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
        objName = dirName2+regionName+'_occupy_Volume_{}-{}.obj'.format(neuron['sampleid'], neuron['name'])
        neuronT = neuronTree
        neuronT.dendriteHide=True
        # NeuronProcess.CalculateBranchMaxDepth(neuronT)
        # maxDepthRatio = 0.5 # (0:1)
        # # deapthThres = neuronT.rootAxonEdge.maxDepth*maxDepthRatio
        # # deapthThres = 4 # other branch including 4 3,2,1,0
        # deapthThres = min([100,neuronT.rootAxonEdge.maxDepth*maxDepthRatio])
        # mainbranch=[]
        # otherBranch = []
        # # if neuronT.rootAxonEdge is None:
        # #     continue
        # for edge in neuronT.edges:
        #     if edge.maxDepth>deapthThres or edge.maxLength>neuronT.rootAxonEdge.maxLength*0.1:
        #         edge.order=0
        #         mainbranch.append(edge)
        #     else:
        #         otherBranch.append(edge)
        # newneuron=SwcLoader.NeuronTree()
        # if len(mainbranch):
        #     newneuron.edges= otherBranch
        #     newneuron.rootAxonEdge = neuronT.rootAxonEdge
        #     newneuron.root=neuronT.root
        #     newneuron.dendriteHide=True
        # neuronvis = nv.neuronVis((800,600))
        # neuronvis.addNeuronTree(newneuron,'otherBranch',[(0,1,0)],depthIntensity=False,somaHide=True)
        # neuronvis.addNeuronTree(neuronT,'neuron',[(1,0,0)],depthIntensity=False)
        # neuronvis.addRegion(regionName,regionColor)
        # neuronvis.render.setBackgroundColor([1,1,1])
        # neuronvis.render.setLineWidth(2)
        # neuronvis.render.setLookAt(eye=(0,-30000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
        # neuronvis.render.savepng((dirName+'mainBranch_{}_dorsal.png').format(objName.split('/')[-1]))
        # neuronvis.render.setLookAt(eye=(0,0,-30000),center=(0,0,0),up=(-1,0,0)) # left
        # neuronvis.render.savepng((dirName+'mainBranch_{}_left.png').format(objName.split('/')[-1]))
        # neuronvis.render.setLookAt(eye=(30000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
        # neuronvis.render.savepng((dirName+'mainBranch_{}_posterior.png').format(objName.split('/')[-1]))
        # # neuronvis.render.run()
        # neuronvis.render.closeWindow()
        axonInLen_ = 0
        rootz = int(neuronT.root.z/10)
        if allBr.shape[2]>rootz:
            somaSide = 'left'
        else:
            somaSide = 'right'
        for edge in neuronT.edges:
            pointsin = []
            axonInLen = 0
            for point in edge.data:
                # z=int(point.z/10) # left
                # z=allBr.shape[2]*2-int(point.z/10) # right
                if ipsi:
                    z=int(point.z/10) if allBr.shape[2]>rootz else allBr.shape[2]*2-int(point.z/10) # ipsi
                else:
                    z=int(point.z/10) if allBr.shape[2]<rootz else allBr.shape[2]*2-int(point.z/10) # contra
                if int(point.x/10) >= allBr.shape[0] or int(point.y/10) >= allBr.shape[1] or z >= allBr.shape[2] or point.type == 3:
                    continue 
                if allBr[int(point.x/10),int(point.y/10),z]:
                    if pointsin != []:
                        axonInLen += distance_(pointsin[-1],point)
                    pointsin.append(point)
            axonInLen_ += axonInLen
        if axonInLen_ > 0*1000:
            axonLength.append(axonInLen_)
        else:
            axonLength.append(0)
            occupyVolume.append(0)
            continue

        newNeuron1 = NeuronProcess.UpSampleFromNeuronTree(neuronT,space=10)
        v,mask = NeuronProcess.getOccupyVolume(newNeuron1,br1,occupyRange=occupyRange,ipsi=ipsi,somaSide=somaSide)
        occupyVolume.append(v)
        # # mask[mask==1] = 255
        # # nrrd.write(dirName+regionName+'_occupy_Volume_{}-{}.nrrd'.format(neuron['sampleid'], neuron['name']),mask)
        # verts,faces,_,_ = measure.marching_cubes(mask,0,method='lorensen',spacing=(10,10,10))
        # mesh = trimesh.Trimesh(vertices=verts,faces=faces)
        # mesh.export(objName)
        #In[5-0-2]
    occupyVolume_.append(occupyVolume)
    axonLength_.append(axonLength)
with open((dirName2+'occupyVolume_axonLength_regionList.pkl'), 'wb') as result_file:
    pickle.dump((occupyVolume_,axonLength_,regionList), result_file) 

# In[6-4-1]
neuronList_ID = nlID.list2ID(neuronList__,index=False)

dataframe = pd.DataFrame()
dataframe['ID'] = neuronList_ID

ii = 0 # in regionList
occupyVolume = occupyVolume_[ii]
axonLength = axonLength_[ii]
axonDensity = np.asarray(axonLength) / np.asarray(occupyVolume)
axonDensity[np.isinf(axonDensity)] = None

dataframe['Volume'] = occupyVolume
dataframe['Length'] = axonLength
dataframe['Density'] = axonDensity
dataframe.replace(0, np.nan, inplace=True)

data = pd.DataFrame()
data['Volume'] = dataframe['Volume']*1e-9
data['Length'] = dataframe['Length']*1e-3 # in 1e3 um
data['Density'] = dataframe['Density'] # in mm^-2

# In[6-4-2]
neuronList_SS2RT = nList_2STR_IT[0]
neuronList_VIS2RT = nList_2STR_IT[1]
neuronList_AUD2RT = nList_2STR_IT[2]

fig1 = plt.figure(figsize=(3,2))
ax1 = fig1.add_subplot(1, 1, 1)  
ax1 = sns.kdeplot(data=data[:len(neuronList_SS2RT)],x='Volume',shade='',cumulative=True
                  ,color=regionNameColor_all[0][1],label=regionNameColor_all[0][0])
ax1 = sns.kdeplot(data=data[len(neuronList_SS2RT):len(neuronList_SS2RT+neuronList_VIS2RT)],x='Volume',shade='',cumulative=True
                  ,color=regionNameColor_all[1][1],label=regionNameColor_all[1][0])
ax1 = sns.kdeplot(data=data[len(neuronList_SS2RT+neuronList_VIS2RT):],x='Volume',shade='',cumulative=True
                  ,color=regionNameColor_all[2][1],label=regionNameColor_all[2][0])

# ax1.set_xlabel("Volume ($\mu$m$^3$)")
ax1.set_xlabel("Volume (mm$^3$)")
ax1.set_ylabel("Cumulative probability")
# ax1.set_xlim([0,0.035])
ax1.set_ylim([0,1.1])
# ax1.invert_yaxis()    
ax1.set_title(('{}').format(regionList[ii]))
plt.legend()
plt.savefig((dirName2+regionList[ii]+'_occupy_Volume_SS_VIS_AUD.pdf'),format='pdf')

# In[6-4-3]
fig1 = plt.figure(figsize=(3,2))
ax1 = fig1.add_subplot(1, 1, 1)  
ax1 = sns.kdeplot(data=data[:len(neuronList_SS2RT)],x='Density',shade='',cumulative=True
                  ,color=regionNameColor_all[0][1],label=regionNameColor_all[0][0])
ax1 = sns.kdeplot(data=data[len(neuronList_SS2RT):len(neuronList_SS2RT+neuronList_VIS2RT)],x='Density',shade='',cumulative=True
                  ,color=regionNameColor_all[1][1],label=regionNameColor_all[1][0])
ax1 = sns.kdeplot(data=data[len(neuronList_SS2RT+neuronList_VIS2RT):],x='Density',shade='',cumulative=True
                  ,color=regionNameColor_all[2][1],label=regionNameColor_all[2][0])

# ax1.set_xlabel("Volume ($\mu$m$^3$)")
ax1.set_xlabel("Axon density (mm/mm$^3$)")
ax1.set_ylabel("Cumulative probability")
# ax1.set_xlim([0,0.035])
ax1.set_ylim([0,1.1])
# ax1.invert_yaxis()    
ax1.set_title(('{}').format(regionList[ii]))
plt.legend()
plt.savefig((dirName2+regionList[ii]+'_axon_density_SS_VIS_AUD.pdf'),format='pdf')

# In[6-4-4]
fig1 = plt.figure(figsize=(3,2))
ax1 = fig1.add_subplot(1, 1, 1)  
ax1 = sns.kdeplot(data=data[:len(neuronList_SS2RT)],x='Length',shade='',cumulative=True
                  ,color=regionNameColor_all[0][1],label=regionNameColor_all[0][0])
ax1 = sns.kdeplot(data=data[len(neuronList_SS2RT):len(neuronList_SS2RT+neuronList_VIS2RT)],x='Length',shade='',cumulative=True
                  ,color=regionNameColor_all[1][1],label=regionNameColor_all[1][0])
ax1 = sns.kdeplot(data=data[len(neuronList_SS2RT+neuronList_VIS2RT):],x='Length',shade='',cumulative=True
                  ,color=regionNameColor_all[2][1],label=regionNameColor_all[2][0])

# ax1.set_xlabel("Volume ($\mu$m$^3$)")
ax1.set_xlabel("Axon length (mm)")
ax1.set_ylabel("Cumulative probability")
# ax1.set_xlim([0,0.035])
ax1.set_ylim([0,1.1])
# ax1.invert_yaxis()    
ax1.set_title(('{}').format(regionList[ii]))
plt.legend()
plt.savefig((dirName2+regionList[ii]+'_axon_length_SS_VIS_AUD.pdf'),format='pdf')

# In[6-4-0] remove nan
volume_all = []
volume_all.append(occupyVolume_[0][:len(neuronList_SS2RT)])
volume_all.append(occupyVolume_[0][len(neuronList_SS2RT):len(neuronList_SS2RT+neuronList_VIS2RT)])
volume_all.append(occupyVolume_[0][len(neuronList_SS2RT+neuronList_VIS2RT):])

neuronList_all = []
for volume_ in volume_all:
    neuronList_ = []
    ii = 0
    for v in volume_:
        if v != 0:
            neuronList_.append(neuronList_SS2RT[ii])
        ii += 0
    neuronList_all.append(neuronList_)

neuronList_SS2RT = neuronList_all[0]
neuronList_VIS2RT = neuronList_all[1]
neuronList_AUD2RT = neuronList_all[2]
neuronList__ = [item for sublist in neuronList_all for item in sublist]

# In[6-4-5] cluster
# data = data.set_index(pd.Index(neuronList_ID))
data = data.dropna(how='any',axis=0)
dfT = zscore(data)
cutTree = 13 # 11 for VIS
Z = hierarchy.linkage(dfT,method='ward',metric='euclidean', optimal_ordering=False)
fig = plt.figure(figsize=(3.5, 1.5), dpi=300)
ax = fig.add_subplot(1, 1, 1) 
ax.set_ylabel("Distance") 
# color_list = ['r','g','b','c','m','y','chocolate','gold','lawngreen','dodgerblue','blueviolet','hotpink','gray']
color_list = ['darkmagenta','darkgreen','darkcyan','darkred','olive','darkblue','deeppink']
hierarchy.set_link_color_palette(color_list)
dn = hierarchy.dendrogram(Z, labels=['']*(Z.shape[0]+1),color_threshold=cutTree,
                          above_threshold_color='k')
# fig.savefig(dirName+regionNameColor[0]+'_dendrogram.png')
fig.savefig((dirName2+regionName_all+'_dendrogram.pdf'),format='pdf')

df_c = pd.DataFrame()
df_c['leaves'] = dn['leaves']
df_c['leaves_color_list'] = dn['leaves_color_list']
df_c.index = np.asarray(dfT.index)[dn['leaves']]
df_c = df_c.sort_values(by='leaves',ascending=True,axis = 0)

color_list_dic = {}
colormap = []
ii = 0
for c in color_list:
    color_list_dic[c] = ii
    colormap.append(matplotlib.colors.to_rgb(c))
    ii += 1
    
cluster = []
for i in df_c['leaves_color_list']:
    if color_list_dic.get(i) or color_list_dic.get(i) == 0:
        cluster.append(color_list_dic.get(i)+1) 
    else:
        cluster.append(-1)
cluster_n = []
for c in cluster:
    if c < 0:
        cluster_n.append(np.asarray(cluster).max()+1)
    else:
        cluster_n.append(c)
dfT['Module'] = cluster_n
clusterTag = sorted(np.unique(cluster_n))
print(clusterTag)
cluster_ = dfT.pop("Module")

modality = [0]*len(neuronList_SS2RT)+[1]*len(neuronList_VIS2RT)+[2]*len(neuronList_AUD2RT)
dfT['Modality'] = modality
Modality_ = dfT.pop("Modality")

cmap= sns.light_palette([0,0,1],reverse=True,n_colors=10)
# cmap2=sns.dark_palette('white',reverse=False,n_colors=25)
# cmap3=sns.dark_palette('white',reverse=True,n_colors=25)
cmap4=sns.light_palette([1,0,0],reverse=False,n_colors=40)
# cmap.extend(cmap2)
# cmap.extend(cmap3)
cmap.extend(cmap4)

lut2 = dict(zip(sorted(cluster_.unique()),color_list))
c_cluster = cluster_.map(lut2)

lut3 = dict(zip([0,1,2],['darkorange','limegreen','dodgerblue']))
c_modality = Modality_.map(lut3)

g = sns.clustermap(dfT.T, fmt="d", metric='euclidean', method='ward', cmap=cmap,
                   xticklabels=False, yticklabels=True, row_cluster=False, vmin=-1,vmax=4,
                   col_colors=[c_cluster,c_modality])

species = pd.Series(data = c_cluster)
lut = dict(sorted(zip(pd.Series(cluster_).unique(), species.unique())))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Module',
            bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
fig = g.fig
# fig.savefig(dirName5+regionNameColor[0]+'_clusterHeatmap_clusterLegend.pdf')

species = pd.Series(data = c_modality)
lut = dict(sorted(zip(pd.Series(Modality_).unique(), species.unique())))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Modality',
            bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
fig = g.fig
fig.savefig(dirName2+regionName_all+'_clusterHeatmap_modalityLegend.pdf')

# In[6-4-6] resort
dfT = zscore(data)
dfT_clustered = g.data2d
column_ = dfT_clustered.T.index
dfT['Module'] = cluster_n
dfT['Modality'] = modality
# dfT['Type'] = cell_type
dfT_1 = dfT.T[column_]

dfT_2 = copy.deepcopy(dfT_1)
dfT_2 = dfT_2.sort_values(by=['Length','Volume','Density'],ascending=False,axis = 1)
dfT_2 = dfT_2.sort_values(by=['Module','Modality'],ascending=True,axis = 1)

# dfT_1 = dfT_1.sort_values(by=['Module','Modality','Type'],ascending=True,axis = 1)
dfT_1 = dfT_1.sort_values(by=['Module','Modality'],ascending=True,axis = 1)
dfT_1T = dfT_1.T
cluster_ = dfT_1T.pop('Module')
Modality_ = dfT_1T.pop('Modality')
# Type_ = dfT_1T.pop('Type')

lut2 = dict(zip(sorted(cluster_.unique()),color_list))
c_cluster = cluster_.map(lut2)
lut3 = dict(zip([0,1,2],['darkorange','limegreen','dodgerblue']))
c_modality = Modality_.map(lut3)
lut4 = dict(zip([0,1],['k','gray']))
# c_type = Type_.map(lut4)
# g = sns.clustermap(dfT_1T.T, fmt="d", metric='euclidean', method='ward', cmap=cmap,
#                    xticklabels=False, yticklabels=True, row_cluster=False, vmin=-1,vmax=4,
#                    col_colors=[c_cluster,c_modality,c_type],col_cluster=False)
g = sns.clustermap(dfT_1T.T, fmt="d", metric='euclidean', method='ward', cmap=cmap,
                   xticklabels=False, yticklabels=True, row_cluster=False, vmin=-1,vmax=4,
                   col_colors=[c_cluster,c_modality],col_cluster=False)
fig = g.fig
fig.savefig(dirName2+regionName_all+'_clusterHeatmap_noLegend.pdf')

# In[6-4-7] example
dfT_2T = dfT_2.T
ii = 0
modality_all = dfT_2T['Modality']
nID_ex = [dfT_2T.index[0],dfT_2T.index[1]]
for nID in dfT_2T.index:
    modality__ = dfT_2T['Modality'][nID]
    if ii>0 and modality__ != modality_all[ii-1]:
        nID_ex.append(nID)
        print(modality_all[ii-1],modality__)
    if ii>1 and modality__ == modality_all[ii-1] and modality__ != modality_all[ii-2]:
        nID_ex.append(nID)
        print(modality_all[ii-2],modality_all[ii-1],modality__)
    ii += 1

nL_ex = nlID.ID2List(nID_ex,sampleidRange=[0,6],neuronidRange=[7,10])
nL_ex = nlID.listAddInfo(nL_ex)

regionName_1 = regionList[0]
re.setRegion(regionName=regionName_1,regionColor=[0.5,0.5,0.5])
re.getRegionMask()

# In[6-4-8] show example
dirName6 = dirName2 + 'example_neuron/'
if not os.path.exists(dirName6):
    os.mkdir(dirName6)

neuronvis = nv.neuronVis((1200,900),renderModel=0) 
neuronvis.addRegion(re.regionName,re.regionColor)
ii = 0
for neuron in tqdm(nL_ex):
    pngName = nID_ex[ii]
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    edges = re.tree2edges(tree,side='right',mirrorSomaTo='right')
    if 'SS' in neuron['region']:
        color_ = regionNameColor_all[0][1]
    elif 'VIS' in neuron['region']:
        color_ = regionNameColor_all[1][1]
    else:
        color_ = regionNameColor_all[2][1]
    if edges:   
        re.buildTree(edges,somaHide=True)
        neuronvis = re.renderTree(lineWidth=3,color=color_,
                               backgroundColor=[1,1,1],clearRoot=True,clearRegion=False,axis_=False,
                               neuronvis=neuronvis,clip=[0,0,1,-5700.0])
        # re.render3D()
        re.save3View(dirName6, pngName)
        neuronvis.clear(regions=False)
    ii += 1
    time.sleep(10)
neuronvis.render.closeWindow()

# In[7] PT
with open((dirName[:-9]+'20240411/nList_all_.pkl'), 'rb') as f:
    nList_all_ = pickle.load(f)

dirName3 = dirName+'PT/'
if not os.path.exists(dirName3):
    os.mkdir(dirName3)
    
st_level = 8
higherLevel = True
dirName3_1 = dirName3+'st_level{}_{}'.format(st_level,higherLevel)+'/'
if not os.path.exists(dirName3_1):
    os.mkdir(dirName3_1)

with open(('../resource/2024_Ana_1/CT_list_740.pkl'), 'rb') as result_file:
    CT_list = pickle.load(result_file)
with open(('../resource/2024_Ana_1/PT_list_786.pkl'), 'rb') as result_file:
    PT_list = pickle.load(result_file)

CT_id = nlID.list2ID(CT_list)
PT_id = nlID.list2ID(PT_list)

def CT_PT(nL_,CT_id=CT_id,PT_id=PT_id,nlID=nlID):
    CT_ = []
    PT_ = []
    Other_ = []
    for n in nL_:
        id_ = nlID.list2ID([n])
        if id_[0] in CT_id:
            CT_.append(n)
        elif id_[0] in PT_id:
            PT_.append(n)
        else:
            Other_.append(n)
    return CT_, PT_, Other_

# In[7-0-1] get brain areas
ii = 0
nList = nList_all_[ii]
CT_, PT_, IT_ = CT_PT(nList)
# _ = pa.getProjectionPercentage(neuronList=PT_,brainRegion=[],st_level=8,higherLevel=True,prop_='terminal',thresholdNum_=2,thresholdNum = 5)
brainRegion = ['MO','CP','SS','GPe','HY','PF','PO','VP','ZI','MB','MY','P'] # for SS
perc_i = [];    perc_c = []
df1_all = []
for nL in [PT_]:
    p_i,p_c,br_ = pa.getProjectionPercentage(neuronList=nL,brainRegion=brainRegion,prop_='terminal',thresholdNum_=2,thresholdNum =5,sort_br=False)
    perc_i.append(p_i)
    perc_c.append(p_c)
    df1_all.append(pa.df1)
    
with open((dirName3+regionNameColor_all[ii][0]+'_PT_2_MO_projection_percentage_df1.pkl'), 'wb') as f:
    pickle.dump((perc_i,perc_c,br_,pa.parentbr_,df1_all), f)
    
# In[7-0-2] dot_bar plot
ii = 0
with open((dirName3+regionNameColor_all[ii][0]+'_PT_2_MO_projection_percentage_df1.pkl'), 'rb') as f:
    perc_i,perc_c,br_,parentbr_,df1_all = pickle.load(f)
perc_c[0]['PF-contra'] = 0 #________________

xTicks = [0]
arr_ = np.ones(len(br_))
xLabel = ['PT']
yTicks = list(range(len(br_)))

fig = plt.figure(figsize=(1.5, 3))
ax = fig.add_subplot(1, 1, 1) 
for kk in range(len(xTicks)):
    scatter_ = plt.scatter((xTicks[kk]-0.3)*arr_, yTicks, s=perc_i[kk]*1, c=regionColor_all_vs[ii][kk])
    plt.scatter((xTicks[kk]+0.3)*arr_, yTicks, s=perc_c[kk]*1, c=regionColor_all_vs[ii][kk])
    for jj in range(len(br_)):
        # scatter_ = plt.scatter(xTicks[kk]-0.3, yTicks[jj], s=perc_i[kk][jj]*1, c=regionColor_all_vs[ii][kk])
        # plt.scatter(xTicks[kk]+0.3, yTicks[jj], s=perc_c[kk][jj]*1, c=regionColor_all_vs[ii][kk])
        if perc_i[kk][jj] != 0:
            plt.hlines(yTicks[jj], xTicks[kk]-0.3, xTicks[kk], linestyles='solid', linewidth=perc_i[kk][jj]*0.05, color=regionColor_all_vs[ii][kk])
        
        if perc_c[kk][jj] != 0:
            plt.hlines(yTicks[jj], xTicks[kk], xTicks[kk]+0.3, linestyles='solid', linewidth=perc_c[kk][jj]*0.05, color=regionColor_all_vs[ii][kk])
        plt.text(-0.5,yTicks[jj], br_[jj], ha='right', va='center', fontsize=10)
    plt.vlines(xTicks[kk], -0.5, len(br_)-0.5, color=regionColor_all_vs[ii][kk], linestyles='-', zorder=0, linewidth=2.0)
    plt.text(xTicks[kk],-0.5, xLabel[kk], ha='center', va='bottom', fontsize=10)
plt.xlim([xTicks[0]-0.5, xTicks[-1]+0.5])
plt.ylim([-0.5, 13.5])
ax.invert_yaxis()
plt.xticks([])
plt.yticks([])
plt.box(False)
# plt.legend(*scatter_.legend_elements("sizes",2), loc="right", title="Percentage (%)")
# plt.savefig((dirName3+regionNameColor_all[ii][0]+'_PT_2_MO_projection_percentage.pdf'),format='pdf' )
plt.legend(*scatter_.legend_elements("sizes",2), loc="right", title="Percentage (%)")
# plt.savefig((dirName3+regionNameColor_all[ii][0]+'_PT_2_MO_projection_percentage_sizeLegend.pdf'),format='pdf' )


# In[7-1] heat map
for ii in range(3)[0:1]:
    nList = nList_all_[ii]
    CT_, PT_, IT_ = CT_PT(nList)
    if PT_:
        subbrUnique,parentbrUnique = pa.getTargetRegion(neuronList=PT_,st_level=st_level,root='root',higherLevel=higherLevel)
        # df2 = pa.getTargetProperty(neuronList=PT_, prop_=prop_)  
        with open((dirName3_1+'{}_df2_dataSum.pkl').format(regionNameColor_all[ii][0]), 'rb') as f:
            df2,dataSum = pickle.load(f)
        df2_0 = copy.deepcopy(df2)
        df2_0['Parent'] = pa.parentbrIpsi + pa.parentbrContra
        parent_ = df2_0.pop('Parent')
        df2_mean = df2.mean(axis=1)
        df2_0[df2_mean<thresholdNum_] = 0
        df2_0_rm0 = df2_0[(df2_0.T != 0).any()]
        df2_0_rm0[df2_0_rm0<thresholdNum_] = 0
        parent__ = parent_[df2_mean>=thresholdNum_]
        df2_0_rm0['Parent'] = parent__
        df2_0_rm0 = df2_0_rm0.drop('fibertracts-ipsi')
        parent__ = df2_0_rm0['Parent']
        
        rmSub = []
        for parent in parent__:
            for sub in df2_0_rm0.index:
                if sub == parent:
                    rmSub.append(sub)
        if rmSub:
            df2_0_rm0 = df2_0_rm0.drop(rmSub,axis=0)
        parent__ = df2_0_rm0.pop('Parent')
        
        # rgb = sns.color_palette("tab10",1+len(parent__.unique()))
        # if len(rgb) > 3:
        #     rgb.pop(3)
        rgb = sns.color_palette("tab20",2+len(parent__.unique()))
        # if len(rgb) > 6:
        #     rgb.pop(7)
        #     rgb.pop(6)
        lut1 = dict(zip(parent__.unique(),rgb ))
        c_parent = parent__.map(lut1)
        g = sns.clustermap(df2_0_rm0, fmt="d", metric='euclidean', method='ward', cmap='Reds',vmax=100,
                            xticklabels=False, yticklabels=True, row_cluster=False,row_colors=c_parent)
        species = pd.Series(data = c_parent)
        lut = dict(zip(pd.Series(parent__).unique(), species.unique()))
        handles = [Patch(facecolor=lut[Key]) for Key in lut]
        plt.legend(handles, lut, title='Parent',
                    bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
        fig = g.fig
        fig.savefig(dirName3_1+regionNameColor_all[ii][0]+('_heatmap_parentLegend_{}neurons.pdf').format(len(PT_)),format='pdf')
        
        df2_0_rm0[df2_0_rm0>=thresholdNum_] = 1
        num_ser = df2_0_rm0.T.sum()
        num_ser = num_ser/num_ser.max()*100
        dataSum = pd.DataFrame(num_ser)
        dataSumT = dataSum.T
        dataSumT.set_index(pd.Index(['Percentage (%)']),inplace=True)
        dataSum = dataSumT.T
        dataSum['Parent area'] = parent__
        dataSum['Brain area'] = dataSum.index
        dataSum['Soma area'] = regionNameColor_all[ii][0]    
        dataSum = dataSum.sort_values(by=['Soma area','Percentage (%)','Parent area','Brain area'],ascending=False,axis = 0)
        
        SD = sd.SankeyDiagram()
        SD.getNodes(dataSum,notValue=[3,2,1])
        SD.getLinkes(notValue=[3,1,2],value=0)
        pic = SD.pic(title=regionNameColor_all[ii][0]+'_PT projecting to MO',\
                   orient="vertical",position="bottom")
        pic.render(dirName3_1+regionNameColor_all[ii][0]+'_projection_percentage_sankey.html')
        
        # with open((dirName3_1+'{}_df2_dataSum.pkl').format(regionNameColor_all[ii][0]), 'wb') as f:
        #     pickle.dump((df2,dataSum), f)

# In[7-2] show neurons
for ii in range(3)[0:]:
    nList = nList_all_[ii]
    CT_, PT_, IT_ = CT_PT(nList)
    if PT_:
        pngName = regionNameColor_all[ii][0]+'_PT_to_MO'
        neuronvis = nv.neuronVis((800,600))
        neuronvis.addRegion(regionNameColor_all[ii][0],[0,0,0])
        neuronvis.addRegion(regionNameColor_t[0],[0,0,0])
        neuronvis.render.setBackgroundColor([1,1,1])
        neuronvis.addNeuronByList(PT_,color=regionNameColor_all[ii][1],somaColor=1-np.array(regionNameColor_all[ii][1]),\
                                  axonColor=regionNameColor_all[ii][1],mirrorToRight=True,somaHide=False,axonHide=False,dendriteHide=True)
        neuronvis.render.setLineWidth(1)
        re.save3View(dirName3_1, pngName=pngName,dist=20000,neuronvis=neuronvis)
        neuronvis.render.run()
        neuronvis.render.savepng(dirName3_1+'manual_'+pngName+'.png')
        neuronvis.render.closeWindow()





