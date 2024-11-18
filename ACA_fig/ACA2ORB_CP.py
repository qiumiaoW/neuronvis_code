# -*- coding: utf-8 -*-
"""
Created on Tue Aug 23 13:55:07 2022

@author: Xie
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
pa_0 = PA.ProjectionAna()
import IONData
iondata = IONData.IONData()
import RenderEdges
re = RenderEdges.RenderEdges()
from tqdm import tqdm
from sklearn.decomposition import PCA
import nrrd
import BrainRegion as BR 
br = BR.BrainRegion()
br.praseJson()
import cv2
import pickle
import NeuronListID as NLID
nlID = NLID.NeuronListID()
import RenderEdges
re = RenderEdges.RenderEdges()
import SankeyDiagram as sd
import plotly.express as pex


# layer = [120, 400, 570, 850, 1200] # in micron, SS results employing ../neuronVis/LayerThickness.py
# layerName = ['L1','L2/3','L4','L5','L6']

# In[0-0]
regionNameColor_s = pa_0.setSourceRegion('ACA',color = [(1, 0, 1)])
pa1 = copy.deepcopy(pa_0)
pa2 = copy.deepcopy(pa_0)
# regionNameColor = ['SS',[0,0,1]]
regionNameColor_t1 = pa1.setTargetRegion('ORB',color = [(0, 1, 0)])
regionNameColor_t2 = pa2.setTargetRegion('CP',color = [(0, 0, 1)])
thresholdNum = 5
prop_ = 'terminal'
side = 'ip'

# # AP2x[-1000*float(p['B'])+5472], DV2y[1000*float(p['D'])], ML2z[float(p['L'])*1000+5700]
# B1 = 1.6; B2 = 0 # in mm, from bregma
# x1 = (-1000*float(B1)+5472) # in um
# x2 = (-1000*float(B2)+5472)
# lim = [[x1,0,0],[x2,8000,11400]] # [[0,0,0],[13200,8000,11400]]
# In[0]
neuronList1 = pa1.getNeuronList(checkSwc=False,side=side,thresholdNum=thresholdNum,prop_=prop_,somaLim=[])
neuronList2 = pa2.getNeuronList(checkSwc=False,side=side,thresholdNum=thresholdNum,prop_=prop_,somaLim=[])

# neuronList1_1 = pa1.getNeuronList(checkSwc=False,neuronList=neuronList2,side=side,thresholdNum=thresholdNum,prop_=prop_,somaLim=[])

# In[0-1]
# dirName = '../resource/SS_2_VIS/'
dirName0 = '../resource/'+regionNameColor_s[0]+'_2_'+regionNameColor_t1[0]+'_or_'+regionNameColor_t2[0]+'_20241106/'
if not os.path.exists(dirName0):
    os.mkdir(dirName0)

# with open(('../resource/ACA_2_ORB_20240516/onlyip_234/neuronList.pkl'), 'rb') as result_file:
#     neuronList = pickle.load(result_file)
    
# dirName = dirName0+side+'_{:}/'.format(len(neuronList))
# if not os.path.exists(dirName):
#     os.mkdir(dirName)
with open((dirName0+'neuronList1_2.pkl'), 'wb') as result_file:
    pickle.dump((neuronList1,neuronList2), result_file) 

neuronList1_id = nlID.list2ID(neuronList1)
neuronList2_id = nlID.list2ID(neuronList2)
neuronList_id = list( set(neuronList1_id).union(set(neuronList2_id)) )
neuronList = nlID.ID2List(neuronList_id)

# In[1] terminal num analysis
st_ = 8
pa = copy.deepcopy(pa_0)
pa.getTargetRegion(neuronList=neuronList,st_level=st_,root='root',higherLevel=False)
# pa.getParentbr(['ORB','CP'])
df_ = pa.getTargetProperty(neuronList=neuronList,prop_=prop_,somaSide='unknown')
df1 = copy.deepcopy(df_)

with open((dirName0+'df_.pkl'), 'wb') as result_file:
    pickle.dump(df_, result_file)
# In[1-1]
thresholdNum_ = 1 # mean threshold number
df1_0 = copy.deepcopy(df_)
df1['Parent'] = pa.parentbrIpsi + pa.parentbrContra
parent_ = df1.pop('Parent')
df1_mean = df1_0.mean(axis=1)
df1_0[df1_mean<thresholdNum_] = 0
df1_0_rm0 = df1_0[(df1_0.T != 0).any()]
# df1_0_rm0[df1_0_rm0<thresholdNum_] = 0
parent__ = parent_[df1_mean>=thresholdNum_]

dirName = dirName0+'all_areas/'
if not os.path.exists(dirName):
    os.mkdir(dirName)

# In[1-2] cluster
# dfT = pd.concat([df1_0.T['ORB-ipsi'],df1_0.T['CP-ipsi']],axis=1)
dfT = df1_0.T

cutTree = 1350 # 11 for VIS
Z = hierarchy.linkage(dfT,  method='ward',
                      metric='euclidean', optimal_ordering=False)
fig = plt.figure(figsize=(3.5, 1.5), dpi=300)
ax = fig.add_subplot(1, 1, 1) 
ax.set_ylabel("Distance") 
# color_list = ['r','g','b','c','m','y','chocolate','gold','lawngreen','dodgerblue','blueviolet','hotpink','gray']
color_list = ['darkmagenta','darkgreen','darkcyan','darkred','magenta','limegreen','cyan','red','dodgerblue']
hierarchy.set_link_color_palette(color_list)
dn = hierarchy.dendrogram(Z, labels=['']*(Z.shape[0]+1),color_threshold=cutTree,
                          above_threshold_color='k')
fig.savefig((dirName+'dendrogram_cutTree{}.pdf').format(cutTree),format='pdf')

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
dfT['Cluster'] = cluster_n
clusterTag = sorted(np.unique(cluster_n))
print(clusterTag)
cluster_ = dfT.pop("Cluster")

# In[1-3] heat map
df2T = copy.deepcopy(df1_0_rm0.T)
df2T['Cluster'] = cluster_
df2T['CP'] = df2T['CP-ipsi']//20*20
df2TT = df2T.T.sort_values(by=['Cluster','CP','ORB-ipsi'],ascending=[True,True,True],axis = 1)
df2TT = df2TT.drop('CP')
cluster__ = df2TT.T['Cluster']
df2TT_ = df2TT.drop('Cluster')

rgb = sns.color_palette("tab20",len(parent__.unique()))
# rgb = sns.color_palette("tab10",1+len(parent__.unique()))
# if len(rgb) > 3:
#     rgb.pop(3)
# rgb = sns.color_palette("tab20",2+len(parent__.unique()))
# if len(rgb) > 7:
#     rgb.pop(7)
#     rgb.pop(6)
# elif len(rgb) == 7:
#     rgb.pop(6)
lut1 = dict(zip(parent__.unique(),rgb ))
c_parent = parent__.map(lut1)
lut2 = dict(zip(sorted(cluster_.unique()),color_list))
c_cluster = cluster__.map(lut2)
g = sns.clustermap(df2TT_, fmt="d", metric='euclidean', method='ward', cmap='Reds',vmax=100,
                    xticklabels=False, yticklabels=True, row_cluster=False,col_cluster=True,
                    row_colors=c_parent,col_colors=[c_cluster])
species = pd.Series(data = c_parent)
lut = dict(zip(pd.Series(parent__).unique(), species.unique()))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
# plt.legend(handles, lut, title='Parent',
#             bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
plt.legend(handles, lut, title='Parent',
            bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='center left')
fig = g.fig
fig.savefig(dirName+('heatmap_cutTree{}_parentLegend_{}neurons.pdf').format(cutTree,len(neuronList)),format='pdf')

# In[1-4] sort ORB
dirName = dirName0+'sort_ORB/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
    
thresholdNum_ORB = 20
df2T = copy.deepcopy(df1_0_rm0.T)
df2T['ORB'] = df2T['ORB-ipsi']//thresholdNum_ORB*thresholdNum_ORB
df2T['Cluster'] = 2
df2T['Cluster'][df2T['ORB-ipsi']<thresholdNum_ORB] = 1
df2TT = df2T.T.sort_values(by=['ORB','CP-ipsi'],ascending=[True,False],axis = 1)
df2TT = df2TT.drop('ORB')
cluster__ = df2TT.T['Cluster']
df2TT_ = df2TT.drop('Cluster')

rgb = sns.color_palette("tab20",len(parent__.unique()))
# rgb = sns.color_palette("tab10",1+len(parent__.unique()))
# if len(rgb) > 3:
#     rgb.pop(3)
# rgb = sns.color_palette("tab20",2+len(parent__.unique()))
# if len(rgb) > 7:
#     rgb.pop(7)
#     rgb.pop(6)
# elif len(rgb) == 7:
#     rgb.pop(6)
lut1 = dict(zip(parent__.unique(),rgb ))
c_parent = parent__.map(lut1)
lut2 = dict(zip(sorted(cluster_.unique()),color_list))
c_cluster = cluster__.map(lut2)
g = sns.clustermap(df2TT, fmt="d", metric='euclidean', method='ward', cmap='Reds',vmax=50,
                    xticklabels=False, yticklabels=True, row_cluster=False,col_cluster=False,
                    row_colors=c_parent,col_colors=[c_cluster])
species = pd.Series(data = c_parent)
lut = dict(zip(pd.Series(parent__).unique(), species.unique()))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
# plt.legend(handles, lut, title='Parent',
#             bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
plt.legend(handles, lut, title='Parent',
            bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='center left')
fig = g.fig
fig.savefig(dirName+('heatmap_thresholdNum_ORB_{}_parentLegend_{}neurons.pdf').format(thresholdNum_ORB,len(neuronList)),format='pdf')


# In[2] show neuron
clusterSorted = cluster__.sort_values()
clusterSortedDf=pd.DataFrame(clusterSorted)
clusterSortedDf.reset_index(inplace=True)
neuronvis = nv.neuronVis((800,600))
colorIndex = 0
jj = 0
cellNum = []
for tag in clusterTag:
    print('cluster:',tag)
    clusterNeuronList =[]
    for ii in range(jj,len(clusterSorted)):
        # print(ii)
        if clusterSortedDf['Cluster'][ii] == tag:
            print(ii)
            # sampleid, name = clusterSorted.index[ii].split('-')
            # temp = {}
            # temp['sampleid'] = sampleid
            # temp['name'] = name
            clusterNeuronList.append(nlID.ID2List( [clusterSortedDf['index'][ii]],sampleidRange=[0,6],neuronidRange=[7,10] )[0])
            jj = ii
            if ii == len(clusterSorted)-1:
                with open((dirName+'neuronList_cluster_{:0>3d}_{:0>3d}cells.json').\
                          format(tag,len(clusterNeuronList)), 'w') as result_file:
                    json.dump(clusterNeuronList, result_file) 
                neuronvis.addNeuronByList(clusterNeuronList,mirrorToRight=True,
                                          color=colormap[colorIndex],somaColor=[(0.3,0.3,0.3)],dendriteHide=True)                
                colorIndex = (colorIndex+1) % len(colormap)
                neuronvis.addRegion(regionNameColor_s[0],regionNameColor_s[1])
                neuronvis.addRegion(regionNameColor_t1[0],regionNameColor_t1[1])
                neuronvis.addRegion(regionNameColor_t2[0],regionNameColor_t2[1])
                neuronvis.render.setLineWidth(1)
                neuronvis.render.setBackgroundColor([1,1,1])
                pngName = 'cluster_{:0>3d}_{:0>3d}cellsl_{}'.\
                            format(tag,len(clusterNeuronList),color_list[colorIndex])
                re.save3View(dirName,pngName,dist=15000,neuronvis=neuronvis)
                neuronvis.clear() 
                cellNum.append(len(clusterNeuronList))
        else:
            with open((dirName+'neuronList_cluster_{:0>3d}_{:0>3d}cells.json').\
                      format(tag,len(clusterNeuronList)), 'w') as result_file:
                json.dump(clusterNeuronList, result_file)   
            neuronvis.addNeuronByList(clusterNeuronList,mirrorToRight=True,
                                      color=colormap[colorIndex],somaColor=[(0.3,0.3,0.3)],dendriteHide=True)                
            colorIndex = (colorIndex+1) % len(colormap)
            neuronvis.addRegion(regionNameColor_s[0],regionNameColor_s[1])
            neuronvis.addRegion(regionNameColor_t1[0],regionNameColor_t1[1])
            neuronvis.addRegion(regionNameColor_t2[0],regionNameColor_t2[1])
            neuronvis.render.setLineWidth(1)
            neuronvis.render.setBackgroundColor([1,1,1])
            pngName = 'cluster_{:0>3d}_{:0>3d}cellsl_{}'.\
                        format(tag,len(clusterNeuronList),color_list[colorIndex])
            re.save3View(dirName,pngName,dist=15000,neuronvis=neuronvis)
            neuronvis.clear() 
            cellNum.append(len(clusterNeuronList))
            jj += 1
            break
neuronvis.render.closeWindow()

# In[3] sankey
df3 = copy.deepcopy(df2TT_)
df3[df3>0] = 1

df1_0_rm0_all = []
parent___all = []
ii = 1
column__ = []
nL_cluster = []
for nID in df3.T.index:
    try:
        cluster__[ii]
        if cluster__[ii] == cluster__[ii-1]:
            column__.append(nID)
        else:
            column__.append(nID)
            df1_0_rm0_clusterModality = df3[column__]
            
            df_rm0 = df1_0_rm0_clusterModality[(df1_0_rm0_clusterModality.T != 0).any()]
            parent___ = parent__[(df1_0_rm0_clusterModality.T != 0).any()]
            
            df1_0_rm0_all.append(df_rm0)
            parent___all.append(parent___)
            column__ = []
    except:
        column__.append(nID)
        df1_0_rm0_clusterModality = df3[column__]
        
        df_rm0 = df1_0_rm0_clusterModality[(df1_0_rm0_clusterModality.T != 0).any()]
        parent___ = parent__[(df1_0_rm0_clusterModality.T != 0).any()]
        
        df1_0_rm0_all.append(df_rm0)
        parent___all.append(parent___)
        column__ = []
    ii += 1
    
    if not column__:
        c_ = cluster__[ii-2]
        num_ser = df_rm0.T.sum()
        num_ser = num_ser/num_ser.max()*100
        dataSum = pd.DataFrame(num_ser)
        dataSumT = dataSum.T
        dataSumT.set_index(pd.Index(['Percentage (%)']),inplace=True)
        dataSum = dataSumT.T
        dataSum['Parent area'] = parent__
        dataSum['Brain area'] = dataSum.index
        dataSum['Soma area'] = regionNameColor_s[0]
        dataSum = dataSum[dataSum['Percentage (%)']>=10]
        dataSum = dataSum.sort_values(by=['Percentage (%)','Parent area','Brain area'],ascending=False,axis = 0)
        
        fig = pex.parallel_categories(dataSum,dimensions=['Soma area','Parent area', 'Brain area'],
                        color="Percentage (%)", color_continuous_scale=pex.colors.sequential.Inferno)
        fig.write_image(dirName+'cluster{}_thresholdNum_ORB_{}'.format(c_,thresholdNum_ORB)+\
                   '_st{}_{}neurons_projection_percentage_sankey.pdf'.format(st_,df_rm0.shape[1]),format='pdf')
        
        SD = sd.SankeyDiagram()
        SD.getNodes(dataSum,notValue=[3,2,1])
        SD.getLinkes(notValue=[3,1,2],value=0)
        pic = SD.pic(title='({} neurons)'.format(df_rm0.shape[1]))
        pic.render(dirName+'cluster{}_thresholdNum_ORB_{}'.format(c_,thresholdNum_ORB)+\
                   '_st{}_{}neurons_projection_percentage_sankey.html'.format(st_,df_rm0.shape[1]))
        nL_id = df_rm0.T.index
        nL_ = nlID.ID2List(nL_id,sampleidRange=[0,6],neuronidRange=[7,10])
        nL_cluster.append(nL_)




