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
import SwcLoader
import IONData
iondata = IONData.IONData()
import RenderEdges
re = RenderEdges.RenderEdges()
from tqdm import tqdm
from sklearn.decomposition import PCA
import NeuronListID as NLID
nlID = NLID.NeuronListID()
import nrrd
import BrainRegion as BR 
br = BR.BrainRegion()
br.praseJson()
_,FP = iondata.getAnnotation()
annotation, _ = nrrd.read(FP)
from tqdm import tqdm
import math
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats import multicomp



layer = [120, 400, 570, 850, 1200] # in micron, SS results employing ../neuronVis/LayerThickness.py
layerName = ['L1','L2/3','L4','L5','L6']

# In[0-0]
pa = copy.deepcopy(pa_0)
# regionNameColor = ['SS',[0,0,1]]
regionNameColor_s = pa.setSourceRegion('SSp',color = [1, 0, 1])
regionNameColor_t = pa.setTargetRegion('SSp',color = [0, 1, 0])
thresholdNum = 5
# In[0]
neuronList = pa.getNeuronList(checkSwc=False,side='onlyipsi',thresholdNum=thresholdNum,prop_='terminal',exclude='02',local=True)
neuronList = nlID.listAddInfo(neuronList)
nL_123 = [];    nL_4 = [];      nL_5 = [];      nL_6 = [];      nL_wt = []
for n in neuronList:
    if n['mouseline']:
        if 'Cux2' in n['mouseline'] or 'Wfs1' in n['mouseline'] or 'PlexinD1' in n['mouseline']:
            nL_123.append(n)
        elif 'Rorb' in n['mouseline'] or 'Scnn1a' in n['mouseline']:
            nL_4.append(n)
        elif 'Rbp4' in n['mouseline'] or 'Tlx3' in n['mouseline']:
            nL_5.append(n)
        elif 'Ntsr1' in n['mouseline'] or 'Tle4' in n['mouseline']:
            nL_6.append(n)
        else:
            print(n['mouseline'])
            nL_wt.append(n)
    else:
        nL_wt.append(n)
neuronList_=[]
neuronList_.extend(nL_123)
neuronList_.extend(nL_4)
neuronList_.extend(nL_5)
neuronList_.extend(nL_6)
neuronList = nL_4
# In[0-1]
# dirName = '../resource/SS_2_VIS/'
dirName = '../resource/'+regionNameColor_s[0]+'_2_'+regionNameColor_t[0]+'Local_20231107_layer4analysis/'
if not os.path.exists(dirName):
    os.mkdir(dirName)

# In[1] get depth    
pa.getSomaPosition(neuronList)
pa.getSomaDepth()
endD = pa.getEndDepth()
nList = pa.nList

# In[2] get median depth
endDepthMedian = []
endNum_ = []
for d in endD:
    endDepthMedian.append(np.median(np.asarray(d)))
    endNum_.append(len(d))

somaD = pa.somaDepth
somaD = list(np.asarray(somaD)[np.asarray(endNum_)>thresholdNum])
endDepthMedian = list(np.asarray(endDepthMedian)[np.asarray(endNum_)>thresholdNum])
nList = list(np.asarray(nList)[np.asarray(endNum_)>thresholdNum])
pa.nList = nList

somaP = pa.somaPosition
somaP = list(np.asarray(somaP)[np.asarray(endNum_)>thresholdNum])
endP = pa.endPosition
endP = list(np.asarray(endP)[np.asarray(endNum_)>thresholdNum])
# nListID = []
# for n in nList:
#     nListID.append(n['sampleid']+'_'+n['name'][:-4])
nListID = nlID.list2ID(nList)
nList = nlID.listAddInfo(nList)

# In[3] plot
fig = plt.figure()
ax = fig.add_subplot(1, 1, 1)  
ax.set_xlabel("Depth of soma ($\mu$m)")
ax.set_ylabel("Median depth of terminals ($\mu$m)")
ax.set_xlim([0,1250])
ax.set_ylim([0,1250])
ax.scatter(somaD, endDepthMedian)
r_value, p_value = pearsonr(somaD, endDepthMedian)
ax.text(1000, 150, ('r = {:.2f}\np = {:.4f}').format(r_value, p_value),\
        fontdict={'va':'center', 'ha':'left', 'fontsize':10}) 
# fig.savefig((dirName+'somaD_vs_medianEndD_{:d}neuronds.png').format(len(somaD)))
fig.savefig((dirName+'somaD_vs_medianEndD_{:d}neuronds.pdf').format(len(somaD)),format='pdf')

# In[4] layer analysis
# layerTag = []
# s_layer123 = []; i_layer123 = []
# s_layer4 = []; i_layer4 = []
# s_layer5 = []; i_layer5 = []
# s_layer6 = []; i_layer6 = []
# endNum = []; e_layer1 = []
# e_layer23 = []; e_layer4 = []
# e_layer5 = []; e_layer6 = []
# for ii in tqdm( range(len(somaD)) ):
#     regionID = annotation[int(somaP[ii].x/10),int(somaP[ii].y/10),int(somaP[ii].z/10)]
#     brainRegion = br.getRegion(id=regionID)
#     if '1' in brainRegion.name or '2' in brainRegion.name:
#         s_layer123.append(somaD[ii])
#         i_layer123.append(ii)
#         tag = 'Layer 123'
#     elif '4' in brainRegion.name:
#         s_layer4.append(somaD[ii])
#         i_layer4.append(ii)
#         tag = 'Layer 4'
#     elif '5' in brainRegion.name:
#         s_layer5.append(somaD[ii])
#         i_layer5.append(ii)
#         tag = 'Layer 5'
#     elif '6' in brainRegion.name:
#         s_layer6.append(somaD[ii])
#         i_layer6.append(ii)
#         tag = 'Layer 6'
#     layerTag.append(tag)
#     endNum.append(len(endP[ii]))
#     num1 = 0;   num23 = 0;    num4 = 0;   num5 = 0;    num6 = 0
#     for end_ in endP[ii]:
#         regionID = annotation[int(end_.x/10),int(end_.y/10),int(end_.z/10)]
#         brainRegion = br.getRegion(id=regionID)
#         if '1' in brainRegion.name:
#             num1 += 1
#         elif '2' in brainRegion.name:
#             num23 += 1
#         elif '4' in brainRegion.name:
#             num4 += 1
#         elif '5' in brainRegion.name:
#             num5 += 1
#         elif '6' in brainRegion.name:
#             num6 += 1
#     e_layer1.append(num1)
#     e_layer23.append(num23)
#     e_layer4.append(num4)
#     e_layer5.append(num5)
#     e_layer6.append(num6)
#     # np.median(endNum)
#     # np.std(endNum)
#     # np.percentile(endNum,(25,50,75))
#     # counts, bins, _ = plt.hist(endNum,bins=70)
#     outLierID = list(np.where(np.asanyarray(endNum)<=5)[0])
layerTag = []
s_layer123 = []; i_layer123 = []
s_layer4 = []; i_layer4 = []
s_layer5 = []; i_layer5 = []
s_layer6 = []; i_layer6 = []
endNum = []; e_layer1 = []
e_layer23 = []; e_layer4 = []
e_layer5 = []; e_layer6 = []
for ii in tqdm( range(len(somaD)) ):
    # regionID = annotation[int(somaP[ii].x/10),int(somaP[ii].y/10),int(somaP[ii].z/10)]
    # brainRegion = br.getRegion(id=regionID)
    # if '1' in brainRegion.name or '2' in brainRegion.name:
    if '123' in nList[ii]['genelayer']:
        s_layer123.append(somaD[ii])
        i_layer123.append(ii)
        tag = 'Layer 123'
    elif '4' in nList[ii]['genelayer']:
        s_layer4.append(somaD[ii])
        i_layer4.append(ii)
        tag = 'Layer 4'
    elif '5' in nList[ii]['genelayer']:
        s_layer5.append(somaD[ii])
        i_layer5.append(ii)
        tag = 'Layer 5'
    elif '6' in nList[ii]['genelayer']:
        s_layer6.append(somaD[ii])
        i_layer6.append(ii)
        tag = 'Layer 6'
    layerTag.append(tag)
    endNum.append(len(endP[ii]))
    num1 = 0;   num23 = 0;    num4 = 0;   num5 = 0;    num6 = 0
    for end_ in endP[ii]:
        regionID = annotation[int(end_.x/10),int(end_.y/10),int(end_.z/10)]
        brainRegion = br.getRegion(id=regionID)
        if '1' in brainRegion.name:
            num1 += 1
        elif '2' in brainRegion.name:
            num23 += 1
        elif '4' in brainRegion.name:
            num4 += 1
        elif '5' in brainRegion.name:
            num5 += 1
        elif '6' in brainRegion.name:
            num6 += 1
    e_layer1.append(num1)
    e_layer23.append(num23)
    e_layer4.append(num4)
    e_layer5.append(num5)
    e_layer6.append(num6)
    # np.median(endNum)
    # np.std(endNum)
    # np.percentile(endNum,(25,50,75))
    # counts, bins, _ = plt.hist(endNum,bins=70)
    outLierID = list(np.where(np.asanyarray(endNum)<=5)[0])

# In[5] build date frame
df = pd.DataFrame(0, index=range(8), columns=range(len(somaD)))
df.loc[0] = np.asarray(e_layer1)/endNum
df.loc[1] = np.asarray(e_layer23)/endNum
df.loc[2] = np.asarray(e_layer4)/endNum
df.loc[3] = np.asarray(e_layer5)/endNum
df.loc[4] = np.asarray(e_layer6)/endNum
df.loc[5] = somaD
df.loc[6] = layerTag
df.loc[7] = endNum
df.index = ['Layer 1','Layer 23','Layer 4','Layer 5','Layer 6','Depth of soma',
            'Layer of soma','Number of terminal']
ndf = df.drop(columns=outLierID)
terminalDepthMedian = [i for num,i in enumerate(endDepthMedian) if num not in outLierID]
somaD_ = [i for num,i in enumerate(somaD) if num not in outLierID]
nListID_ = [i for num,i in enumerate(nListID) if num not in outLierID]
nList_ = [i for num,i in enumerate(nList) if num not in outLierID]
ndf.columns = nListID_
dfT = ndf.sort_values(by=['Layer of soma','Depth of soma'],axis = 1).T
somaDepth = dfT.pop('Depth of soma')
somaLayer = dfT.pop('Layer of soma')
terminalNum = dfT.pop('Number of terminal')

# In[3-1] plot
fig = plt.figure()
ax = fig.add_subplot(1, 1, 1)  
ax.set_xlabel("Depth of soma ($\mu$m)")
ax.set_ylabel("Median depth of terminals ($\mu$m)")
ax.set_xlim([0,1250])
ax.set_ylim([0,1250])
ax.scatter(somaD_, terminalDepthMedian)
r_value, p_value = pearsonr(somaD_, terminalDepthMedian)
ax.text(1000, 150, ('r = {:.2f}\np = {:.4f}').format(r_value, p_value),\
        fontdict={'va':'center', 'ha':'left', 'fontsize':10}) 
# fig.savefig((dirName+'somaD_vs_medianEndD_{:d}neuronds.png').format(len(nListID_)))
fig.savefig((dirName+'somaD_vs_medianEndD_{:d}neuronds.pdf').format(len(nListID_)),format='pdf')

# In[6] dendrogram
cutTree = 3
# dfT.loc[0:,regionNameColor_s[0][:2]+'-ipsi'] = 0
dfT = dfT.loc[~(dfT==0).all(axis=1), :]

dfT = dfT.reset_index(drop = True)
Z = hierarchy.linkage(dfT,  method='ward',
                      metric='euclidean', optimal_ordering=False)
fig = plt.figure(figsize=(3.5, 1.5), dpi=300)
ax = fig.add_subplot(1, 1, 1) 
ax.set_ylabel("Distance") 
color_list = ['r','g','b','c','m','y','chocolate','gold','lawngreen','dodgerblue','blueviolet','hotpink',
              'lightcoral','darkred','orangered','saddlebrown','orange','khaki','yellowgreen','lightgreen',
              'cyan','skyblue','slateblue','indigo','violet','deeppink','pink','gray']
hierarchy.set_link_color_palette(color_list)
dn = hierarchy.dendrogram(Z, labels=['']*(Z.shape[0]+1),color_threshold=cutTree,
                          above_threshold_color='k')
fig.savefig((dirName+'dendrogram_{:d}neuronds.pdf').format(len(nListID_)),format='pdf')

# In[6] cut tree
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
    cluster.append(color_list_dic.get(i)) 
    
dfT['Cluster'] = cluster
clusterTag = sorted(np.unique(cluster))
print(clusterTag)
cluster_ = dfT.pop("Cluster")
# In[6-0] clustermap
ndf = dfT.T.astype(float)
# fig = plt.figure()
# g = sns.heatmap(ndf,cmap='plasma')
lut1 = dict(zip(somaLayer.unique(), sns.color_palette("tab10",len(somaLayer.unique()))*2))
c_layer = somaLayer.map(lut1)

# c_cent = (len(clusterTag)*2+3)//2
# cc = sns.diverging_palette(10,100, s=80, l=30, n=len(clusterTag)*2+3)
# cc.remove(cc[c_cent]);  cc.remove(cc[c_cent-1]);  cc.remove(cc[c_cent-1])
# cc = cc[0::2]
# lut2 = dict(zip(cluster_.unique(),cc))
# c_cluster = cluster_.map(lut2)
lut2 = dict(zip(sorted(cluster_.unique()),color_list))
c_cluster = cluster_.map(lut2)
g = sns.clustermap(ndf, method='ward', metric='euclidean',cmap='plasma',
                   row_cluster=False,col_cluster=True,col_colors=[c_cluster,c_layer])

# species = pd.Series(data = c_layer)
# lut = dict(zip(pd.Series(somaLayer).unique(), species.unique()))
# handles = [Patch(facecolor=lut[Key]) for Key in lut]
# plt.legend(handles, lut, title='Layer of soma',
#             bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')

species = pd.Series(data = c_cluster)
lut = dict(zip(pd.Series(cluster_).unique(), species.unique()))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Cluster',
            bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')

# g.figure.savefig((dirName+'somaLayer_vs_EndLayer_{:d}neuronds_cluster_clusterLegend.png').format(len(nListID_)))
g.figure.savefig((dirName+'somaLayer_vs_EndLayer_{:d}neuronds_cluster_clusterLegend.pdf').format(len(nListID_)),format='pdf')

g = sns.clustermap(ndf, method='ward', metric='euclidean',cmap='plasma',
                   row_cluster=False,col_cluster=False,col_colors=c_layer)
species = pd.Series(data = c_layer)
lut = dict(zip(pd.Series(somaLayer).unique(), species.unique()))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Layer of soma',
            bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
# g.figure.savefig((dirName+'somaLayer_vs_EndLayer_{:d}neuronds_layerLegend.png').format(len(nListID_)))
g.figure.savefig((dirName+'somaLayer_vs_EndLayer_{:d}neuronds_layerLegend.pdf').format(len(nListID_)),format='pdf')

# In[6-1] show neuron
clusterSorted = cluster_.sort_values()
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
            clusterNeuronList.append(nList[clusterSortedDf['index'][ii]])
            jj = ii
            if ii == len(clusterSorted)-1:
                with open((dirName+regionNameColor_s[0]+'_neuronList_cluster_{:0>3d}_{:0>3d}cells.json').\
                          format(tag,len(clusterNeuronList)), 'w') as result_file:
                    json.dump(clusterNeuronList, result_file) 
                neuronvis.addNeuronByList(clusterNeuronList,mirrorToRight=True,
                                          color=colormap[colorIndex],somaColor=[(0.3,0.3,0.3)],dendriteHide=True)                
                colorIndex = (colorIndex+1) % len(colormap)
                neuronvis.addRegion(regionNameColor_s[0],regionNameColor_s[1])
                neuronvis.addRegion(regionNameColor_t[0],regionNameColor_t[1])
                neuronvis.render.setLineWidth(1)
                neuronvis.render.setBackgroundColor([1,1,1])
                neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
                neuronvis.render.savepng((dirName+regionNameColor_s[0]+'_cluster_{:0>3d}_{:0>3d}cells_dorsal_{}.png').\
                                          format(tag,len(clusterNeuronList),color_list[colorIndex]))
                neuronvis.render.setLookAt(eye=(0,0,20000),center=(0,0,0),up=(-1,0,0)) # right
                neuronvis.render.savepng((dirName+regionNameColor_s[0]+'_cluster_{:0>3d}_{:0>3d}cells_right_{}.png').\
                                          format(tag,len(clusterNeuronList),color_list[colorIndex]))
                neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
                neuronvis.render.savepng((dirName+regionNameColor_s[0]+'_cluster_{:0>3d}_{:0>3d}cells_posterior_{}.png').\
                                          format(tag,len(clusterNeuronList),color_list[colorIndex]))
                neuronvis.clear() 
                cellNum.append(len(clusterNeuronList))
        else:
            with open((dirName+regionNameColor_s[0]+'_neuronList_cluster_{:0>3d}_{:0>3d}cells.json').\
                      format(tag,len(clusterNeuronList)), 'w') as result_file:
                json.dump(clusterNeuronList, result_file)   
            neuronvis.addNeuronByList(clusterNeuronList,mirrorToRight=True,
                                      color=colormap[colorIndex],somaColor=[(0.3,0.3,0.3)],dendriteHide=True)                
            colorIndex = (colorIndex+1) % len(colormap)
            neuronvis.addRegion(regionNameColor_s[0],regionNameColor_s[1])
            neuronvis.addRegion(regionNameColor_t[0],regionNameColor_t[1])
            neuronvis.render.setLineWidth(1)
            neuronvis.render.setBackgroundColor([1,1,1])
            neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
            neuronvis.render.savepng((dirName+regionNameColor_s[0]+'_cluster_{:0>3d}_{:0>3d}cells_dorsal_{}.png').\
                                      format(tag,len(clusterNeuronList),color_list[colorIndex]))
            neuronvis.render.setLookAt(eye=(0,0,20000),center=(0,0,0),up=(-1,0,0)) # right
            neuronvis.render.savepng((dirName+regionNameColor_s[0]+'_cluster_{:0>3d}_{:0>3d}cells_right_{}.png').\
                                      format(tag,len(clusterNeuronList),color_list[colorIndex]))
            neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
            neuronvis.render.savepng((dirName+regionNameColor_s[0]+'_cluster_{:0>3d}_{:0>3d}cells_posterior_{}.png').\
                                      format(tag,len(clusterNeuronList),color_list[colorIndex]))
            neuronvis.clear() 
            cellNum.append(len(clusterNeuronList))
            jj += 1
            break
neuronvis.render.closeWindow()

# In[6-1] show dendrite
for tag in clusterTag[:]:
    with open((dirName+regionNameColor_s[0]+'_neuronList_cluster_{:0>3d}_{:0>3d}cells.json').format(tag,cellNum[tag]), 'r') as result_file:
        neuronList_ = json.load(result_file)   
        print(len(neuronList_))
    dirName_0 = dirName + ('dendrite_cluster_{:0>3d}/').format(tag)
    if not os.path.exists(dirName_0):
        os.mkdir(dirName_0)
    for neuron in tqdm(neuronList_[:]):
        pngName = neuron['mouseline']+neuron['sampleid']+neuron['name']
        tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
        re.buildDendrite(tree,trans=[6600,4000,5700])
        if re.dendrite:
            re.renderTree(tree=re.dendrite,lineWidth=2,color=colormap[tag],somaColor=[1,1,1],backgroundColor=[1,1,1],
                       clearRoot=True,clearRegion=True,axis_=False,neuronvis=[],clip=[])
            # re.render3D()
            re.save3View(dirName_0,pngName,dist=1000)
            re.neuronvis.render.closeWindow()





















