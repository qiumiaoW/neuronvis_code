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
regionNameColor_s = pa.setSourceRegion('SSs',color = [1, 0, 1])
regionNameColor_t = pa.setTargetRegion('SSp',color = [0, 1, 0])
thresholdNum = 5
# In[0]
neuronList = pa.getNeuronList(checkSwc=False,side='ipsi',thresholdNum=thresholdNum,prop_='terminal')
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
# In[0-1]
# dirName = '../resource/SS_2_VIS/'
dirName = '../resource/'+regionNameColor_s[0]+'_2_'+regionNameColor_t[0]+'_20231009/'
if not os.path.exists(dirName):
    os.mkdir(dirName)

# In[1] get depth    
pa.getSomaPosition(neuronList_)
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
fig = plt.figure()
Z = hierarchy.linkage(dfT, method='ward', metric='euclidean', optimal_ordering=False)
dn = hierarchy.dendrogram(Z, no_labels=False,color_threshold = cutTree,labels=(dfT.index))
ax = plt.gca()
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right')
sns.despine(trim=True, bottom=True)
ax.set_ylabel("Distance") 
# fig.savefig((dirName+'dendrogram_{:d}neuronds.png').format(len(nListID_)))
fig.savefig((dirName+'dendrogram_{:d}neuronds.pdf').format(len(nListID_)),format='pdf')

# In[6] cut tree
cluster = hierarchy.cut_tree(Z, height=cutTree) # Customized height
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

c_cent = (len(clusterTag)*2+3)//2
cc = sns.diverging_palette(10,100, s=80, l=30, n=len(clusterTag)*2+3)
cc.remove(cc[c_cent]);  cc.remove(cc[c_cent-1]);  cc.remove(cc[c_cent-1])
cc = cc[0::2]
lut2 = dict(zip(cluster_.unique(),cc))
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

# In[7] quantify
num_ = somaLayer.value_counts()
L123_ = dfT.iloc[:num_[0],:]
L4_ = dfT.iloc[num_[0]:num_[0:2].sum(),:]
L5_ = dfT.iloc[num_[0:2].sum():num_[0:3].sum(),:]
L6_ = dfT.iloc[num_[0:3].sum():num_[0:4].sum(),:]

L123_mean = L123_.mean(axis=0)*100
L123_sem = L123_.std(axis=0)/math.sqrt(num_[0])*100
L4_mean = L4_.mean(axis=0)*100
L4_sem = L4_.std(axis=0)/math.sqrt(num_[1])*100
L5_mean = L5_.mean(axis=0)*100
L5_sem = L5_.std(axis=0)/math.sqrt(num_[2])*100
L6_mean = L6_.mean(axis=0)*100
L6_sem = L6_.std(axis=0)/math.sqrt(num_[3])*100

fig1 = plt.figure(figsize=(6,1))
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.8
L_num = len(layerName)
xtick=np.asarray(range(L_num*4))
ax1.bar(x=xtick[:L_num],height=np.asanyarray(L123_mean),width=bar_width,label='',color=species.unique()[0])
ax1.bar(x=xtick[L_num:L_num*2]+0.5,height=np.asanyarray(L4_mean),width=bar_width,label='',color=species.unique()[1])
ax1.bar(x=xtick[L_num*2:L_num*3]+0.5*2,height=np.asanyarray(L5_mean),width=bar_width,label='',color=species.unique()[2])
ax1.bar(x=xtick[L_num*3:L_num*4]+0.5*3,height=np.asanyarray(L6_mean),width=bar_width,label='',color=species.unique()[3])
# ax1.invert_yaxis()
xtick_ = []
xtick_.extend(list(xtick[:L_num]))
xtick_.extend(list(xtick[L_num:L_num*2]+0.5))
xtick_.extend(list(xtick[L_num*2:L_num*3]+0.5*2))
xtick_.extend(list(xtick[L_num*3:L_num*4]+0.5*3))
plt.xticks(xtick_, layerName*4,rotation=45)
plt.ylabel('Percentage of \nterminal numbers (%)')
# plt.legend()

plt.errorbar(x=xtick_[:L_num],y=np.asanyarray(L123_mean),yerr=np.nan_to_num(np.asanyarray(L123_sem)),
             fmt='+',ms=0,ecolor=species.unique()[0],color=species.unique()[0],elinewidth=1,capsize=2,capthick=1)
plt.errorbar(x=xtick_[L_num:L_num*2],y=np.asanyarray(L4_mean),yerr=np.nan_to_num(np.asanyarray(L4_sem)),
             fmt='+',ms=0,ecolor=species.unique()[1],color=species.unique()[0],elinewidth=1,capsize=2,capthick=1)
plt.errorbar(x=xtick_[L_num*2:L_num*3],y=np.asanyarray(L5_mean),yerr=np.nan_to_num(np.asanyarray(L5_sem)),
             fmt='+',ms=0,ecolor=species.unique()[2],color=species.unique()[0],elinewidth=1,capsize=2,capthick=1)
plt.errorbar(x=xtick_[L_num*3:L_num*4],y=np.asanyarray(L6_mean),yerr=np.nan_to_num(np.asanyarray(L6_sem)),
             fmt='+',ms=0,ecolor=species.unique()[3],color=species.unique()[0],elinewidth=1,capsize=2,capthick=1)

plt.savefig(dirName+'barGraph_percentage_of_endNum.pdf',format='pdf')

dfT['SomaLayer'] = somaLayer
dfT.T.to_csv(dirName+'all_percentage.csv')
# In[7-2] one way ANOVA
L_all = [L123_, L4_, L5_, L6_]
somaLayer_ = list(sorted(set(somaLayer)))
ii = 0
p_anova = []
res0 = pd.DataFrame()
for sL in somaLayer_[:]:
    arr_ = np.asarray(L_all[ii])
    arr_name = []
    for ln in layerName:
        arr_name.extend([ln]*arr_.shape[0])
    arr__ = arr_.T.reshape(arr_.shape[0]*arr_.shape[1],1)
    data0 = pd.DataFrame()
    data0['Percentage'] = pd.DataFrame(arr__,dtype=np.float)
    data0['Layer'] = arr_name
    if arr_.shape[0] != 1:
        model = ols('Percentage ~ C(Layer)', data=data0).fit()
        anova_results = sm.stats.anova_lm(model, typ=2)
        p_anova.append(anova_results.iloc[0,-1])
    else:
        p_anova.append(np.nan)
    
    mc = multicomp.MultiComparison(data0['Percentage'],data0['Layer'])
    tukeyhsd_results = mc.tukeyhsd()
    # res2 = multicomp.pairwise_tukeyhsd(data0['Percentage'],data0['Layer'])
    
    
    pair_labels = list(mc.groupsunique[np.column_stack(tukeyhsd_results._multicomp.pairindices)])
    
    res0[sL] = tukeyhsd_results.pvalues
    ii += 1

res0 = res0.set_index(pd.Index(pair_labels))
ind = list(res0.index)
ind.append('ANOVA')

# In[7-3]
res0.loc[len(res0)] = p_anova # need F9
res0 = res0.set_index(pd.Index(ind))
res0.to_csv(dirName+'barGraph_percentage_of_endNum_pValue.csv',sep=',',index=True,header=True)

# res = res0.T
# res['ANOVA'] = p_anova
# res = res.T



# # In[6-1] cluster vis
# clusterSorted = cluster_.sort_values()
# clusterSortedDf=pd.DataFrame(clusterSorted)
# clusterSortedDf.reset_index(inplace=True)

# neuronvis = nv.neuronVis((800,600))
# jj = 0
# for tag in clusterTag[:]:
#     print('cluster:',tag)
#     clusterNeuronList =[]
#     for ii in range(jj,len(clusterSorted)):
#         # print(ii)
#         if clusterSortedDf['Cluster'][ii] == tag:
#             print(ii)
#             sampleid, name = clusterSorted.index[ii].split('_')
#             temp = {}
#             temp['sampleid'] = sampleid
#             temp['name'] = name+'.swc'
#             clusterNeuronList.append(temp)
#             jj = ii
#             if ii == len(clusterSorted)-1:
#                 _, somaRegion = pa.getSomaPosition(clusterNeuronList, st_level = 9)
#                 print(somaRegion)
#                 with open((dirName+'neuronList_somaRegion_cluster_{:0>3d}.json').format(tag), 'w') as result_file:
#                     json.dump([clusterNeuronList,somaRegion], result_file) 
#                 neuronvis.addNeuronByList(clusterNeuronList,somaColor=[1,1,1],mirrorToRight=True,dendriteHide=True)
#                 neuronvis.addRegion(regionNameColor_s[0],regionNameColor_s[1])
#                 neuronvis.addRegion(regionNameColor_t[0],regionNameColor_t[1])
#                 neuronvis.render.setLineWidth(1)
#                 neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
#                 neuronvis.render.savepng((dirName+'NeuronNum{:0>3d}_cluster{:0>3d}_dorsal.png').format(len(clusterNeuronList),tag))
#                 neuronvis.render.setLookAt(eye=(0,0,-20000),center=(0,0,0),up=(-1,0,0)) # left
#                 neuronvis.render.savepng((dirName+'NeuronNum{:0>3d}_cluster{:0>3d}_left.png').format(len(clusterNeuronList),tag))
#                 neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
#                 neuronvis.render.savepng((dirName+'NeuronNum{:0>3d}_cluster{:0>3d}_posterior.png').format(len(clusterNeuronList),tag))
#                 neuronvis.clear() 
#         else:
#             _, somaRegion = pa.getSomaPosition(clusterNeuronList, st_level = 9)
#             print(somaRegion)
#             with open((dirName+'neuronList_somaRegion_cluster_{:0>3d}.json').format(tag), 'w') as result_file:
#                 json.dump([clusterNeuronList,somaRegion], result_file)  
#             neuronvis.addNeuronByList(clusterNeuronList,somaColor=[1,1,1],mirrorToRight=True,dendriteHide=True)
#             neuronvis.addRegion(regionNameColor_s[0],regionNameColor_s[1])
#             neuronvis.addRegion(regionNameColor_t[0],regionNameColor_t[1])
#             neuronvis.render.setLineWidth(1)
#             neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
#             neuronvis.render.savepng((dirName+'NeuronNum{:0>3d}_cluster{:0>3d}_dorsal.png').format(len(clusterNeuronList),tag))
#             neuronvis.render.setLookAt(eye=(0,0,-20000),center=(0,0,0),up=(-1,0,0)) # left
#             neuronvis.render.savepng((dirName+'NeuronNum{:0>3d}_cluster{:0>3d}_left.png').format(len(clusterNeuronList),tag))
#             neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
#             neuronvis.render.savepng((dirName+'NeuronNum{:0>3d}_cluster{:0>3d}_posterior.png').format(len(clusterNeuronList),tag))
#             neuronvis.clear() 
#             jj += 1
#             print('breaked')
#             break
# neuronvis.render.closeWindow()

#——————————————————————————————————————————————————————————————————————————————————————————————
# # In[4] SSp 2 SSs
# pa = copy.deepcopy(pa_0)
# regionNameColor_s = pa.setSourceRegion('SSp',color = [1, 0, 1])
# regionNameColor_t = pa.setTargetRegion('SSs',color = [0, 1, 0])
# dirName = '../resource/'+regionNameColor_s[0]+'_2_'+regionNameColor_t[0]+'_20230215/'
# if not os.path.exists(dirName):
#     os.mkdir(dirName)
# thresholdNum = 2000 # in micron
# neuronList = pa.getNeuronList(checkSwc=False,side='ipsi',thresholdNum=thresholdNum,prop_='project')

# # In[5] soma depth
# pa.getSomaPosition()
# pa.getSomaDepth()

# # In[6] axon centroid in SSs
# axonC = pa.getArborCentroid()

# # In[6-1]
# point = np.zeros(7); point[1] = 12
# somaP_ = []
# axonC_ = []
# for item_ in axonC:
#     point[2:5] = item_[0]
#     p = SwcLoader.Point(point)
#     somaP_.append(p)
#     point[2:5] = item_[1]
#     p = SwcLoader.Point(point)
#     axonC_.append(p)
# axonD_ = pa.getSomaDepth(somaPosition=axonC_)
# somaD_ = pa.getSomaDepth(somaPosition=somaP_)
# # In[6-2]
# # pa.popNeuron([46])
# # somaD_ = pa.somaDepth

# # In[7] soma depth vs axon centroid depth
# fig = plt.figure()
# ax = plt.subplot(1,1,1)
# ax.scatter(somaD_,axonD_)
# ax.set_xlabel("Depth of soma ($\mu$m)")
# ax.set_ylabel("Depth of axon centroid ($\mu$m)")
# ax.set_xlim([0,1250])
# ax.set_ylim([0,1250])
# r_value, p_value = pearsonr(somaD_, axonD_)
# ax.text(1000, 150, ('r = {:.2f}\np = {:.4f}').format(r_value, p_value),\
#         fontdict={'va':'center', 'ha':'left', 'fontsize':10}) 
# fig.savefig((dirName+'somaD_vs_centroidD_{:d}neurondsEqTerminalD.png').format(len(somaD_)))
# fig.savefig((dirName+'somaD_vs_centroidD_{:d}neurondsEqTerminalD.pdf').format(len(somaD_)),format='pdf')

# # In[5] topology 
# thresholdNum = 0
# prop_ = 'project'
# regionName_2 = regionNameColor_t[0]
# regionNameColor_t1 = pa.setTargetRegion(regionName_2,color = [(1, 1, 0)])
# neuronList1 = pa.getNeuronList(neuronList=neuronList,checkSwc=False,side='onlyipsi',thresholdNum=thresholdNum,prop_=prop_)
# centroidList = pa.getArborCentroid(neuronList=neuronList1,regionName=regionNameColor_t[0],ipsi=True)
# somaP = np.asarray(pa.somaP_)
# centroid = np.asarray(pa.centroid)
# somaP[somaP[:,2]<5700,2] = 11400 - somaP[somaP[:,2]<5700,2]
# centroid[centroid[:,2]<5700,2] = 11400 - centroid[centroid[:,2]<5700,2]

# # In[5-1] show axon in SSs
# temp0 = centroid[:,0]-np.min(centroid[:,0])
# temp1 = centroid[:,1]-np.min(centroid[:,1])
# temp2 = centroid[:,2]-np.min(centroid[:,2])
# colorSet = np.asarray([temp0/np.max(temp0),temp1/np.max(temp1),temp2/np.max(temp2)]).T
# # re.setRegion(regionName=regionNameColor_t[0],regionColor=[0.8,0.8,0.8])
# re.setRegion(regionName=regionName_2,regionColor=[0,0,0])
# pngName = re.regionName+'_right_colorCodedBy'+regionNameColor_t[0]+'_addSoma'
# _ = re.getRegionMask()
# ii = 0
# for neuron in tqdm(pa.nList_[:]):
#     # pngName = neuronList_ID[ii]
#     tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
#     edges = re.tree2edges(tree,side='right',mirrorSomaTo='right')
#     if edges:   
#         re.buildTree(edges,somaHide=True)
#         if ii == 0:
#             neuronvis = re.renderTree(lineWidth=2,color=colorSet[ii],somaColor=[1,1,1],
#                                    backgroundColor=[1,1,1],clearRoot=False,axis_=False,neuronvis=[])
#         else:
#             neuronvis = re.renderTree(lineWidth=1,color=colorSet[ii],somaColor=[1,1,1],
#                                    backgroundColor=[1,1,1],clearRoot=False,axis_=False,neuronvis=neuronvis)
#         neuronvis.addNeuronByID(neuron['sampleid'], neuron['name'],somaColor=colorSet[ii],axonColor=colorSet[ii],
#                                 somaHide=False,mirrorToRight=True,axonHide=True,dendriteHide=True)
#         # re.render3D()
#         # re.save3View(dirName, pngName)
#         # neuronvis.render.closeWindow()
#     ii += 1
# neuronvis.addRegion(regionNameColor_s[0],[(1,1,1)])
# neuronvis.addRegion(regionNameColor_t[0],[(0.5,0.5,0)])
# neuronvis.render.setClip(enable=True,clipplane=[0,0,1,-5700.0])
# re.save3View(dirName,pngName,dist=15000)
# re.render3D()
# neuronvis.render.savepng(dirName+pngName+'_manual.png')
# neuronvis.render.closeWindow()

# # In[5-4]
# # somaP_D = np.asarray([somaP[:,0],somaD,somaP[:,2]]).T
model_=PCA(n_components=1)
somaP_1 = model_.fit_transform(somaP)
centroid_1 = model_.fit_transform(centroid)

# fig = plt.figure()
# ax = fig.add_subplot(1, 1, 1)  
# ax.set_xlabel("PC1 of soma position")
# ax.set_ylabel("PC1 of axon centroid")
# for ii in range(somaP_1.shape[0]):
#     ax.scatter(somaP_1[ii],centroid_1[ii],c=colorSet[ii])
# r_value, p_value = pearsonr(somaP_1.reshape(somaP_1.shape[0]), centroid_1.reshape(centroid_1.shape[0]))
# ax.set_title(('r = {:.2f}, p = {:.4f}').format(r_value, p_value))
# fig.savefig((dirName+'somaP_C1_vs_centroid_C1_{:d}neuronds.pdf').format(len(somaP)),format='pdf')