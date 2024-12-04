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
from tqdm import tqdm
import BrainRegion as BR 
import RenderEdges
import IONData
re = RenderEdges.RenderEdges()
br = BR.BrainRegion()
br.praseJson()
iondata = IONData.IONData()
import NeuronProcess 
import pickle
from skimage import measure,io
import trimesh
import NeuronListID as NLID
nlID = NLID.NeuronListID()
import math
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats import multicomp
import scipy
import Flatmap
flatenPara = Flatmap.createSurfaceGraph()
import cv2
from scipy.stats import zscore
import time
from itertools import compress
import Scene
import nrrd


def distance_(p1,p2):
    return ((p1.x-p2.x)**2+(p1.y-p2.y)**2+(p1.z-p2.z)**2)**0.5

layer = [120, 400, 570, 850, 1200] # in micron, SS results employing ../neuronVis/LayerThickness.py
layerName = ['L1','L2/3','L4','L5','L6']

regionColor_all_vs = [ [[0.8,0.3,0],[1,0.7,0.2]],[[0.0,0.6,0.0],[0.4,1,0.4]],[[0,0.3,0.8],[0.2,0.7,1]] ]
regionNameColor_all = [ ['SS',[(1,0.5,0)]],['VIS',[(0.2,0.8,0.2)]],['AUD',[(0,0.5,1)]] ]
regionName = 'SS_VIS_AUD'

thresholdLen = 1 # in mm
ipsi = True
occupyRange = 20 # in um
thresholdNum = 5
thresholdNum_TH = 2
prop_ = 'terminal'
pa = copy.deepcopy(pa_0)

# In[0-0]
regionNameColor_s = pa.setSourceRegion('SS',color = [(1, 0, 1)])
neuronList_SS = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)
regionNameColor_t = pa.setTargetRegion('TH',color = [(0, 1, 0)])
neuronList_SS2TH = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)
regionNameColor_t = pa.setTargetRegion('RT',color = [(0, 1, 0)])
neuronList_SS2RT = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum_TH,prop_=prop_)

pa = copy.deepcopy(pa_0)
regionNameColor_s = pa.setSourceRegion('VIS',color = [(1, 0, 1)])
neuronList_VIS = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)
regionNameColor_t = pa.setTargetRegion('TH',color = [(0, 1, 0)])
neuronList_VIS2TH = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)
regionNameColor_t = pa.setTargetRegion('RT',color = [(0, 1, 0)])
neuronList_VIS2RT = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum_TH,prop_=prop_)

pa = copy.deepcopy(pa_0)
regionNameColor_s = pa.setSourceRegion('AUD',color = [(1, 0, 1)])
neuronList_AUD = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)
regionNameColor_t = pa.setTargetRegion('TH',color = [(0, 1, 0)])
neuronList_AUD2TH = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)
regionNameColor_t = pa.setTargetRegion('RT',color = [(0, 1, 0)])
neuronList_AUD2RT = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum_TH,prop_=prop_)
# In[0-1]
# dirName = '../resource/'+regionNameColor_s[0]+'_2_'+regionNameColor_t[0]+'_20230708/'
dirName = '../resource/2024_Ana_1/SS_VIS_AUD_2_TH_20240522/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
# with open((dirName+'neuronList_SS_VIS_AUD.pkl'), 'wb') as result_file:
#     pickle.dump((neuronList_SS,neuronList_SS2TH,neuronList_SS2RT,neuronList_VIS,neuronList_VIS2TH,neuronList_VIS2RT,
#                   neuronList_AUD,neuronList_AUD2TH,neuronList_AUD2RT), result_file) 

# In[0-2]
# regionNameColor0 = regionNameColor_all[0]
# regionNameColor1 = regionNameColor_all[1]
# regionNameColor2 = regionNameColor_all[2]
# regionNameColor_set = [regionNameColor0, regionNameColor1, regionNameColor2]

with open(('../resource/2024_Ana_1/SS_VIS_AUD_2_TH_20240522/neuronList_SS_VIS_AUD.pkl'), 'rb') as result_file:
    neuronList_SS,neuronList_SS2TH,neuronList_SS2RT,neuronList_VIS,neuronList_VIS2TH,neuronList_VIS2RT,\
        neuronList_AUD,neuronList_AUD2TH,neuronList_AUD2RT = pickle.load(result_file) 

nList2TH_all = [neuronList_SS2TH, neuronList_VIS2TH, neuronList_AUD2TH]
# In[1] cluster in TH
df1_all = []
# with open(('../resource/2024_Ana_1/SS_VIS_AUD_2_TH_20240522/SS_VIS_AUD_2_TH_df_{}.pkl').format(prop_), 'rb') as f:
#     df1_all = pickle.load(f) 

nList2TH_all_sorted = []
for ii in range(3)[0:3]:
    pa.getTargetRegion(neuronList=nList2TH_all[ii], st_level=8,root='TH',higherLevel=True)
    df1 = pa.getTargetProperty(neuronList=nList2TH_all[ii], prop_=prop_)
    df1_all.append(df1)
    df1 = df1_all[ii]
    df1_0 = copy.deepcopy(df1)
    df1_0['Parent'] = pa.parentbrIpsi + pa.parentbrContra
    parent_ = df1_0.pop('Parent')
    df1_mean = df1.mean(axis=1)
    df1_0[df1_mean<thresholdNum_TH] = 0
    df1_0_rm0 = df1_0[(df1_0.T != 0).any()]
    df1_0_rm0[df1_0_rm0<thresholdNum_TH] = 0
    parent__ = parent_[df1_mean>=thresholdNum_TH]
    
    rgb = sns.color_palette("tab10",1+len(parent__.unique()))
    if len(rgb) > 3:
        rgb.pop(3)
    lut1 = dict(zip(parent__.unique(),rgb ))
    c_parent = parent__.map(lut1)
    g = sns.clustermap(df1_0_rm0, fmt="d", metric='euclidean', method='ward', cmap='Reds',vmax=50,
                        xticklabels=False, yticklabels=True, row_cluster=False,row_colors=c_parent)
    species = pd.Series(data = c_parent)
    lut = dict(zip(pd.Series(parent__).unique(), species.unique()))
    handles = [Patch(facecolor=lut[Key]) for Key in lut]
    plt.legend(handles, lut, title='Parent',
                bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
    fig = g.fig
    # fig.savefig(dirName+regionNameColor_all[ii][0]+('_heatmap_parentLegend_{}neurons.pdf').format(len(nList2TH_all[ii])),format='pdf')
    nL_id = list(g.data2d.T.index)
    nL_ = nlID.ID2List(nL_id,sampleidRange=[0,6],neuronidRange=[7,10])
    nL_ = nlID.listAddInfo(nL_)
    nList2TH_all_sorted.append(nL_)
    
    # # In[1-1] project region num
    nndf = copy.deepcopy(df1_0_rm0)
    brNum = nndf.shape[0]
    missBrNum = (nndf == 0).astype(int).sum(axis=0)
    targetBrNum = brNum - missBrNum
    data = pd.DataFrame(targetBrNum)
    data.columns = ['Num']

    fig1 = plt.figure(figsize=(2,3))
    ax1 = fig1.add_subplot(1, 1, 1)  
    ax1 = sns.histplot(data=targetBrNum,bins=list(range(0,11,1)),kde=False,color=regionNameColor_all[ii][1])
    ax1.set_xlabel("Number of sub-TH areas")
    ax1.set_ylabel("Number of neurons")
    # plt.savefig((dirName+regionNameColor_all[ii][0]+'_subTHNum_distribution_rm{:d}terminals.pdf').format(thresholdNum_TH),format='pdf')
with open((dirName+'SS_VIS_AUD_2_TH_df_{}.pkl').format(prop_), 'wb') as f:
    pickle.dump(df1_all, f) 
with open((dirName+'SS_VIS_AUD_2_TH_nList2TH_all_sorted.pkl'), 'wb') as f:
    pickle.dump(nList2TH_all_sorted, f)
    
# In[2] module analysis
dirName1 = dirName+'moduleAna/'
if not os.path.exists(dirName1):
    os.mkdir(dirName1)
    
subbr = []
for df1_0 in df1_all:
    df1_mean = df1_0.mean(axis=1)
    df1_0[df1_mean<thresholdNum_TH] = 0
    df1_0_rm0 = df1_0[(df1_0.T != 0).any()]
    df1_0_rm0[df1_0_rm0<thresholdNum_TH] = 0
    subbr.extend(df1_0_rm0.index)
subbr = list( set(subbr) )
subbr_ = []
for br_ in subbr:
    subbr_.append(br_[:-5])
pa.getParentbr(subbr_)

# with open(('../resource/2024_Ana_1/SS_VIS_AUD_2_TH_20240422/moduleAna/SS_VIS_AUD_2_TH_df2_corr_{}.pkl').format(prop_), 'rb') as f:
#     df2,corr_ = pickle.load(f) 
    
df2 = pa.getTargetProperty(neuronList=[i for list in nList2TH_all_sorted for i in list], prop_=prop_)
# df2_ = pd.concat(df1_all,axis=1,join='outer',ignore_index=False)
df2_0 = copy.deepcopy(df2)
df2_0 = df2_0.iloc[:int(df2_0.shape[0]/2),:]
df2_0 = df2_0.set_index(pd.Index(pa.subbrUnique_))
df2_0_T = df2_0.T
df2_0_T[df2_0_T<=thresholdNum_TH] = 0
RT = df2_0_T.pop('RT')
sub__ = df2_0_T.T.index

corr_ = df2_0_T.corr(method="pearson")

with open((dirName1+'SS_VIS_AUD_2_TH_df2_corr_{}.pkl').format(prop_), 'wb') as f:
    pickle.dump((df2,corr_), f)
    
# In[2-1]
cutTree = 1.5
dfT = copy.deepcopy(corr_)
# dfT[dfT<0] = 0
dfT = dfT.reset_index(drop = True)
Z = hierarchy.linkage(dfT,  method='average',
                      metric='euclidean', optimal_ordering=True)
fig = plt.figure(figsize=(3.5, 1.5), dpi=300)
ax = fig.add_subplot(1, 1, 1) 
ax.set_ylabel("Distance") 
# color_list = ['r','g','b','c','m','y','chocolate','gold','lawngreen','dodgerblue','blueviolet','hotpink','gray']
# color_list = ['darkorange','limegreen','dodgerblue','m','hotpink','gray']
color_list = ['darkmagenta','darkgreen','darkcyan','darkred','olive','darkblue','deeppink']
hierarchy.set_link_color_palette(color_list)
dn = hierarchy.dendrogram(Z, labels=['']*(Z.shape[0]+1),color_threshold=cutTree,
                          above_threshold_color='k')
fig.savefig((dirName1+regionName+'_dendrogram_{:0>3d}cells.pdf'.format(df2_0.shape[1])),format='pdf')

# In[2-2]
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
    cluster.append(color_list_dic.get(i)+1) 

dfT['Module'] = cluster
clusterTag = sorted(np.unique(cluster))
print(clusterTag)
cluster_ = dfT.pop("Module")
dfT = dfT.set_index(pd.Index(sub__))

cmap= sns.light_palette([0,0,1],reverse=True,n_colors=50)
# cmap2=sns.dark_palette('white',reverse=False,n_colors=25)
# cmap3=sns.dark_palette('white',reverse=True,n_colors=25)
cmap4=sns.light_palette([1,0,0],reverse=False,n_colors=50)
# cmap.extend(cmap2)
# cmap.extend(cmap3)
cmap.extend(cmap4)

lut2 = dict(zip(sorted(cluster_.unique()),color_list))
c_cluster = cluster_.map(lut2)
g = sns.clustermap(dfT, fmt="d", metric='euclidean', method='average', cmap=cmap,
                   xticklabels=True, yticklabels=True, row_cluster=True, 
                   vmin=-1,vmax=1,col_colors=c_cluster, row_colors=c_cluster)

species = pd.Series(data = c_cluster)
lut = dict(sorted(zip(pd.Series(cluster_).unique(), species.unique())))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Module',
            bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')

fig = g.fig
fig.savefig(dirName1+regionName+'_clusterHeatmap_clusterLegend.pdf',format='pdf')



# In[1-2] heantmap of all subregions
df2_0['Parent'] = pa.parentbr_
# sub_sorted = list(g.data2d.index)
# sub_sorted.append('RT')
sub_sorted = ['MG','PIL','PoT','POL','SGN','LP','LGv','LGd','LD','PF','VAL','VP','PO','RT']
df2_3 = df2_0.T[sub_sorted[::-1]].T
parent_ = df2_3.pop('Parent')
df2_3 = df2_3.astype('float')
df2_3T = df2_3.T

modality = [0]*len(neuronList_SS2TH)+[1]*len(neuronList_VIS2TH)+[2]*len(neuronList_AUD2TH)
df2_3T['Modality'] = modality
Modality_ = df2_3T.pop('Modality')

rgb = sns.color_palette("tab10",1+len(parent_.unique()))
if len(rgb) > 3:
    rgb.pop(3)
lut1 = dict(zip(parent_.unique(),rgb ))
c_parent = parent_.map(lut1)
lut3 = dict(zip([0,1,2],['darkorange','limegreen','dodgerblue']))
c_modality = Modality_.map(lut3)
g0 = sns.clustermap(df2_3T.T, fmt="d", metric='euclidean', method='ward', cmap='Reds',vmax=50,
                    xticklabels=False, yticklabels=True, row_cluster=False,col_cluster=False,
                    row_colors=c_parent,col_colors=[c_modality])
species = pd.Series(data = c_parent)
lut = dict(zip(pd.Series(parent_).unique(), species.unique()))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Parent',
            bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
fig = g0.fig
fig.savefig(dirName+regionName+('_heatmap_parentLegend_{}neurons_2.pdf').format(df2_3T.shape[0]),format='pdf')




# In[2-3] bar of terminal number
layer_ = 'all'
dfT_clustered = g.data2d
regiSequency = list(dfT_clustered.index)
df2_1 = df2_0_T[regiSequency].T

df2_1_SS = df2_1.iloc[:,0:len(neuronList_SS2TH)]
df2_1_VIS = df2_1.iloc[:,len(neuronList_SS2TH):len(neuronList_SS2TH)+len(neuronList_VIS2TH)]
df2_1_AUD = df2_1.iloc[:,len(neuronList_SS2TH)+len(neuronList_VIS2TH):len(neuronList_SS2TH)+len(neuronList_VIS2TH)+len(neuronList_AUD2TH)]

SS_mean = ( df2_1_SS.mean(axis=1) )
SS_sem = ( df2_1_SS.std(axis=1)/math.sqrt(df2_1_SS.shape[1]) )
VIS_mean = ( df2_1_VIS.mean(axis=1) )
VIS_sem = ( df2_1_VIS.std(axis=1)/math.sqrt(df2_1_VIS.shape[1]) )
AUD_mean = ( df2_1_AUD.mean(axis=1) )
AUD_sem = ( df2_1_AUD.std(axis=1)/math.sqrt(df2_1_AUD.shape[1]) )

figsize = (1, 5)
yLabel = SS_mean.index
fig1 = plt.figure(figsize=figsize)
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.3
ytick=np.asarray(range(len(yLabel)))
ax1.barh(y=ytick,width=np.asanyarray(SS_mean),height=bar_width,label=regionNameColor_all[0][0],color=regionNameColor_all[0][1])
ax1.barh(y=ytick+bar_width,width=np.asanyarray(VIS_mean),height=bar_width,label=regionNameColor_all[1][0],color=regionNameColor_all[1][1])
ax1.barh(y=ytick+2*bar_width,width=np.asanyarray(AUD_mean),height=bar_width,label=regionNameColor_all[2][0],color=regionNameColor_all[2][1])
ax1.invert_yaxis()
plt.yticks(ytick+bar_width, yLabel)
plt.xlim(0,50)
plt.xlabel('Mean terminal number')
plt.legend()

plt.errorbar(y=ytick,x=np.asanyarray(SS_mean),xerr=np.asanyarray(SS_sem),
             fmt='+',ms=0,ecolor=regionNameColor_all[0][1],color=regionNameColor_all[0][1],elinewidth=1,capsize=2,capthick=1)
plt.errorbar(y=ytick+bar_width,x=np.asanyarray(VIS_mean),xerr=np.asanyarray(VIS_sem),
             fmt='+',ms=0,ecolor=regionNameColor_all[1][1],color=regionNameColor_all[1][1],elinewidth=1,capsize=2,capthick=1)
plt.errorbar(y=ytick+2*bar_width,x=np.asanyarray(AUD_mean),xerr=np.asanyarray(AUD_sem),
             fmt='+',ms=0,ecolor=regionNameColor_all[2][1],color=regionNameColor_all[2][1],elinewidth=1,capsize=2,capthick=1)

plt.savefig(dirName1+'barGraph_terminalNumber_SS_VIS_AUD_{}.pdf'.format(layer_),format='pdf')

p_anova = [];       p_AUD_SS = [];      p_AUD_VIS = [];     p_SS_VIS = []

for regi_ in SS_mean.index:
    data0 = pd.DataFrame()
    data0['weight'] = df2_1_SS.T[regi_]
    data0['group'] = regionNameColor_all[0][0]
    data1 = pd.DataFrame()
    data1['weight'] = df2_1_VIS.T[regi_]
    data1['group'] = regionNameColor_all[1][0]
    data2 = pd.DataFrame()
    data2['weight'] = df2_1_AUD.T[regi_]
    data2['group'] = regionNameColor_all[2][0]
    data = pd.concat([data0,data1,data2],axis=0)
    model = ols('weight ~ C(group)', data=data).fit()
    anova_results = sm.stats.anova_lm(model, typ=2)
    mc = multicomp.MultiComparison(data['weight'],data['group'])
    tukeyhsd_results = mc.tukeyhsd()
    # print(anova_results)
    # print(tukeyhsd_results)
    p_anova.append(anova_results.iloc[0,-1])
    p_AUD_SS.append(tukeyhsd_results.pvalues[0])
    p_AUD_VIS.append(tukeyhsd_results.pvalues[1])
    p_SS_VIS.append(tukeyhsd_results.pvalues[2])

res = pd.DataFrame()
res['p_ANOVA'] = p_anova
res['p_AUD_SS'] = p_AUD_SS
res['p_AUD_VIS'] = p_AUD_VIS
res['p_SS_VIS'] = p_SS_VIS
# res = res.set_index(pd.Index(pa.subbrUnique_))
res = res.set_index(SS_mean.index)

res.to_csv(dirName1+'barGraph_terminalNumber_SS_VIS_AUD_{}_pValue.csv'.format(layer_),sep=',',index=True,header=True)

# In[2-3-1] bar of neuron number
df2_2_SS = copy.deepcopy(df2_1_SS)
df2_2_SS[df2_2_SS > 0] = 1
df2_2_VIS = copy.deepcopy(df2_1_VIS)
df2_2_VIS[df2_2_VIS > 0] = 1
df2_2_AUD = copy.deepcopy(df2_1_AUD)
df2_2_AUD[df2_2_AUD > 0] = 1

SS_mean = ( df2_2_SS.mean(axis=1) )
VIS_mean = ( df2_2_VIS.mean(axis=1) )
AUD_mean = ( df2_2_AUD.mean(axis=1) )

figsize = (1, 5)
yLabel = SS_mean.index
fig1 = plt.figure(figsize=figsize)
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.3
ytick=np.asarray(range(len(yLabel)))
ax1.barh(y=ytick,width=np.asanyarray(SS_mean)*100,height=bar_width,label=regionNameColor_all[0][0],color=regionNameColor_all[0][1])
ax1.barh(y=ytick+bar_width,width=np.asanyarray(VIS_mean)*100,height=bar_width,label=regionNameColor_all[1][0],color=regionNameColor_all[1][1])
ax1.barh(y=ytick+2*bar_width,width=np.asanyarray(AUD_mean)*100,height=bar_width,label=regionNameColor_all[2][0],color=regionNameColor_all[2][1])
ax1.invert_yaxis()
plt.yticks(ytick+bar_width, yLabel)
plt.xlim(0,80)
plt.xlabel('Percentage of projection neurons (%)')
plt.legend()
plt.savefig(dirName1+'barGraph_neuronNumber_SS_VIS_AUD_{}.pdf'.format(layer_),format='pdf')

# In[2-4] more module analysis
SS_mean = [];   SS_sem = []
VIS_mean = [];   VIS_sem = []
AUD_mean = [];   AUD_sem = []
df2_2_SS_all = []
df2_2_VIS_all = []
df2_2_AUD_all = []
for mod_ in clusterTag:
    df2_2 = df2_0_T.T
    df2_2['Module'] = cluster
    cluster__ = df2_2.pop('Module')
    df2_2_mod = df2_2[cluster__==mod_]
    df2_2_mod_ = df2_2_mod.sum(axis=0)
    df2_2_SS = df2_2_mod_.iloc[0:len(neuronList_SS2TH)]
    df2_2_VIS = df2_2_mod_.iloc[len(neuronList_SS2TH):len(neuronList_SS2TH)+len(neuronList_VIS2TH)]
    df2_2_AUD = df2_2_mod_.iloc[len(neuronList_SS2TH)+len(neuronList_VIS2TH):len(neuronList_SS2TH)+len(neuronList_VIS2TH)+len(neuronList_AUD2TH)]
    df2_2_SS_all.append(df2_2_SS)
    df2_2_VIS_all.append(df2_2_VIS)
    df2_2_AUD_all.append(df2_2_AUD)
    SS_mean.append( df2_2_SS.mean(axis=0) )
    SS_sem.append( df2_2_SS.std(axis=0)/math.sqrt(df2_2_SS.shape[0]) )
    VIS_mean.append( df2_2_VIS.mean(axis=0) )
    VIS_sem.append( df2_2_VIS.std(axis=0)/math.sqrt(df2_2_VIS.shape[0]) )
    AUD_mean.append( df2_2_AUD.mean(axis=0) )
    AUD_sem.append( df2_2_AUD.std(axis=0)/math.sqrt(df2_2_AUD.shape[0]) )

# In[2-5]
figsize = (3.5, 2)
xLabel = ['Module 1', 'Module 2', 'Module 3']
bar_width = 0.3
fig1 = plt.figure(figsize=figsize)
ax1 = fig1.add_subplot(1, 1, 1)  
xtick=np.asarray(range(len(xLabel)))
ax1.bar(x=xtick-bar_width,width=bar_width,height=np.asanyarray(SS_mean)*1,label='SS',color=regionNameColor_all[0][1])
ax1.bar(x=xtick,width=bar_width,height=np.asanyarray(VIS_mean)*1,label='VIS',color=regionNameColor_all[1][1])
ax1.bar(x=xtick+bar_width,width=bar_width,height=np.asanyarray(AUD_mean)*1,label='AUD',color=regionNameColor_all[2][1])
plt.xticks(xtick, xLabel,rotation=45)
plt.ylim(0,70)
plt.ylabel('Mean number of terminals')
plt.legend()

plt.errorbar(x=xtick-bar_width,y=np.asanyarray(SS_mean),yerr=np.asanyarray(SS_sem),
             fmt='+',ms=0,ecolor=regionNameColor_all[0][1],color=regionNameColor_all[0][1],elinewidth=1,capsize=2,capthick=1)
plt.errorbar(x=xtick,y=np.asanyarray(VIS_mean),yerr=np.asanyarray(VIS_sem),
             fmt='+',ms=0,ecolor=regionNameColor_all[1][1],color=regionNameColor_all[1][1],elinewidth=1,capsize=2,capthick=1)
plt.errorbar(x=xtick+bar_width,y=np.asanyarray(AUD_mean),yerr=np.asanyarray(AUD_sem),
             fmt='+',ms=0,ecolor=regionNameColor_all[2][1],color=regionNameColor_all[2][1],elinewidth=1,capsize=2,capthick=1)

plt.savefig(dirName1+'barGraph_terminalNumber_eachModule_SS_VIS_AUD_{}.pdf'.format(layer_),format='pdf')

p_anova = [];       p_AUD_SS = [];      p_AUD_VIS = [];     p_SS_VIS = []

for ii in range(len(xLabel)):
    data0 = pd.DataFrame()
    data0['weight'] = df2_2_SS_all[ii]
    data0['group'] = regionNameColor_all[0][0]
    data1 = pd.DataFrame()
    data1['weight'] = df2_2_VIS_all[ii]
    data1['group'] = regionNameColor_all[1][0]
    data2 = pd.DataFrame()
    data2['weight'] = df2_2_AUD_all[ii]
    data2['group'] = regionNameColor_all[2][0]
    data = pd.concat([data0,data1,data2],axis=0)
    model = ols('weight ~ C(group)', data=data).fit()
    anova_results = sm.stats.anova_lm(model, typ=2)
    mc = multicomp.MultiComparison(data['weight'],data['group'])
    tukeyhsd_results = mc.tukeyhsd()
    # print(anova_results)
    # print(tukeyhsd_results)
    p_anova.append(anova_results.iloc[0,-1])
    p_AUD_SS.append(tukeyhsd_results.pvalues[0])
    p_AUD_VIS.append(tukeyhsd_results.pvalues[1])
    p_SS_VIS.append(tukeyhsd_results.pvalues[2])

res = pd.DataFrame()
res['p_ANOVA'] = p_anova
res['p_AUD_SS'] = p_AUD_SS
res['p_AUD_VIS'] = p_AUD_VIS
res['p_SS_VIS'] = p_SS_VIS
# res = res.set_index(pd.Index(pa.subbrUnique_))
res = res.set_index(pd.Index(xLabel))

res.to_csv(dirName1+'barGraph_terminalNumber_eachModule_SS_VIS_AUD_{}_pValue.csv'.format(layer_),sep=',',index=True,header=True)

# In[2-6] show module
dist = 6500
colormap = [[0.7, 0, 0], [0, 0.7, 0], [0, 0, 0.7],[0.7, 0.7, 0], [0, 0.7, 0.7], [0.7, 0, 0.7],
            [0.3, 0, 0], [0, 0.3, 0], [0, 0, 0.3],[0.3, 0.3, 0], [0, 0.3, 0.3], [0.3, 0, 0.3]]
regionList = ['RT']
# regionList = ['MG','PIL','PoT','POL','SGN']
# regionList = ['LGv','LGd','LD','LP']
# regionList = ['PF','VAL','PO','VP']
neuronvis = nv.neuronVis((800,600))
neuronvis.addRegion('TH',[0.5,0.5,0.5])
for ii in range(len(regionList)):
    neuronvis.addRegion(regionList[ii],colormap[ii])
neuronvis.render.setBackgroundColor([1,1,1])        
neuronvis.clear(root=True,neurons=False,regions=False)
neuronvis.render.setClip(enable=True,clipplane=[0,0,1,-5700.0] )
neuronvis.render.setLookAt(eye=(0,-1*dist,0),center=(0,0,0),up=(-1,0,0)) # dorsal
# neuronvis.render.savepng(dirName1+'module1_dorsal.png')
neuronvis.render.run()
neuronvis.render.closeWindow()

# In[3] cre analysis(L5, L6)
dirName2 = dirName+'creAna/'
if not os.path.exists(dirName2):
    os.mkdir(dirName2)
def crePick(nL_,cre_='Rbp4'):
    lab_ = [];  nL_True = [];  nL_False = []
    for n in nL_:
        if cre_ in n['mouseline']:
            lab_.append(True)
            nL_True.append(n)
        else:
            lab_.append(False)
            nL_False.append(n)
    return lab_, nL_True, nL_False

# neuronList_SS2TH = nlID.listAddInfo(neuronList_SS2TH)
# neuronList_VIS2TH = nlID.listAddInfo(neuronList_VIS2TH)
# neuronList_AUD2TH_cre = nlID.listAddInfo(neuronList_AUD2TH)

# neuronList_SS = nlID.listAddInfo(neuronList_SS)
# neuronList_VIS = nlID.listAddInfo(neuronList_VIS)
# neuronList_AUD = nlID.listAddInfo(neuronList_AUD)

# neuronList_SS2RT = nlID.listAddInfo(neuronList_SS2RT)
# neuronList_VIS2RT = nlID.listAddInfo(neuronList_VIS2RT)
# neuronList_AUD2RT = nlID.listAddInfo(neuronList_AUD2RT)

# with open((dirName+'neuronList_SS_VIS_AUD.pkl'), 'wb') as result_file:
#     pickle.dump((neuronList_SS,neuronList_SS2TH,neuronList_SS2RT,neuronList_VIS,neuronList_VIS2TH,neuronList_VIS2RT,
#                   neuronList_AUD,neuronList_AUD2TH,neuronList_AUD2RT), result_file) 

# In[3-1]
cre_name = ['Rbp4','Tlx3','Ntsr1','Tle4']
df2_1_all = [df2_1_SS,df2_1_VIS,df2_1_AUD]
nList2TH_all = [neuronList_SS2TH,neuronList_VIS2TH,neuronList_AUD2TH]
nList_all = [neuronList_SS,neuronList_VIS,neuronList_AUD]
ii = 0
df2_1_all_cre = []
cre_all_num = []
for nL_ in nList2TH_all:
    df_cre = []
    cre_num = []
    for layer_ in cre_name:
        lab_,_,_ = crePick(nL_,cre_=layer_)
        _,nL_True,_ = crePick(nL_=nList_all[ii],cre_=layer_)
        
        df_cre.append(df2_1_all[ii].iloc[:,lab_])
        cre_num.append(len(nL_True))
    df2_1_all_cre.append(df_cre)
    cre_all_num.append(cre_num)
    ii += 1

# In[3-2]
colorSet = ['darkgreen','limegreen','cyan','b']
figsize = (1, 5)
yLabel = df2_1_SS.index
bar_width = 0.4
ytick=np.asarray(range(len(yLabel)))

for ii in range(3):
    count_ = []
    for jj in range(4):
        df_ = df2_1_all_cre[ii][jj]
        df_mean = df_.mean(axis=1)
        num_ = df_.shape[1]
        count_.append(num_/cre_all_num[ii][jj])
        df_sem = df_.std(axis=1)/math.sqrt(num_)
        if jj > 1:
            kk = jj-2
        else:
            kk = jj
        if kk == 0:
            fig1 = plt.figure(figsize=figsize)
            ax1 = fig1.add_subplot(1, 1, 1) 
        ax1.barh(y=ytick+bar_width*kk,width=np.asanyarray(df_mean),height=bar_width,label=cre_name[jj],color=regionColor_all_vs[ii][kk])
        plt.errorbar(y=ytick+bar_width*kk,x=np.asanyarray(df_mean),xerr=np.asanyarray(df_sem),
                     fmt='+',ms=0,ecolor=regionColor_all_vs[ii][kk],color=regionColor_all_vs[ii][kk],elinewidth=1,capsize=2,capthick=1)
        if kk == 1:
            ax1.invert_yaxis()
            plt.yticks(ytick+bar_width/2, yLabel)
            plt.xlim(0,55)
            plt.xlabel('Terminal number')
            plt.legend()
            plt.savefig(dirName2+'barGraph_terminalNumber_{}_{}_vs_{}.pdf'.format(regionNameColor_all[ii][0],cre_name[jj-1],cre_name[jj]),format='pdf')
            
            if df2_1_all_cre[ii][jj-1].shape[1] > 0 and df2_1_all_cre[ii][jj].shape[1] > 0:
                p_anova = []
                for regi_ in df2_1_SS.index:
                    data0 = pd.DataFrame()
                    data0['weight'] = df2_1_all_cre[ii][jj-1].T[regi_]
                    data0['group'] = cre_name[jj-1]
                    data1 = pd.DataFrame()
                    data1['weight'] = df2_1_all_cre[ii][jj].T[regi_]
                    data1['group'] = cre_name[jj]
                    data = pd.concat([data0,data1],axis=0)
                    model = ols('weight ~ C(group)', data=data).fit()
                    anova_results = sm.stats.anova_lm(model, typ=2)
                    p_anova.append(anova_results.iloc[0,-1])
                res = pd.DataFrame()
                res['p_ANOVA'] = p_anova
                res = res.set_index(df2_1_SS.index)
                res.to_csv(dirName2+'barGraph_terminalNumber_{}_{}_vs_{}_pValue.csv'.format(regionNameColor_all[ii][0]
                            ,cre_name[jj-1],cre_name[jj]),sep=',',index=True,header=True)
    fig = plt.figure(figsize=(3, 3))
    plt.pie(count_,labels=cre_name,autopct='%1.1f%%',colors=colorSet)
    plt.axis('equal')
    plt.title(('{} projecting to TH').format(regionNameColor_all[ii][0]))
    fig.savefig(dirName2+'pieGraph_{}_2_TH_crePercentage_normalized.pdf'.format(regionNameColor_all[ii][0]),format='pdf')

# In[4] to contra TH
dirName3 = dirName+'2contraTH/'
if not os.path.exists(dirName3):
    os.mkdir(dirName3)
# df3 = pd.concat(df1_all,axis=1,join='outer',ignore_index=False,sort=True)
# df3_0 = copy.deepcopy(df3)
# df3_0 = df3_0.iloc[0:-1:2,:]
# df3_0_sum = df3_0.sum(axis=0)
# neuronList_ = [i for list in nList2TH_all for i in list]
pa = copy.deepcopy(pa_0)
pa.setTargetRegion('TH',[0.8,0.2,0.8])
nL_contra_all = []
for ii in range(3)[0:3]:
    pa.setSourceRegion(regionNameColor_all[ii][0],color = regionNameColor_all[ii][0])
    nL_contra = pa.getNeuronList(neuronList=nList2TH_all[ii],checkSwc=False,side='contra',thresholdNum=thresholdNum_TH,prop_=prop_)
    nL_contra_all.append(nL_contra)
    
with open((dirName3+'neuronList_2contraTH.pkl'), 'wb') as result_file:
    pickle.dump(nL_contra_all, result_file) 
    
# In[4-1] 
neuronList_ = [i for list in nL_contra_all for i in list]
pa.getTargetRegion(neuronList=neuronList_, st_level=9,root='TH',higherLevel=True)
df1 = pa.getTargetProperty(neuronList=neuronList_, prop_=prop_)
df1_0 = copy.deepcopy(df1)
df1_0['Parent'] = pa.parentbrIpsi + pa.parentbrContra
parent_ = df1_0.pop('Parent')
df1_mean = df1.mean(axis=1)
df1_0[df1_mean<thresholdNum_TH] = 0
df1_0_rm0 = df1_0[(df1_0.T != 0).any()]
df1_0_rm0[df1_0_rm0<thresholdNum_TH] = 0
parent__ = parent_[df1_mean>=thresholdNum_TH]

rgb = sns.color_palette("tab10",1+len(parent__.unique()))
if len(rgb) > 3:
    rgb.pop(3)
lut1 = dict(zip(parent__.unique(),rgb ))
c_parent = parent__.map(lut1)
g = sns.clustermap(df1_0_rm0, fmt="d", metric='euclidean', method='ward', cmap='Reds',vmax=50,
                    xticklabels=False, yticklabels=True, row_cluster=False,row_colors=c_parent)
species = pd.Series(data = c_parent)
lut = dict(zip(pd.Series(parent__).unique(), species.unique()))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Parent',
            bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
fig = g.fig
fig.savefig(dirName3+regionNameColor_all[ii][0]+('_heatmap_parentLegend_{}neurons.pdf').format(len(neuronList_)),format='pdf')

# In[4-2] 
pa.getSomaPosition(neuronList=[i for list in nL_contra_all for i in list])
somaP = pa.somaPosition
pa.p2d(somaP)
position = pa.pointOut20
flattened_position=[]
for p in position:
    flattened_position.append(Flatmap.map2Flatmap(flatenPara,np.array(p)*2,findNearest=True))
flatmapedge=cv2.imread('../resource/flatmapedge.png',1) # 20 um
for p in flattened_position[:]:
    if p:
        cv2.circle(flatmapedge, (int(p[0]), int(p[1])),10,np.array(pa.targetRegionColor)*255,-1)
fig1 = plt.figure()
plt.imshow(flatmapedge)
plt.box(on=False)
plt.xticks(ticks=[])
plt.yticks(ticks=[])
plt.savefig((dirName3+'toContraTH_{:0>3d}soma_flatmap.pdf').format(len(somaP)),format='pdf' )

# In[4-3] 
dirName3_1 = dirName3+'allNeurons/'
if not os.path.exists(dirName3_1):
    os.mkdir(dirName3_1)
neuronvis = nv.neuronVis((800,600))
for ii in range(3)[0:3]:
    for neuron in nL_contra_all[ii]:
        pngName = neuron['region']+'_'+neuron['sampleid']+'_'+neuron['name']
        neuronvis.addRegion(regionNameColor_all[ii][0],[(0.5,0.5,0.5)])
        neuronvis.addRegion('TH',[(0.5,0.5,0.5)])
        neuronvis.addNeuronByID(neuron['sampleid'], neuron['name'],somaColor=1-np.array(regionNameColor_all[ii][1])
                                ,axonColor=regionNameColor_all[ii][1],somaHide=False,mirrorToRight=True
                                ,axonHide=False,dendriteHide=True)
        neuronvis.render.setBackgroundColor([1,1,1])
        neuronvis.render.setLineWidth(3)
        re.save3View(dirName3_1,pngName,15000,neuronvis)
        neuronvis.clear(root=False,neurons=True,regions=True)
neuronvis.render.closeWindow()

# In[4-1-1] remove weak contra TH projected neuron
# df1_0 = copy.deepcopy(df1)
# df1_0['Parent'] = pa.parentbrIpsi + pa.parentbrContra
# parent_ = df1_0.pop('Parent')
# df1_mean = df1.mean(axis=1)
# df1_0[df1_mean<thresholdNum_TH] = 0
# df1_0_rm0 = df1_0[(df1_0.T != 0).any()]
# df1_0_rm0[df1_0_rm0<thresholdNum_TH] = 0
# parent__ = parent_[df1_mean>=thresholdNum_TH]
df1_contra_mean = df1_0_rm0.iloc[-2:,:].mean(axis=0)
df1_0_rmWeak = df1_0_rm0.T[df1_contra_mean>=thresholdNum_TH].T

rgb = sns.color_palette("tab10",1+len(parent__.unique()))
if len(rgb) > 3:
    rgb.pop(3)
lut1 = dict(zip(parent__.unique(),rgb ))
c_parent = parent__.map(lut1)
g = sns.clustermap(df1_0_rmWeak, fmt="d", metric='euclidean', method='ward', cmap='Reds',vmax=50,
                    xticklabels=True, yticklabels=True, row_cluster=False,row_colors=c_parent)
species = pd.Series(data = c_parent)
lut = dict(zip(pd.Series(parent__).unique(), species.unique()))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Parent',
            bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
fig = g.fig
fig.savefig(dirName3+('heatmap_parentLegend_{}neurons_rmWeakContraProjection_1.pdf').format(df1_0_rmWeak.shape[1]),format='pdf')

# In[4-2-1] 
bool_array = np.array(df1_contra_mean>=thresholdNum_TH)
neuronList__ = list(compress(neuronList_,bool_array))
pa.getSomaPosition(neuronList=neuronList__)
somaP = pa.somaPosition
pa.p2d(somaP)
position = pa.pointOut20
flattened_position=[]
for p in position:
    flattened_position.append(Flatmap.map2Flatmap(flatenPara,np.array(p)*2,findNearest=True))
flatmapedge=cv2.imread('../resource/flatmapedge.png',1) # 20 um
for p in flattened_position[:]:
    if p:
        cv2.circle(flatmapedge, (int(p[0]), int(p[1])),10,np.array(pa.targetRegionColor)*255,-1)
fig1 = plt.figure()
plt.imshow(flatmapedge)
plt.box(on=False)
plt.xticks(ticks=[])
plt.yticks(ticks=[])
plt.savefig((dirName3+'toContraTH_{:0>3d}soma_flatmap_rmWeakContraProjection.pdf').format(len(somaP)),format='pdf' )

# In[4-3-1] 
dirName3_1 = dirName3+'allNeurons_rmWeakContraProjection/'
if not os.path.exists(dirName3_1):
    os.mkdir(dirName3_1)

nL_contra_all_rmWeak = [neuronList__[:-2],[neuronList__[-2]],[neuronList__[-1]]]
neuronvis = nv.neuronVis((800,600))
for ii in range(3)[0:3]:
    for neuron in nL_contra_all_rmWeak[ii]:
        pngName = neuron['region']+'_'+neuron['sampleid']+'_'+neuron['name']
        neuronvis.addRegion(regionNameColor_all[ii][0],[(0.5,0.5,0.5)])
        neuronvis.addRegion('TH',[(0.5,0.5,0.5)])
        neuronvis.addRegion('MTN',lut1['MTN-contra'])
        neuronvis.addRegion('VP',lut1['VP-contra'])
        neuronvis.addNeuronByID(neuron['sampleid'], neuron['name'],somaColor=1-np.array(regionNameColor_all[ii][1])
                                ,axonColor=regionNameColor_all[ii][1],somaHide=False,mirrorToRight=True
                                ,axonHide=False,dendriteHide=True)
        neuronvis.render.setBackgroundColor([1,1,1])
        neuronvis.render.setLineWidth(3)
        re.save3View(dirName3_1,pngName,15000,neuronvis)
        neuronvis.clear(root=False,neurons=True,regions=True)
neuronvis.render.closeWindow()

# In[5] quantify percentage of neurons projecting to RT
dirName4 = dirName+'2RT/'
if not os.path.exists(dirName4):
    os.mkdir(dirName4)
    
def regionPick(nL_,layer_='p',position_=2):
    lab_ = [];  nL_True = [];  nL_False = []
    for n in nL_:
        if layer_.isdigit():
            if layer_ in n['region']:
                lab_.append(True)
                nL_True.append(n)
            else:
                lab_.append(False)
                nL_False.append(n)
        else:
            if n['region'][position_] == layer_ and \
                (n['region'][position_+1].isdigit() or n['region'][position_+1]=='-'):
                lab_.append(True)
                nL_True.append(n)
            else:
                lab_.append(False)
                nL_False.append(n)
    return lab_, nL_True, nL_False

# _, _, neuronList_SS2TH_ = regionPick(neuronList_SS2TH,layer_='p',position_=len(regionNameColor0[0])) # for h

# In[5-0] check not to RT
dirName4_1 = dirName4+'eachNeuron_2THnot2RT/'
if not os.path.exists(dirName4_1):
    os.mkdir(dirName4_1)

nList2TH_all = [neuronList_SS2TH, neuronList_VIS2TH, neuronList_AUD2TH]
nList2RT_all = [neuronList_SS2RT, neuronList_VIS2RT, neuronList_AUD2RT]

nList2THnot2RT_all = []
neuronvis = nv.neuronVis((800,600))
neuronvis.addRegion('RT',[(0,1,1)])
neuronvis.addRegion('TH',[(0.5,0.5,0.5)])
for ii in range(3)[0:3]:
    nList2TH = nList2TH_all[ii]
    nID2TH = nlID.list2ID(nList2TH)
    nList2RT = nList2RT_all[ii]
    nID2RT = nlID.list2ID(nList2RT)
    nID2THnot2RT = set(nID2TH).difference(nID2RT)
    nList2THnot2RT = nlID.listAddRegion(nlID.ID2List(nID2THnot2RT))
    nList2THnot2RT_all.append(nList2THnot2RT)    
    
    for neuron in nList2THnot2RT:
        pngName = neuron['region'][:3]+'_'+neuron['sampleid']+'_'+neuron['name']
        neuronvis.addNeuronByID(neuron['sampleid'], neuron['name'],somaColor=1-np.array(regionNameColor_all[ii][1])
                                ,axonColor=regionNameColor_all[ii][1],somaHide=False,mirrorToRight=True
                                ,axonHide=False,dendriteHide=True)
        neuronvis.render.setBackgroundColor([1,1,1])
        neuronvis.render.setLineWidth(3)
        re.save3View(dirName4_1,pngName,15000,neuronvis)
        neuronvis.clear(root=False,neurons=True,regions=False)
neuronvis.render.closeWindow()
    
with open((dirName4+'nList2THnot2RT_all.pkl'), 'wb') as result_file:
    pickle.dump(nList2THnot2RT_all, result_file) 

# In[5-0-1]
dirName4_2 = dirName4+'eachNeuronInRT_2THnot2RT/'
if not os.path.exists(dirName4_2):
    os.mkdir(dirName4_2)
    
with open((dirName4+'nList2THnot2RT_all.pkl'), 'rb') as result_file:
    nList2THnot2RT_all = pickle.load(result_file) 
    
dist = 6500
colormap = [[0, 0, 0],[1, 0, 1], [0, 0.7, 0], [0, 0, 1],[1, 1, 0], [0, 1, 1], [1, 0, 0],
            [0.3, 0, 0],  [0, 0.3, 0], [0, 0, 0.3],[0.3, 0.3, 0], [0, 0.3, 0.3], [0.3, 0, 0.3]]
regionList = ['TH']
regionList.extend(['RT'])
regionList.extend(['RT'])

re0 = copy.deepcopy(re)
re0.setRegion(regionList[0],colormap[0])
_ = re0.getRegionMask(dilateRadius=[])
re1 = copy.deepcopy(re)
re1.setRegion(regionList[1],colormap[1])
_ = re1.getRegionMask(dilateRadius=(5,5,5),iterations=10) # dilate Radiusxiterationsx10 um
re2 = copy.deepcopy(re)
re2.setRegion(regionList[1],colormap[1])
_ = re2.getRegionMask(dilateRadius=[])
re_all = [re0, re1, re2]

# In[5-0-2]
neuronvis = nv.neuronVis((800,600))
neuronvis.addRegion('RT',[(0,1,1)])
neuronvis.addRegion('TH',[(0.5,0.5,0.5)])
for kk in range(3)[0:]:
    nList2THnot2RT = nList2THnot2RT_all[kk]
    jj = 0
    for neuron in nList2THnot2RT[:]:
        tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
        newNeuron1 = NeuronProcess.UpSampleFromNeuronTree(tree,space=5)
        for ii in range(len(regionList)-1,-1,-1):
            # re.setRegion(regionList[ii],colormap[ii])
            # re.getRegionMask(dilateRadius=(5,5,5))
            re_ = re_all[ii]
            edges = re_.tree2edges(newNeuron1)
            clip_ = [0,0,1,-5700.0]
            if edges:   
                re_.buildTree(edges,somaHide=True)
                neuronvis = re_.renderTree(lineWidth=3,color=colormap[ii],somaColor=[1,1,1],
                                               backgroundColor=[1,1,1],clearRoot=True,axis_=False,
                                               neuronvis=neuronvis,clip=clip_)
        neuronvis.render.setLookAt(eye=(0,-1*dist,0),center=(0,0,0),up=(-1,0,0)) # dorsal
        neuronvis.render.savepng(dirName4_2+str(kk)+'_'+str(jj)+'_'+'dorsal_'+neuron['sampleid']+'_'+neuron['name']+'.png')
        # neuronvis.render.run()
        neuronvis.clear(root=True,neurons=True,regions=False)
        jj += 1
neuronvis.render.closeWindow()
    
# In[5-0-2]
dirName4_3 = dirName4+'eachNeuron_2THnot2RT_2RT/'
if not os.path.exists(dirName4_3):
    os.mkdir(dirName4_3)
directory = '../resource/2024_Ana_1/SS_VIS_AUD_2_TH_20240522/2RT/eachNeuronInRT_2THnot2RT_doubtful/'
files = os.listdir(directory)

dist = 15000
neuronvis = nv.neuronVis((800,600))
neuronvis.addRegion('RT',[(0,1,1)])
neuronvis.addRegion('TH',[(0.5,0.5,0.5)])
for file_ in files:
        neuronvis.addNeuronByID(file_[-18:-12], file_[-11:-4],somaColor=1-np.array(regionNameColor_all[int(file_[0])][1])
                                ,axonColor=regionNameColor_all[int(file_[0])][1],somaHide=False,mirrorToRight=True
                                ,axonHide=False,dendriteHide=True)
        neuronvis.render.setBackgroundColor([1,1,1])
        neuronvis.render.setLineWidth(3)
        # neuronvis.render.run()
        # ask_ = input('save:')
        # if ask_:
        #     neuronvis.render.closeWindow()
        #     neuronvis = nv.neuronVis((800,600))
        #     neuronvis.addRegion('RT',[(0,1,1)])
        #     neuronvis.addRegion('TH',[(0.5,0.5,0.5)])
        #     neuronvis.addNeuronByID(file_[-18:-12], file_[-11:-4],somaColor=1-np.array(regionNameColor_all[int(file_[0])][1])
        #                             ,axonColor=regionNameColor_all[int(file_[0])][1],somaHide=False,mirrorToRight=True
        #                             ,axonHide=False,dendriteHide=True)
        #     neuronvis.render.setBackgroundColor([1,1,1])
        #     neuronvis.render.setLineWidth(3)
        #     neuronvis.render.setLookAt(eye=(0,-1*dist,0),center=(0,0,0),up=(-1,0,0)) # dorsal
        #     neuronvis.render.savepng(dirName4_3+file_)
        neuronvis.render.setLookAt(eye=(0,-1*dist,0),center=(0,0,0),up=(-1,0,0)) # dorsal
        neuronvis.render.savepng(dirName4_3+file_)
        neuronvis.clear(root=False,neurons=True,regions=False)
neuronvis.render.closeWindow()

# In[5-0-3]
directory = '../resource/2024_Ana_1/SS_VIS_AUD_2_TH_20240522/2RT/eachNeuronInRT_2THnot2RT_doubtful/'
files = os.listdir(directory)
scenelist=[]
ii = 0
jj = 0
for file_ in files:
    dic={}
    dic['sampleid']=file_[-18:-12]
    dic['name']=file_[-11:-4]
    dic['mirror']=0
    scenelist.append(dic)
    if ii >= 99:
        neuronarray = np.array(scenelist)
        Scene.createScene(neuronarray, dirName4+'2THnot2RT_doubtful_{}.nv'.format(jj))
        scenelist=[]
        ii = -1
        jj += 1
    ii += 1
neuronarray = np.array(scenelist)
Scene.createScene(neuronarray, dirName4+'2THnot2RT_doubtful_{}.nv'.format(jj))

nList2RT_all_more = copy.deepcopy(nList2RT_all)
for file_ in files:
    kk = int(file_[0])
    jj = int(file_[2:-26])
    nList2RT_all_more[kk].append(nList2THnot2RT_all[kk][jj])
    
with open((dirName4+'nList2RT_all_more.pkl'), 'wb') as result_file:
    pickle.dump(nList2RT_all_more, result_file) 

n__ = []
for file_ in files:
    dic={}
    dic['sampleid']=file_[-18:-12]
    dic['name']=file_[-11:-4]
    n__.append(dic)
with open(('../resource/2024_Ana_1/SS_VIS_AUD_2_TH_20240522/2RT/SS_VIS_AUD_2THnot2RT_doubtful.pkl'), 'wb') as result_file:
    pickle.dump(n__, result_file) 

# In[5-0-4]
directory = '../resource/2024_Ana_1/SS_VIS_AUD_2_TH_20240522/2RT/eachNeuronInRT_2THnot2RT/'
files = os.listdir(directory)
scenelist=[]
ii = 0
jj = 0
for file_ in files:
    dic={}
    dic['sampleid']=file_[-18:-12]
    dic['name']=file_[-11:-4]
    dic['mirror']=0
    scenelist.append(dic)
    if ii >= 99:
        neuronarray = np.array(scenelist)
        Scene.createScene(neuronarray, dirName4+'2THnot2RT_{}.nv'.format(jj))
        scenelist=[]
        ii = -1
        jj += 1
    ii += 1
neuronarray = np.array(scenelist)
Scene.createScene(neuronarray, dirName4+'2THnot2RT_{}.nv'.format(jj))

# In[5-0-5]
with open(('../resource/2024_Ana_1/SS_VIS_AUD_2_TH_20240522/2RT/nList2RT_all_more.pkl'), 'rb') as result_file:
    nList2RT_all_more = pickle.load(result_file) 
neuronList_SS2RT = nList2RT_all_more[0]
neuronList_VIS2RT = nList2RT_all_more[1]
neuronList_AUD2RT = nList2RT_all_more[2]


# In[5-1]
layer_ = '5'
_, nL_SS_5, _ = regionPick(neuronList_SS,layer_=layer_,position_=len(regionNameColor_all[0][0])) # for 5, 6, p
_, nL_SS2RT_5, _ = regionPick(neuronList_SS2RT,layer_=layer_,position_=len(regionNameColor_all[0][0])) # for 5, 6, p
_, nL_SS2TH_5, _ = regionPick(neuronList_SS2TH,layer_=layer_,position_=len(regionNameColor_all[0][0])) # for 5, 6, p
_, nL_VIS_5, _ = regionPick(neuronList_VIS,layer_=layer_,position_=len(regionNameColor_all[1][0])) # for 5, 6, p
_, nL_VIS2RT_5, _ = regionPick(neuronList_VIS2RT,layer_=layer_,position_=len(regionNameColor_all[1][0])) # for 5, 6, p
_, nL_VIS2TH_5, _ = regionPick(neuronList_VIS2TH,layer_=layer_,position_=len(regionNameColor_all[1][0])) # for 5, 6, p
_, nL_AUD_5, _ = regionPick(neuronList_AUD,layer_=layer_,position_=len(regionNameColor_all[2][0])) # for 5, 6, p
_, nL_AUD2RT_5, _ = regionPick(neuronList_AUD2RT,layer_=layer_,position_=len(regionNameColor_all[2][0])) # for 5, 6, p
_, nL_AUD2TH_5, _ = regionPick(neuronList_AUD2TH,layer_=layer_,position_=len(regionNameColor_all[2][0])) # for 5, 6, p

layer_ = '6'
_, nL_SS_6, _ = regionPick(neuronList_SS,layer_=layer_,position_=len(regionNameColor_all[0][0])) # for 5, 6, p
_, nL_SS2RT_6, _ = regionPick(neuronList_SS2RT,layer_=layer_,position_=len(regionNameColor_all[0][0])) # for 5, 6, p
_, nL_SS2TH_6, _ = regionPick(neuronList_SS2TH,layer_=layer_,position_=len(regionNameColor_all[0][0])) # for 5, 6, p
_, nL_VIS_6, _ = regionPick(neuronList_VIS,layer_=layer_,position_=len(regionNameColor_all[1][0])) # for 5, 6, p
_ , nL_VIS2RT_6, _ = regionPick(neuronList_VIS2RT,layer_=layer_,position_=len(regionNameColor_all[1][0])) # for 5, 6, p
_, nL_VIS2TH_6, _ = regionPick(neuronList_VIS2TH,layer_=layer_,position_=len(regionNameColor_all[1][0])) # for 5, 6, p
_, nL_AUD_6, _ = regionPick(neuronList_AUD,layer_=layer_,position_=len(regionNameColor_all[2][0])) # for 5, 6, p
_, nL_AUD2RT_6, _ = regionPick(neuronList_AUD2RT,layer_=layer_,position_=len(regionNameColor_all[2][0])) # for 5, 6, p
_, nL_AUD2TH_6, _ = regionPick(neuronList_AUD2TH,layer_=layer_,position_=len(regionNameColor_all[2][0])) # for 5, 6, p

rate_5_ = [len(nL_SS2RT_5)/len(nL_SS2TH_5),len(nL_VIS2RT_5)/len(nL_VIS2TH_5),len(nL_AUD2RT_5)/len(nL_AUD2TH_5)]
rate_6_ = [len(nL_SS2RT_6)/len(nL_SS2TH_6),len(nL_VIS2RT_6)/len(nL_VIS2TH_6),len(nL_AUD2RT_6)/len(nL_AUD2TH_6)]
_,pSS = scipy.stats.fisher_exact([ [len(nL_SS2RT_5),len(nL_SS2TH_5)-len(nL_SS2RT_5)], [len(nL_SS2RT_6),len(nL_SS2TH_6)-len(nL_SS2RT_6)] ])
_,pVIS = scipy.stats.fisher_exact([ [len(nL_VIS2RT_5),len(nL_VIS2TH_5)-len(nL_VIS2RT_5)], [len(nL_VIS2RT_6),len(nL_VIS2TH_6)-len(nL_VIS2RT_6)] ])
_,pAUD= scipy.stats.fisher_exact([ [len(nL_AUD2RT_5),len(nL_AUD2TH_5)-len(nL_AUD2RT_5)], [len(nL_AUD2RT_6),len(nL_AUD2TH_6)-len(nL_AUD2RT_6)] ])

figsize = (3, 2)
xLabel = ['SS', 'VIS','AUD']
fig1 = plt.figure(figsize=figsize)
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.4
xtick=np.asarray(range(len(xLabel)))
ax1.bar(x=xtick,width=bar_width,height=np.asanyarray(rate_5_)*100,label='Layer 5',color='k')
ax1.bar(x=xtick+bar_width,width=bar_width,height=np.asanyarray(rate_6_)*100,label='Layer 6',color='gray')
# ax1.invert_yaxis()
plt.xticks(xtick+bar_width/2, xLabel)
plt.ylim(0,99)
plt.ylabel('Percentage of neurons\nprojecting to RT (%)')
plt.legend()
plt.title('p = {:.3f} {:.3f} {:.3f} \n(Fisher exact test)'.format(pSS,pVIS,pAUD))

plt.savefig(dirName4+'barGraph_RT_percentage_SS_VIS_AUD_5vs6_more2RT.pdf',format='pdf')

# In[5-2]
layer_ = 'p'
_, nL_SS_p, nL_SS_h = regionPick(neuronList_SS,layer_=layer_,position_=len(regionNameColor_all[0][0])) # for 5, 6, p
_, nL_SS2RT_p, nL_SS2RT_h = regionPick(neuronList_SS2RT,layer_=layer_,position_=len(regionNameColor_all[0][0])) # for 5, 6, p
_, nL_SS2TH_p, nL_SS2TH_h = regionPick(neuronList_SS2TH,layer_=layer_,position_=len(regionNameColor_all[0][0])) # for 5, 6, p
_, nL_VIS_p, nL_VIS_h = regionPick(neuronList_VIS,layer_=layer_,position_=len(regionNameColor_all[1][0])) # for 5, 6, p
_, nL_VIS2RT_p, nL_VIS2RT_h = regionPick(neuronList_VIS2RT,layer_=layer_,position_=len(regionNameColor_all[1][0])) # for 5, 6, p
_, nL_VIS2TH_p, nL_VIS2TH_h = regionPick(neuronList_VIS2TH,layer_=layer_,position_=len(regionNameColor_all[1][0])) # for 5, 6, p
_, nL_AUD_p, nL_AUD_h = regionPick(neuronList_AUD,layer_=layer_,position_=len(regionNameColor_all[2][0])) # for 5, 6, p
_, nL_AUD2RT_p, nL_AUD2RT_h = regionPick(neuronList_AUD2RT,layer_=layer_,position_=len(regionNameColor_all[2][0])) # for 5, 6, p
_, nL_AUD2TH_p, nL_AUD2TH_h = regionPick(neuronList_AUD2TH,layer_=layer_,position_=len(regionNameColor_all[2][0])) # for 5, 6, p

# layer_ = 'h'
# _, _, nL_SS_h = regionPick(neuronList_SS,layer_='p',position_=len(regionNameColor_all[0][0])) # for h
# _, _, nL_SS2RT_h = regionPick(neuronList_SS2RT,layer_='p',position_=len(regionNameColor_all[0][0])) # for h
# _, _, nL_SS2TH_h = regionPick(neuronList_SS2TH,layer_='p',position_=len(regionNameColor_all[0][0])) # for h
# _, _, nL_VIS_h = regionPick(neuronList_VIS,layer_='p',position_=len(regionNameColor_all[1][0])) # for h
# _, _ , nL_VIS2RT_h = regionPick(neuronList_VIS2RT,layer_='p',position_=len(regionNameColor_all[1][0])) # for h
# _, _, nL_VIS2TH_h = regionPick(neuronList_VIS2TH,layer_='p',position_=len(regionNameColor_all[1][0])) # for h
# _, _, nL_AUD_h = regionPick(neuronList_AUD,layer_='p',position_=len(regionNameColor_all[2][0])) # for h
# _, _, nL_AUD2RT_h = regionPick(neuronList_AUD2RT,layer_='p',position_=len(regionNameColor_all[2][0])) # for h
# _, _, nL_AUD2TH_h = regionPick(neuronList_AUD2TH,layer_='p',position_=len(regionNameColor_all[2][0])) # for h

rate_p_ = [len(nL_SS2RT_p)/len(nL_SS2TH_p),len(nL_VIS2RT_p)/len(nL_VIS2TH_p),len(nL_AUD2RT_p)/len(nL_AUD2TH_p)]
rate_h_ = [len(nL_SS2RT_h)/len(nL_SS2TH_h),len(nL_VIS2RT_h)/len(nL_VIS2TH_h),len(nL_AUD2RT_h)/len(nL_AUD2TH_h)]
_,pSS = scipy.stats.fisher_exact([ [len(nL_SS2RT_p),len(nL_SS2TH_p)-len(nL_SS2RT_p)], [len(nL_SS2RT_h),len(nL_SS2TH_h)-len(nL_SS2RT_h)] ])
_,pVIS = scipy.stats.fisher_exact([ [len(nL_VIS2RT_p),len(nL_VIS2TH_p)-len(nL_VIS2RT_p)], [len(nL_VIS2RT_h),len(nL_VIS2TH_h)-len(nL_VIS2RT_h)] ])
_,pAUD= scipy.stats.fisher_exact([ [len(nL_AUD2RT_p),len(nL_AUD2TH_p)-len(nL_AUD2RT_p)], [len(nL_AUD2RT_h),len(nL_AUD2TH_h)-len(nL_AUD2RT_h)] ])

figsize = (3, 2)
xLabel = ['SS', 'VIS','AUD']
fig1 = plt.figure(figsize=figsize)
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.4
xtick=np.asarray(range(len(xLabel)))
ax1.bar(x=xtick,width=bar_width,height=np.asanyarray(rate_p_)*100,label='Primary area',color='k')
ax1.bar(x=xtick+bar_width,width=bar_width,height=np.asanyarray(rate_h_)*100,label='Higher area',color='gray')
# ax1.invert_yaxis()
plt.xticks(xtick+bar_width/2, xLabel)
plt.ylim(0,99)
plt.ylabel('Percentage of neurons\nprojecting to RT (%)')
plt.legend()
plt.title('p = {:.3f} {:.3f} {:.3f} \n(Fisher exact test)'.format(pSS,pVIS,pAUD))

plt.savefig(dirName4+'barGraph_RT_percentage_SS_VIS_AUD_PvsH__more2RT.pdf',format='pdf')

# In[5-3] CT vs PT
with open(('../resource/2024_Ana_1/CT_list_740.pkl'), 'rb') as result_file:
    CT_list = pickle.load(result_file)
with open(('../resource/2024_Ana_1/PT_list_786.pkl'), 'rb') as result_file:
    PT_list = pickle.load(result_file)

CT_id = nlID.list2ID(CT_list)
PT_id = nlID.list2ID(PT_list)

pa = copy.deepcopy(pa_0)
pa.getParentbr(['MB','MY','P','STRd'])
# def cellType(neuronList,thresholdNum=5,prop_='terminal',pa=pa):
#     cell_type = []
#     for n in neuronList:
#         if not n['type']:
#             df = pa.getTargetProperty(neuronList=[n],prop_=prop_)
#             if np.array(df.sum(axis=0)) > thresholdNum:
#                 n['type'] = 'PT'
#             else:
#                 n['type'] = 'CT'
#         if n['type'] == 'CT':
#             cell_type.append(0)
#         else:
#             cell_type.append(1)
#     return cell_type

# In[5-3-1]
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

CT_SS2TH, PT_SS2TH, Other_SS2TH = CT_PT(neuronList_SS2TH)
print('Other_SS2TH: ',len(Other_SS2TH))
CT_VIS2TH, PT_VIS2TH, Other_VIS2TH = CT_PT(neuronList_VIS2TH)
print('Other_VIS2TH: ',len(Other_VIS2TH))
CT_AUD2TH, PT_AUD2TH, Other_AUD2TH = CT_PT(neuronList_AUD2TH)
print('Other_AUD2TH: ',len(Other_AUD2TH))

CT_SS2RT, PT_SS2RT, Other_SS2RT = CT_PT(neuronList_SS2RT)
print('Other_SS2RT: ',len(Other_SS2RT))
CT_VIS2RT, PT_VIS2RT, Other_VIS2RT = CT_PT(neuronList_VIS2RT)
print('Other_VIS2RT: ',len(Other_VIS2RT))
CT_AUD2RT, PT_AUD2RT, Other_AUD2RT = CT_PT(neuronList_AUD2RT)
print('Other_AUD2RT: ',len(Other_AUD2RT))

# In[5-3-2]
rate_CT = [len(CT_SS2RT)/len(CT_SS2TH),len(CT_VIS2RT)/len(CT_VIS2TH),len(CT_AUD2RT)/len(CT_AUD2TH)]
rate_PT = [len(PT_SS2RT)/len(PT_SS2TH),len(PT_VIS2RT)/len(PT_VIS2TH),len(PT_AUD2RT)/len(PT_AUD2TH)]
_,pSS = scipy.stats.fisher_exact([ [len(PT_SS2RT),len(PT_SS2TH)-len(PT_SS2RT)] , [len(CT_SS2RT),len(CT_SS2TH)-len(CT_SS2RT)] ])
_,pVIS = scipy.stats.fisher_exact([ [len(PT_VIS2RT),len(PT_VIS2TH)-len(PT_VIS2RT)] , [len(CT_VIS2RT),len(CT_VIS2TH)-len(CT_VIS2RT)] ])
_,pAUD= scipy.stats.fisher_exact([ [len(PT_AUD2RT),len(PT_AUD2TH)-len(PT_AUD2RT)] , [len(CT_AUD2RT),len(CT_AUD2TH)-len(CT_AUD2RT)] ])

figsize = (3, 2)
xLabel = ['SS', 'VIS','AUD']
fig1 = plt.figure(figsize=figsize)
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.4
xtick=np.asarray(range(len(xLabel)))
ax1.bar(x=xtick,width=bar_width,height=np.asanyarray(rate_PT)*100,label='PT',color='k')
ax1.bar(x=xtick+bar_width,width=bar_width,height=np.asanyarray(rate_CT)*100,label='CT',color='gray')
# ax1.invert_yaxis()
plt.xticks(xtick+bar_width/2, xLabel)
plt.ylim(0,99)
plt.ylabel('Percentage of neurons\nprojecting to RT (%)')
plt.legend()
plt.title('p = {:.3f} {:.3f} {:.3f} \n(Fisher exact test)'.format(pSS,pVIS,pAUD))

plt.savefig(dirName4+'barGraph_RT_percentage_SS_VIS_AUD_PTvsCT_more2RT.pdf',format='pdf')

# # In[6] quantify percentage of neurons projecting to RT in each module
# # df2_0 = copy.deepcopy(df2)
# # df2_0 = df2_0.iloc[:int(df2_0.shape[0]/2),:]
# # df2_0 = df2_0.set_index(pd.Index(pa.subbrUnique_))
# # df2_0_T = df2_0.T
# # df2_0_T[df2_0_T<=thresholdNum_TH] = 0
# # RT = df2_0_T.pop('RT')
# # sub__ = df2_0_T.T.index

# SS_ = pd.concat(df2_2_SS_all,axis=1,join='outer',ignore_index=False).T
# SS_ = SS_.set_index(pd.Index(['m1','m2','m3']))
# SS_ = SS_.T
# SS_['RT'] = RT[0:len(neuronList_SS2TH)]
# SS_ = SS_.T

# VIS_ = pd.concat(df2_2_VIS_all,axis=1,join='outer',ignore_index=False).T
# VIS_ = VIS_.set_index(pd.Index(['m1','m2','m3']))
# VIS_ = VIS_.T
# VIS_['RT'] = RT[len(neuronList_SS2TH):len(neuronList_SS2TH)+len(neuronList_VIS2TH)]
# VIS_ = VIS_.T

# AUD_ = pd.concat(df2_2_AUD_all,axis=1,join='outer',ignore_index=False).T
# AUD_ = AUD_.set_index(pd.Index(['m1','m2','m3']))
# AUD_ = AUD_.T
# AUD_['RT'] = RT[len(neuronList_SS2TH)+len(neuronList_VIS2TH):len(neuronList_SS2TH)+len(neuronList_VIS2TH)+len(neuronList_AUD2TH)]
# AUD_ = AUD_.T

# # In[6-1]
# m1 = [];    m2 = [];    m3 = []
# m1_RT = [];    m2_RT = [];    m3_RT = []
# m1_rate = [];    m2_rate = [];    m3_rate = []
# nL_noRT = [];    nL_RT = []
# for AA in [SS_, VIS_, AUD_]:
#     AA_T = AA.T
#     nL_noRT_ = [];  nL_RT_ = []
#     m1_ = 0;    m2_ = 0;    m3_ = 0
#     m1_RT_ = 0;    m2_RT_ = 0;    m3_RT_ = 0
#     for n in AA_T.index[:]:
#         a_ = pd.DataFrame(AA[n])
#         ii = 0
#         isorno = [0,0,0,0]
#         for num_ in list(a_[n]):
#             ii += 1
#             if num_:
#                 isorno[ii-1] = 1
                
#         if isorno[0]:
#             m1_ += 1
#             if isorno[3]:
#                 m1_RT_ += 1
#                 nL_RT_.append(n)
#             else:
#                 nL_noRT_.append(n)
#         if isorno[1]:
#             m2_ += 1
#             if isorno[3]:
#                 m2_RT_ += 1
#                 nL_RT_.append(n)
#             else:
#                 nL_noRT_.append(n)
#         if isorno[2]:
#             m3_ += 1
#             if isorno[3]:
#                 m3_RT_ += 1
#                 nL_RT_.append(n)
#             else:
#                 nL_noRT_.append(n)
#     nL_RT_ = nlID.ID2List(set(nL_RT_),neuronidRange=[7,10])
#     nL_noRT_ = nlID.ID2List(set(nL_noRT_),neuronidRange=[7,10])
#     nL_RT.append(nL_RT_)
#     nL_noRT.append(nL_noRT_)
#     m1.append(m1_);    m2.append(m2_);    m3.append(m3_)
#     m1_RT.append(m1_RT_);    m2_RT.append(m2_RT_);    m3_RT.append(m3_RT_)
#     m1_rate.append(m1_RT_/m1_);    m2_rate.append(m2_RT_/m2_);    m3_rate.append(m3_RT_/m3_)

# with open((dirName4+('RTnum_SS_VIS_AUD_{}.pkl').format(layer_)), 'wb') as result_file:
#     pickle.dump((m1_rate,m2_rate,m3_rate,m1,m2,m3,m1_RT,m2_RT,m3_RT,nL_noRT,nL_RT), result_file) 

# # In[6-2]
# SS_rate_ = [m1_rate[0],m2_rate[0],m3_rate[0]]
# SS_num_ = [m1[0],m2[0],m3[0]]
# SS_RTnum_ = [m1_RT[0],m2_RT[0],m3_RT[0]]
# VIS_rate_ = [m1_rate[1],m2_rate[1],m3_rate[1]]
# VIS_num_ = [m1[1],m2[1],m3[1]]
# VIS_RTnum_ = [m1_RT[1],m2_RT[1],m3_RT[1]]
# AUD_rate_ = [m1_rate[2],m2_rate[2],m3_rate[2]]
# AUD_num_ = [m1[2],m2[2],m3[2]]
# AUD_RTnum_ = [m1_RT[2],m2_RT[2],m3_RT[2]]

# figsize = (3.5, 2)
# xLabel = ['Module 1', 'Module 2', 'Module 3']
# bar_width = 0.3
# fig1 = plt.figure(figsize=figsize)
# ax1 = fig1.add_subplot(1, 1, 1)  
# xtick=np.asarray(range(len(xLabel)))
# ax1.bar(x=xtick-bar_width,width=bar_width,height=np.asanyarray(SS_rate_)*100,label='SS',color=regionNameColor_all[0][1])
# ax1.bar(x=xtick,width=bar_width,height=np.asanyarray(VIS_rate_)*100,label='VIS',color=regionNameColor_all[1][1])
# ax1.bar(x=xtick+bar_width,width=bar_width,height=np.asanyarray(AUD_rate_)*100,label='AUD',color=regionNameColor_all[2][1])
# plt.xticks(xtick, xLabel,rotation=45)
# plt.ylim(0,90)
# plt.ylabel('Percentage of neurons\nprojecting to RT (%)')
# plt.legend()
# for ii in range(len(SS_RTnum_)):
#     _,pMii_01 = scipy.stats.fisher_exact([ [SS_RTnum_[ii],SS_num_[ii]-SS_RTnum_[ii]], [VIS_RTnum_[ii],VIS_num_[ii]-VIS_RTnum_[ii]] ])
#     print('Module',ii+1,'SS vs VIS:  fisher_exact P = ', pMii_01)
#     _,pMii_02 = scipy.stats.fisher_exact([ [SS_RTnum_[ii],SS_num_[ii]-SS_RTnum_[ii]], [AUD_RTnum_[ii],AUD_num_[ii]-AUD_RTnum_[ii]] ])
#     print('Module',ii+1,'SS vs AUD:  fisher_exact P = ', pMii_02)
#     _,pMii_12 = scipy.stats.fisher_exact([ [VIS_RTnum_[ii],VIS_num_[ii]-VIS_RTnum_[ii]], [AUD_RTnum_[ii],AUD_num_[ii]-AUD_RTnum_[ii]] ])
#     print('Module',ii+1,'VSI vs AUD: fisher_exact P = ', pMii_12)
# plt.savefig(dirName4+'barGraph_RT_percentage_of_{}_{}_{}.pdf'.format(regionNameColor_all[0][0],regionNameColor_all[1][0],regionNameColor_all[2][0]),format='pdf')

# # In[6-3]
# SS_num_rate = np.asarray(SS_num_)/len(neuronList_SS2TH)
# VIS_num_rate = np.asarray(VIS_num_)/len(neuronList_VIS2TH)
# AUD_num_rate = np.asarray(AUD_num_)/len(neuronList_AUD2TH)
# figsize = (3.5, 2)
# xLabel = ['Module 1', 'Module 2', 'Module 3']
# bar_width = 0.3
# fig1 = plt.figure(figsize=figsize)
# ax1 = fig1.add_subplot(1, 1, 1)  
# xtick=np.asarray(range(len(xLabel)))
# ax1.bar(x=xtick-bar_width,width=bar_width,height=np.asanyarray(SS_num_rate)*100,label='SS',color=regionNameColor_all[0][1])
# ax1.bar(x=xtick,width=bar_width,height=np.asanyarray(VIS_num_rate)*100,label='VIS',color=regionNameColor_all[1][1])
# ax1.bar(x=xtick+bar_width,width=bar_width,height=np.asanyarray(AUD_num_rate)*100,label='AUD',color=regionNameColor_all[2][1])
# plt.xticks(xtick, xLabel,rotation=45)
# plt.ylim(0,110)
# plt.ylabel('Percentage of neurons\nprojecting to each module (%)')
# plt.legend()
# for ii in range(len(SS_RTnum_)):
#     _,pMii_01 = scipy.stats.fisher_exact([ [SS_num_[ii],len(neuronList_SS2TH)-SS_num_[ii]], [VIS_num_[ii],len(neuronList_VIS2TH)-VIS_num_[ii]] ])
#     print('Module',ii+1,'SS vs VIS:  fisher_exact P = ', pMii_01)
#     _,pMii_02 = scipy.stats.fisher_exact([ [SS_RTnum_[ii],len(neuronList_SS2TH)-SS_RTnum_[ii]], [AUD_num_[ii],len(neuronList_AUD2TH)-AUD_num_[ii]] ])
#     print('Module',ii+1,'SS vs AUD:  fisher_exact P = ', pMii_02)
#     _,pMii_12 = scipy.stats.fisher_exact([ [VIS_num_[ii],len(neuronList_VIS2TH)-VIS_num_[ii]], [AUD_num_[ii],len(neuronList_AUD2TH)-AUD_num_[ii]] ])
#     print('Module',ii+1,'VSI vs AUD: fisher_exact P = ', pMii_12)
# plt.savefig(dirName4+'barGraph_eachModule_percentage_of_{}_{}_{}.pdf'.format(regionNameColor_all[0][0],regionNameColor_all[1][0],regionNameColor_all[2][0]),format='pdf')

# In[7] SS_VIS_AUD_to 1 TH sub-area
# brName = 'LP'
# zorder_all = [2,1,3]
# brName = 'MG'
# zorder_all = [2,3,1]
brName = 'PO'
zorder_all = [1,2,3]

dirName5 = dirName+'SS_VIS_AUD_2_{}/'.format(brName)
if not os.path.exists(dirName5):
    os.mkdir(dirName5)
    
with open(('../resource/2024_Ana_1/SS_VIS_AUD_2_TH_20240522/SS_VIS_AUD_2_TH_df_{}.pkl').format(prop_), 'rb') as f:
    df1_all = pickle.load(f)

re.setRegion(regionName=brName,regionColor=[0.5,0.5,0.5])
_ = re.getRegionMask()

# In[7-1] 
neuronvis = nv.neuronVis((1200,900),renderModel=0) 
neuronvis.addRegion(re.regionName,re.regionColor)
pngName = '{}_2_'.format(regionName)+re.regionName 

nL_id_all = []
nL_all = []
for ii in range(3)[0:3]:
    df1 = df1_all[ii]
    ser_ = df1.T[brName+'-ipsi']
    ser__ = ser_[ser_>thresholdNum_TH]
    nL_id = list(ser__.index)
    nL_id_all.append(nL_id)
    nL_ = nlID.ID2List(nL_id,sampleidRange=[0,6],neuronidRange=[7,10])
    nL_all.append(nL_)
    pngName_1 = '{}_2_'.format(regionNameColor_all[ii][0])+re.regionName 
    for neuron in tqdm(nL_):
        tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
        edges = re.tree2edges(tree,side='right',mirrorSomaTo='right')
        if edges:   
            re.buildTree(edges,somaHide=True)
            neuronvis = re.renderTree(lineWidth=1,color=regionNameColor_all[ii][1],somaColor=[1,1,1],
                                   backgroundColor=[1,1,1],clearRoot=True,clearRegion=False,axis_=False,
                                   neuronvis=neuronvis,clip=[0,0,1,-5700.0])
    re.save3View(dirName5,pngName_1,dist=10000)
    neuronvis.clear(root=True,neurons=True,regions=False)
# re.save3View(dirName5,pngName,dist=10000)
neuronvis.render.closeWindow()
        
# In[7-2] 
dirName5_1 = dirName5+'slice/'
if not os.path.exists(dirName5_1):
    os.mkdir(dirName5_1)        

nrrdContext = nrrd.read('../resource/average_template_10_8bit.nrrd')
average_template = nrrdContext[0]

# # In[7-2-1] load mask of brain region 
pa = copy.deepcopy(pa_0)
regionNameColor_t = pa.setTargetRegion(brName,color = [(0, 1, 0)])
APList = np.asarray(range(-30,10,2))/10 # in mm
regi = regionNameColor_t[0]
br1= br.getRegion(regi)
br1.annotation()
regiMask = br1.readdata.astype(np.uint8) # left mask only
print('Region(left) mask of:',regi)

# # In[7-2-2]
neuronList_all = nL_all
endP_all = []
xyz_all = []
for kk in range(3)[0:3]:
    endP = pa.getEndPosition(neuronList=neuronList_all[kk])
    endP_all.append(endP)
    
    # # In[2-4]
    xyz = []
    for points in endP:
        for p in points:
            xyz.append(list(np.asarray(p.xyz)/10))
    xyz_all.append(xyz)
with open((dirName5_1+'endP_xyz_all.pkl'), 'wb') as result_file:
    pickle.dump(xyz_all, result_file) 
# In[7-2-2]
for kk in range(3)[0:3]:
    xyz = xyz_all[kk]
    # fig = plt.figure(figsize=(1.5, 3), dpi=300)
    ii = 1
    for AP in APList:
        x = int( (-1000*AP + 5472)/10 )
        slice_ = average_template[x,:,:]
        regiMask_ = regiMask[x,:,:]
        # regiMask_ = regiMask.sum(1).astype(np.uint8)
        regiMask_[regiMask_>0] = 255
            
        kernel = np.ones((2,2),np.uint8)
        regiMask_ = cv2.morphologyEx(regiMask_,cv2.MORPH_CLOSE,kernel)
        regiEdge_ = cv2.Canny(regiMask_,0,255)
        cv2.imshow('raw', regiMask_)
        cv2.imshow('Canny', regiEdge_)
        edgeP = []
        for ii in range(regiEdge_.shape[0]):
            for jj in range(regiEdge_.shape[1]):
                if regiEdge_[ii,jj] == 255:
                    edgeP.append([ii,jj])
        edgeP = np.asarray(edgeP)
        # # In[1-4] show template and edge
        if edgeP != []:
            fig = plt.figure()
            ax = plt.imshow(slice_,cmap='gray',vmin=0,vmax=255,zorder=0)
            plt.scatter(edgeP[:,1],edgeP[:,0],s=0.01,c=[(1,1,1)],zorder=2)
        else:
            continue
        xyz_ = []
        for p in xyz:
            if p[0]-10 < x < p[0]+10:
                # if p[2] < 570:
                p[2] = 1140 - p[2]
                xyz_.append(p)
               
        if xyz_ != []:
            plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor_all[kk][1],marker=',',zorder=1)
            
        # xyz_ = []
        # for p in xyz1:
        #     if p[0]-10 < x < p[0]+10:
        #         # if p[2] < 570:
        #         p[2] = 1140 - p[2]
        #         xyz_.append(p)
               
        # if xyz_ != []:
        #     # plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor_s[1],marker=',',zorder=1)
        #     plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=[1,1,0],marker=',',zorder=1)
        plt.box(on=False)
        plt.xticks(ticks=[])
        plt.yticks(ticks=[])
        plt.title('Bregma {:.2f} mm'.format(AP),fontsize=20)
        ii += 1
        fig.savefig(dirName5_1+regionNameColor_all[kk][0]+'2{}_slice_AP_{:.2f}_mm_2.pdf'.format(brName,AP))
        fig.savefig(dirName5_1+regionNameColor_all[kk][0]+'2{}_slice_AP_{:.2f}_mm_2.png'.format(brName,AP))
            
# In[7-2-3]
with open((dirName5_1+'endP_xyz_all.pkl'), 'rb') as result_file:
    xyz_all = pickle.load(result_file) 
ii = 1
for AP in APList:
    x = int( (-1000*AP + 5472)/10 )
    slice_ = average_template[x,:,:]
    regiMask_ = regiMask[x,:,:]
    # regiMask_ = regiMask.sum(1).astype(np.uint8)
    regiMask_[regiMask_>0] = 255
        
    kernel = np.ones((2,2),np.uint8)
    regiMask_ = cv2.morphologyEx(regiMask_,cv2.MORPH_CLOSE,kernel)
    regiEdge_ = cv2.Canny(regiMask_,0,255)
    cv2.imshow('raw', regiMask_)
    cv2.imshow('Canny', regiEdge_)
    edgeP = []
    for ii in range(regiEdge_.shape[0]):
        for jj in range(regiEdge_.shape[1]):
            if regiEdge_[ii,jj] == 255:
                edgeP.append([ii,jj])
    edgeP = np.asarray(edgeP)
    # # In[1-4] show template and edge
    if edgeP != []:
        fig = plt.figure()
        ax = plt.imshow(slice_,cmap='gray',vmin=0,vmax=255,zorder=0)
        plt.scatter(edgeP[:,1],edgeP[:,0],s=0.01,c=[(1,1,1)],zorder=10)
    else:
        continue
    for kk in range(3)[0:3]:
        xyz = xyz_all[kk]
        xyz_ = []
        for p in xyz:
            if p[0]-10 < x < p[0]+10:
                # if p[2] < 570:
                p[2] = 1140 - p[2]
                xyz_.append(p)
               
        if xyz_ != []:
            plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor_all[kk][1],marker=',',zorder=zorder_all[kk])
        
    plt.box(on=False)
    plt.xticks(ticks=[])
    plt.yticks(ticks=[])
    plt.title('Bregma {:.2f} mm'.format(AP),fontsize=20)
    ii += 1
    fig.savefig(dirName5_1+regionName+'2{}_slice_AP_{:.2f}_mm_2.pdf'.format(brName,AP))
    fig.savefig(dirName5_1+regionName+'2{}_slice_AP_{:.2f}_mm_2.png'.format(brName,AP))







