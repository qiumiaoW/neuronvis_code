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
from upsetplot import UpSet
from upsetplot import from_indicators
import matplotlib.pyplot as plt
import matplotlib as mpl


def distance_(p1,p2):
    return ((p1.x-p2.x)**2+(p1.y-p2.y)**2+(p1.z-p2.z)**2)**0.5

layer = [120, 400, 570, 850, 1200] # in micron, SS results employing ../neuronVis/LayerThickness.py
layerName = ['L1','L2/3','L4','L5','L6']

regionColor_all_vs = [ [[0.8,0.3,0],[1,0.7,0.2]],[[0.0,0.6,0.0],[0.4,1,0.4]],[[0,0.3,0.8],[0.2,0.7,1]] ]
regionNameColor_set = [ ['SS',[1,0.5,0]],['VIS',[0.2,0.8,0.2]],['AUD',[0,0.5,1]] ]

thresholdLen = 1 # in mm
ipsi = True
occupyRange = 20 # in um
thresholdNum = 5
thresholdNum_subRegion = 2
prop_ = 'terminal'
pa = copy.deepcopy(pa_0)

# In[0-0]
regionNameColor_s = pa.setSourceRegion('SS',color = [(1, 0, 1)])
regionNameColor_t = pa.setTargetRegion('TH',color = [(0, 1, 0)])
# neuronList_SS2TH = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)
with open(('../resource/2024_Ana_1/SS_VIS_AUD_2_TH_20240422/neuronList_SS_VIS_AUD.pkl'), 'rb') as result_file:
    neuronList_SS,neuronList_SS2TH,neuronList_SS2RT,neuronList_VIS,neuronList_VIS2TH,neuronList_VIS2RT,\
        neuronList_AUD,neuronList_AUD2TH,neuronList_AUD2RT = pickle.load(result_file) 
areas = ['VP','PO','VAL']
pa.getParentbr(subbrUnique_=areas)
# df = pa.getTargetProperty(neuronList=neuronList_SS2TH, prop_=prop_) 

with open(('../resource/2024_Ana_1/SS_2_TH_coProjecting_20240510/df.pkl'), 'rb') as result_file:
    df = pickle.load(result_file)

df_1 = copy.deepcopy(df.iloc[0:3])
df_1.set_index(pd.Index(pa.subbrUnique_),inplace=True)
df_1[df_1<=thresholdNum_subRegion] = 0
df_1[df_1>0] = 1
# In[0-1]
# dirName = '../resource/SS_VIS_AUD_2_TH_20231127_20240111/'
dirName = '../resource/2024_Ana_1/'+regionNameColor_s[0]+'_2_'+regionNameColor_t[0]+'_coProjecting_20241104/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
# with open((dirName+'neuronList_SS_VIS_AUD.pkl'), 'wb') as result_file:
#     pickle.dump((neuronList_SS,neuronList_SS2TH,neuronList_SS2RT,neuronList_VIS,neuronList_VIS2TH,neuronList_VIS2RT,
#                  neuronList_AUD,neuronList_AUD2TH,neuronList_AUD2RT), result_file) 
with open((dirName+'df.pkl'), 'wb') as result_file:
    pickle.dump(df,result_file)
    
# In[1] quantify projection number
regionNameColor0 = regionNameColor_set[0]
regionNameColor1 = regionNameColor_set[1]
regionNameColor2 = regionNameColor_set[2]
# regionNameColor_set = [regionNameColor0, regionNameColor1, regionNameColor2]

# with open(('../resource/SS_VIS_AUD_2_TH_20231127/neuronList_SS_VIS_AUD.pkl'), 'rb') as result_file:
#     neuronList_SS,neuronList_SS2TH,neuronList_SS2RT,neuronList_VIS,neuronList_VIS2TH,neuronList_VIS2RT,\
#         neuronList_AUD,neuronList_AUD2TH,neuronList_AUD2RT = pickle.load(result_file) 

# In[2]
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

# _, _, neuronList_SS2TH_h = regionPick(neuronList_SS2TH,layer_='p',position_=len(regionNameColor0[0])) # for h

layer_ = '5'
_, nL_SS_5, _ = regionPick(neuronList_SS,layer_=layer_,position_=len(regionNameColor0[0])) # for 5, 6, p
lab_5, nL_SS2TH_5, _ = regionPick(neuronList_SS2TH,layer_=layer_,position_=len(regionNameColor0[0])) # for 5, 6, p

layer_ = '6'
_, nL_SS_6, _ = regionPick(neuronList_SS,layer_=layer_,position_=len(regionNameColor0[0])) # for 5, 6, p
lab_6, nL_SS2TH_6, _ = regionPick(neuronList_SS2TH,layer_=layer_,position_=len(regionNameColor0[0])) # for 5, 6, p

# In[3] upsetplot    by Jiao Zhuolei
dfnew = df_1.T[lab_5]
dftmp = dfnew
areas_to_plot = []
for area in areas:
    areas_to_plot.append(area+"_projection")
    dftmp[area+"_projection"] = ""
    dftmp.loc[dftmp[area]>0,area+"_projection"] = True
    dftmp.loc[dftmp[area]==0,area+"_projection"] = False
aa = from_indicators(areas_to_plot,data= dftmp)
aaa = UpSet(aa,show_counts=False,sort_categories_by='-input',facecolor='red')
val_5 = np.asarray(aaa.intersections)
totals_5 = np.asarray(aaa.totals)
fig = aaa.plot()
fig['intersections'].set_ylim([0,210])
fig['totals'].set_xlim([490,0])
plt.savefig((dirName+'upsetplot_aggression_L5_1.pdf'),format='pdf')
# plt.savefig("upsetplot_aggression.pdf",dpi =600,format="pdf")
# plt.savefig("upsetplot_aggression.jpg",dpi =600,format="jpg")
# plt.close()

dfnew = df_1.T[lab_6]
dftmp = dfnew
areas_to_plot = []
for area in areas:
    areas_to_plot.append(area+"_projection")
    dftmp[area+"_projection"] = ""
    dftmp.loc[dftmp[area]>0,area+"_projection"] = True
    dftmp.loc[dftmp[area]==0,area+"_projection"] = False
aa = from_indicators(areas_to_plot,data= dftmp)
aaa = UpSet(aa,show_counts=False,sort_categories_by='-input',facecolor='black')
val_6 = np.asarray(aaa.intersections)
totals_6 = np.asarray(aaa.totals)
fig = aaa.plot()
fig['intersections'].set_ylim([0,210])
fig['totals'].set_xlim([490,0])
plt.savefig((dirName+'upsetplot_aggression_L6_1.pdf'),format='pdf')
# In[3-1] 
dfnew = df_1.T[np.asarray(lab_5)+np.asarray(lab_6)]
dftmp = dfnew
areas_to_plot = []
for area in areas:
    areas_to_plot.append(area+"_projection")
    dftmp[area+"_projection"] = ""
    dftmp.loc[dftmp[area]>0,area+"_projection"] = True
    dftmp.loc[dftmp[area]==0,area+"_projection"] = False
aa = from_indicators(areas_to_plot,data= dftmp)
aaa = UpSet(aa,show_percentages=False,sort_categories_by='-input')
fig = aaa.plot()
fig['intersections'].set_ylim([0,210])
fig['totals'].set_xlim([490,0])
plt.savefig((dirName+'upsetplot_aggression_L5andL6.pdf'),format='pdf')

# In[3-2] fisher_exact test
pValue = pd.DataFrame(aaa.intersections)
pValue['p'] = 0
for ii in range(len(val_5)):
     _,pValue['p'].iloc[ii] = scipy.stats.fisher_exact([ [val_5[ii],val_5.sum()-val_5[ii]], [val_6[ii],val_6.sum()-val_6[ii]] ])

pValue.to_csv(dirName+'fisher_exact_pValue_L5vsL6_intersections.csv')
 
pValue = pd.DataFrame(aaa.totals)
pValue['p'] = 0
for ii in range(len(totals_5)):
     _,pValue['p'].iloc[ii] = scipy.stats.fisher_exact([ [totals_5[ii],val_5.sum()-totals_5[ii]], [totals_6[ii],val_6.sum()-totals_6[ii]] ])

pValue.to_csv(dirName+'fisher_exact_pValue_L5vsL6_totals.csv')

# In[4] example
df_2 = copy.deepcopy(df.iloc[0:len(areas)])
df_2.set_index(df_1.index,inplace=True)
df_2[df_2<=thresholdNum*3] = 0
df_3 = df_2.loc[:,(df_2!=0).all(axis=0)]
nL_id = df_3.T.index
nL_ = nlID.ID2List(nL_id,neuronidRange=[7,10])

# In[4-1]
dist = 6500
colormap = [[0, 0, 0],[1, 0, 1], [0, 1, 0], [1, 0, 0]]
regionList = ['TH']
regionList.extend(areas)
neuronvis = nv.neuronVis((800,600))
neuronvis.addRegion('TH',[0.5,0.5,0.5])
for neuron in nL_[0:]:
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    newNeuron1 = NeuronProcess.UpSampleFromNeuronTree(tree,space=5)
    for ii in range(len(regionList)-1,-1,-1):
        re.setRegion(regionList[ii],colormap[ii])
        re.getRegionMask()
        edges = re.tree2edges(newNeuron1,side='right')
        clip_ = [0,0,1,-5700.0]
        if edges:   
            re.buildTree(edges,somaHide=True)
            neuronvis = re.renderTree(lineWidth=3,color=colormap[ii],somaColor=[1,1,1],
                                           backgroundColor=[1,1,1],clearRoot=True,axis_=False,
                                           neuronvis=neuronvis,clip=clip_)
    neuronvis.render.setLookAt(eye=(0,-1*dist,0),center=(0,0,0),up=(-1,0,0)) # dorsal
    neuronvis.render.savepng(dirName+'dorsal_'+neuron['sampleid']+'_'+neuron['name']+'.png')
    # neuronvis.render.run()
    neuronvis.clear(root=True,neurons=True,regions=False)
neuronvis.render.closeWindow()

# In[4-2]
df_2 = copy.deepcopy(df.iloc[0:len(areas)])
df_2.set_index(df_1.index,inplace=True)
df_2[df_2<=thresholdNum*2] = 0
df_3 = df_2.loc[:,(df_2!=0).all(axis=0)]
nL_id = df_3.T.index
nL_ = nlID.ID2List(nL_id,neuronidRange=[7,10])

dist = 10000
pngName = 'all_{}ex'.format(len(nL_))
# colormap = [[0, 0, 0],[1, 0, 1], [0, 1, 0], [1, 0, 0]]
# regionList = ['TH']
colormap = [[1, 0, 1], [0, 1, 0], [1, 0, 0]]
regionList = []
regionList.extend(areas)
neuronvis = nv.neuronVis((800,600))
neuronvis.addRegion('TH',[0.5,0.5,0.5])
for neuron in nL_[0:]:
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    newNeuron1 = NeuronProcess.UpSampleFromNeuronTree(tree,space=5)
    for ii in range(len(regionList)-1,-1,-1):
        re.setRegion(regionList[ii],colormap[ii])
        re.getRegionMask()
        edges = re.tree2edges(newNeuron1,side='right')
        clip_ = [0,0,1,-5700.0]
        if edges:   
            re.buildTree(edges,somaHide=True)
            neuronvis = re.renderTree(lineWidth=2,color=colormap[ii],somaColor=[1,1,1],
                                           backgroundColor=[1,1,1],clearRoot=True,axis_=False,
                                           neuronvis=neuronvis,clip=clip_)
    neuronvis.render.setLookAt(eye=(0,-1*dist,0),center=(0,0,0),up=(-1,0,0)) # dorsal
    # neuronvis.render.run()
re.save3View(dirName, pngName,dist=dist)
neuronvis.render.closeWindow()



# In[5] primary vs higher
dirName = '../resource/2024_Ana_1/SS_VIS_AUD_2_TH_coProjecting_20240517/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
    
with open('../resource/2024_Ana_1/SS_2_TH_coProjecting_20240510/df.pkl', 'rb') as result_file:
    df = pickle.load(result_file)
    
df_1 = copy.deepcopy(df.iloc[0:3])
df_1.set_index(pd.Index(pa.subbrUnique_),inplace=True)
df_1[df_1<=thresholdNum_subRegion] = 0
df_1[df_1>0] = 1

df_4 = df_1.loc[:,(df_1!=0).all(axis=0)]
nL_id = df_4.T.index
nL_ = nlID.ID2List(nL_id,neuronidRange=[7,10])
nL_SS = nlID.listAddInfo(nL_)

_, nL_SS_p, nL_SS_h = regionPick(nL_SS,layer_='p',position_=len(regionNameColor_set[0][0]))

with open('../resource/2024_Ana_1/VIS_2_TH_coProjecting_20240510_2/df.pkl', 'rb') as result_file:
    df = pickle.load(result_file)
    
df_1 = copy.deepcopy(df.iloc[0:3])
df_1.set_index(pd.Index(pa.subbrUnique_),inplace=True)
df_1[df_1<=thresholdNum_subRegion] = 0
df_1[df_1>0] = 1

df_4 = df_1.loc[:,(df_1!=0).all(axis=0)]
nL_id = df_4.T.index
nL_ = nlID.ID2List(nL_id,neuronidRange=[7,10])
nL_VIS = nlID.listAddInfo(nL_)

_, nL_VIS_p, nL_VIS_h = regionPick(nL_VIS,layer_='p',position_=len(regionNameColor_set[1][0]))

with open('../resource/2024_Ana_1/AUD_2_TH_coProjecting_20240510/df.pkl', 'rb') as result_file:
    df = pickle.load(result_file)
    
df_1 = copy.deepcopy(df.iloc[0:3])
df_1.set_index(pd.Index(pa.subbrUnique_),inplace=True)
df_1[df_1<=thresholdNum_subRegion] = 0
df_1[df_1>0] = 1

df_4 = df_1.loc[:,(df_1!=0).all(axis=0)]
nL_id = df_4.T.index
nL_ = nlID.ID2List(nL_id,neuronidRange=[7,10])
nL_AUD = nlID.listAddInfo(nL_)

_, nL_AUD_p, nL_AUD_h = regionPick(nL_AUD,layer_='p',position_=len(regionNameColor_set[2][0]))

rate_p = [len(nL_SS_p)/len(nL_SS),len(nL_VIS_p)/len(nL_VIS),len(nL_AUD_p)/len(nL_AUD)]
rate_h = 1 - np.array(rate_p)

_,pSS = scipy.stats.fisher_exact([ [len(nL_SS_p),len(nL_VIS_p)+len(nL_AUD_p)], [len(nL_SS_h),len(nL_VIS_h)+len(nL_AUD_h)] ])
_,pVIS = scipy.stats.fisher_exact([ [len(nL_VIS_p),len(nL_SS_p)+len(nL_AUD_p)], [len(nL_VIS_h),len(nL_SS_h)+len(nL_AUD_h)] ])
_,pAUD= scipy.stats.fisher_exact([ [len(nL_AUD_p),len(nL_SS_p)+len(nL_VIS_p)], [len(nL_AUD_h),len(nL_SS_h)+len(nL_VIS_h)] ])

# In[5-1]
figsize = (3, 2)
xLabel = ['SS', 'VIS','AUD']
fig1 = plt.figure(figsize=figsize)
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.7
xtick=np.asarray(range(len(xLabel)))
ax1.bar(x=xtick,width=bar_width,height=np.asanyarray([1,1,1])*100,label='Higher area',color='gray')
ax1.bar(x=xtick,width=bar_width,height=np.asanyarray(rate_p)*100,label='Primary area',color='k')
# ax1.invert_yaxis()
plt.xticks(xtick, xLabel)
plt.ylim(0,110)
plt.ylabel('Percentage of neurons (%)')
plt.legend()
plt.title('p = {:.3f} {:.3f} {:.3f} \n(Fisher exact test)'.format(pSS,pVIS,pAUD))

plt.savefig(dirName+'barGraph_coProjectingNeurons_SS_VIS_AUD_pvsh.pdf',format='pdf')


















