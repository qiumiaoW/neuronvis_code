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


def distance_(p1,p2):
    return ((p1.x-p2.x)**2+(p1.y-p2.y)**2+(p1.z-p2.z)**2)**0.5

layer = [120, 400, 570, 850, 1200] # in micron, SS results employing ../neuronVis/LayerThickness.py
layerName = ['L1','L2/3','L4','L5','L6']

thresholdLen = 1 # in mm
ipsi = True
occupyRange = 20 # in um
thresholdNum = 5
prop_ = 'terminal'
# In[0-0]
pa = copy.deepcopy(pa_0)
regionNameColor_s = pa.setSourceRegion('SS',color = [(1, 0, 1)])
neuronList_SS = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)
regionNameColor_t = pa.setTargetRegion('SCm',color = [(0, 1, 0)])
neuronList_SS2RT = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)

pa = copy.deepcopy(pa_0)
regionNameColor_s = pa.setSourceRegion('VIS',color = [(1, 0, 1)])
neuronList_VIS = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)
regionNameColor_t = pa.setTargetRegion('SCm',color = [(0, 1, 0)])
neuronList_VIS2RT = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)

pa = copy.deepcopy(pa_0)
regionNameColor_s = pa.setSourceRegion('AUD',color = [(1, 0, 1)])
neuronList_AUD = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)
regionNameColor_t = pa.setTargetRegion('SCm',color = [(0, 1, 0)])
neuronList_AUD2RT = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)
# In[0-1]
dirName = '../resource/SS_VIS_AUD_2_PTLp_MOs_20231129/'
# dirName = '../resource/'+regionNameColor_s[0]+'_2_'+regionNameColor_t[0]+'_20230708/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
with open((dirName+'neuronList_SS_VIS_AUD_2{}.pkl'.format(regionNameColor_t[0])), 'wb') as result_file:
    pickle.dump((neuronList_SS,neuronList_SS2RT,neuronList_VIS,neuronList_VIS2RT,
                  neuronList_AUD,neuronList_AUD2RT), result_file) 

# In[1] quantify projection number
regionNameColor0 = ['SS', [1.0,0.5,1.0]]
regionNameColor1 = ['VIS', [0.5,1.0,0.5]]
regionNameColor2 = ['AUD', [0.5,0.5,1.0]]

with open(('../resource/SS_VIS_AUD_2_PTLp_MOs_20231129/neuronList_SS_VIS_AUD_2{}.pkl'.format(regionNameColor_t[0])), 'rb') as result_file:
    neuronList_SS,neuronList_SS2RT,neuronList_VIS,neuronList_VIS2RT,\
        neuronList_AUD,neuronList_AUD2RT = pickle.load(result_file) 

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

# _, _, neuronList_SS2TH_ = regionPick(neuronList_SS2TH,layer_='p',position_=len(regionNameColor0[0])) # for h

# layer_ = '5'
# _, nL_SS_5, _ = regionPick(neuronList_SS,layer_=layer_,position_=len(regionNameColor0[0])) # for 5, 6, p
# _, nL_SS2RT_5, _ = regionPick(neuronList_SS2RT,layer_=layer_,position_=len(regionNameColor0[0])) # for 5, 6, p
# _, nL_SS2TH_5, _ = regionPick(neuronList_SS2TH,layer_=layer_,position_=len(regionNameColor0[0])) # for 5, 6, p
# _, nL_VIS_5, _ = regionPick(neuronList_VIS,layer_=layer_,position_=len(regionNameColor1[0])) # for 5, 6, p
# _, nL_VIS2RT_5, _ = regionPick(neuronList_VIS2RT,layer_=layer_,position_=len(regionNameColor1[0])) # for 5, 6, p
# _, nL_VIS2TH_5, _ = regionPick(neuronList_VIS2TH,layer_=layer_,position_=len(regionNameColor1[0])) # for 5, 6, p
# _, nL_AUD_5, _ = regionPick(neuronList_AUD,layer_=layer_,position_=len(regionNameColor2[0])) # for 5, 6, p
# _, nL_AUD2RT_5, _ = regionPick(neuronList_AUD2RT,layer_=layer_,position_=len(regionNameColor2[0])) # for 5, 6, p
# _, nL_AUD2TH_5, _ = regionPick(neuronList_AUD2TH,layer_=layer_,position_=len(regionNameColor2[0])) # for 5, 6, p

# layer_ = '6'
# _, nL_SS_6, _ = regionPick(neuronList_SS,layer_=layer_,position_=len(regionNameColor0[0])) # for 5, 6, p
# _, nL_SS2RT_6, _ = regionPick(neuronList_SS2RT,layer_=layer_,position_=len(regionNameColor0[0])) # for 5, 6, p
# _, nL_SS2TH_6, _ = regionPick(neuronList_SS2TH,layer_=layer_,position_=len(regionNameColor0[0])) # for 5, 6, p
# _, nL_VIS_6, _ = regionPick(neuronList_VIS,layer_=layer_,position_=len(regionNameColor1[0])) # for 5, 6, p
# _, nL_VIS2RT_6, _ = regionPick(neuronList_VIS2RT,layer_=layer_,position_=len(regionNameColor1[0])) # for 5, 6, p
# _, nL_VIS2TH_6, _ = regionPick(neuronList_VIS2TH,layer_=layer_,position_=len(regionNameColor1[0])) # for 5, 6, p
# _, nL_AUD_6, _ = regionPick(neuronList_AUD,layer_=layer_,position_=len(regionNameColor2[0])) # for 5, 6, p
# _, nL_AUD2RT_6, _ = regionPick(neuronList_AUD2RT,layer_=layer_,position_=len(regionNameColor2[0])) # for 5, 6, p
# _, nL_AUD2TH_6, _ = regionPick(neuronList_AUD2TH,layer_=layer_,position_=len(regionNameColor2[0])) # for 5, 6, p

layer_ = 'p'
_, nL_SS_5, _ = regionPick(neuronList_SS,layer_=layer_,position_=len(regionNameColor0[0])) # for 5, 6, p
_, nL_SS2RT_5, _ = regionPick(neuronList_SS2RT,layer_=layer_,position_=len(regionNameColor0[0])) # for 5, 6, p
_, nL_VIS_5, _ = regionPick(neuronList_VIS,layer_=layer_,position_=len(regionNameColor1[0])) # for 5, 6, p
_, nL_VIS2RT_5, _ = regionPick(neuronList_VIS2RT,layer_=layer_,position_=len(regionNameColor1[0])) # for 5, 6, p
_, nL_AUD_5, _ = regionPick(neuronList_AUD,layer_=layer_,position_=len(regionNameColor2[0])) # for 5, 6, p
_, nL_AUD2RT_5, _ = regionPick(neuronList_AUD2RT,layer_=layer_,position_=len(regionNameColor2[0])) # for 5, 6, p

layer_ = 'h'
_, _, nL_SS_6 = regionPick(neuronList_SS,layer_='p',position_=len(regionNameColor0[0])) # for h
_, _, nL_SS2RT_6 = regionPick(neuronList_SS2RT,layer_='p',position_=len(regionNameColor0[0])) # for h
_, _, nL_VIS_6 = regionPick(neuronList_VIS,layer_='p',position_=len(regionNameColor1[0])) # for h
_, _ , nL_VIS2RT_6= regionPick(neuronList_VIS2RT,layer_='p',position_=len(regionNameColor1[0])) # for h
_, _, nL_AUD_6 = regionPick(neuronList_AUD,layer_='p',position_=len(regionNameColor2[0])) # for h
_, _, nL_AUD2RT_6 = regionPick(neuronList_AUD2RT,layer_='p',position_=len(regionNameColor2[0])) # for h

# In[2-1]
rate_5_ = [len(nL_SS2RT_5)/len(nL_SS_5),len(nL_VIS2RT_5)/len(nL_VIS_5),len(nL_AUD2RT_5)/len(nL_AUD_5)]
rate_6_ = [len(nL_SS2RT_6)/len(nL_SS_6),len(nL_VIS2RT_6)/len(nL_VIS_6),len(nL_AUD2RT_6)/len(nL_AUD_6)]
_,pSS = scipy.stats.fisher_exact([ [len(nL_SS2RT_5),len(nL_SS_5)-len(nL_SS2RT_5)], [len(nL_SS2RT_6),len(nL_SS_6)-len(nL_SS2RT_6)] ])
_,pVIS = scipy.stats.fisher_exact([ [len(nL_VIS2RT_5),len(nL_VIS_5)-len(nL_VIS2RT_5)], [len(nL_VIS2RT_6),len(nL_VIS_6)-len(nL_VIS2RT_6)] ])
_,pAUD= scipy.stats.fisher_exact([ [len(nL_AUD2RT_5),len(nL_AUD_5)-len(nL_AUD2RT_5)], [len(nL_AUD2RT_6),len(nL_AUD_6)-len(nL_AUD2RT_6)] ])

figsize = (3, 2)
xLabel = ['SS', 'VIS','AUD']
fig1 = plt.figure(figsize=figsize)
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.4
xtick=np.asarray(range(len(xLabel)))
ax1.bar(x=xtick,width=bar_width,height=np.asanyarray(rate_5_)*100,label='Primary area',color='orange')
ax1.bar(x=xtick+bar_width,width=bar_width,height=np.asanyarray(rate_6_)*100,label='Higher area',color='orangered')
# ax1.invert_yaxis()
plt.xticks(xtick+bar_width/2, xLabel)
plt.ylim(0,40)
plt.ylabel('Percentage of neurons\nprojecting to {} (%)'.format(regionNameColor_t[0]))
plt.legend()
plt.title('p = {:.3f} {:.3f} {:.3f} \n(Fisher exact test)'.format(pSS,pVIS,pAUD))

plt.savefig(dirName+'barGraph_2{}_percentage_SS_VIS_AUD_PvsH.pdf'.format(regionNameColor_t[0]),format='pdf')






