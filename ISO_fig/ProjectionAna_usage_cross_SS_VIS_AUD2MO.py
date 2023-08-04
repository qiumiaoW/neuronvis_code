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
import NeuronListID as NLID
nlID = NLID.NeuronListID()
import scipy
import venn
from matplotlib_venn import venn2


layer = [120, 400, 570, 850, 1200] # in micron, SS results employing ../neuronVis/LayerThickness.py
layerName = ['L1','L2/3','L4','L5','L6']
regionNameColor0 = ['SS', [1.0,0.5,1.0]]
regionNameColor1 = ['VIS', [0.5,1.0,0.5]]
regionNameColor2 = ['AUD', [0.5,0.5,1.0]]

# In[0-0]
pa = copy.deepcopy(pa_0)
# regionNameColor = ['SS',[0,0,1]]
regionNameColor_s = pa.setSourceRegion(regionNameColor1[0],color = regionNameColor1[1])
thresholdNum = 0
prop_ = 'project'
neuronList_SS = pa.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=thresholdNum,prop_=prop_)
# In[0]
regionNameColor_t0 = pa.setTargetRegion('MO',color = [0.5, 1, 1])
neuronList_MO = pa.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=thresholdNum,prop_=prop_)
regionNameColor_t1 = pa.setTargetRegion(regionNameColor0[0],color = regionNameColor0[1])
neuronList_VIS = pa.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=thresholdNum,prop_=prop_)
regionNameColor_t2 = pa.setTargetRegion(regionNameColor2[0],color = regionNameColor2[1])
neuronList_AUD = pa.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=thresholdNum,prop_=prop_)

# In[0-1]
dirName = '../resource/cross'+regionNameColor0[0]+'_'+regionNameColor1[0]+'_'+regionNameColor2[0]+'_2_'+regionNameColor_t0[0]+'_20230725/'
if not os.path.exists(dirName):
    os.mkdir(dirName)

# In[0-2]
neuronList_VISorAUD = nlID.listAddRegion(nlID.ID2List( set(nlID.list2ID(neuronList_VIS)).union(nlID.list2ID(neuronList_AUD)) ))
neuronList_MOnotVISorAUD = nlID.listAddRegion(nlID.ID2List( set(nlID.list2ID(neuronList_MO)).difference(nlID.list2ID(neuronList_VISorAUD)) ))
neuronList_VISorAUDnotMO = nlID.listAddRegion(nlID.ID2List( set(nlID.list2ID(neuronList_VISorAUD)).difference(nlID.list2ID(neuronList_MO)) ))
neuronList_MOandVISorAUD = nlID.listAddRegion(nlID.ID2List( set(nlID.list2ID(neuronList_MO)).intersection(nlID.list2ID(neuronList_VISorAUD)) ))
# In[0-3]
_,p0 = scipy.stats.fisher_exact([ [len(neuronList_MOnotVISorAUD),len(neuronList_SS)-len(neuronList_MOnotVISorAUD)], 
                                 [len(neuronList_VISorAUDnotMO),len(neuronList_SS)-len(neuronList_VISorAUDnotMO)] ])

# name_ = ['SStoMOnotVISorAUD','SStoVISorAUDnotMO','SStoMOandVISorAUD']
name_ = ['{}to{}not{}or{}'.format(regionNameColor_s[0],regionNameColor_t0[0],regionNameColor_t1[0],regionNameColor_t2[0]),
         '{}to{}or{}not{}'.format(regionNameColor_s[0],regionNameColor_t1[0],regionNameColor_t2[0],regionNameColor_t0[0]),
         '{}to{}and{}or{}'.format(regionNameColor_s[0],regionNameColor_t0[0],regionNameColor_t1[0],regionNameColor_t2[0])]
pecentage_ = [len(neuronList_MOnotVISorAUD)/len(neuronList_SS),len(neuronList_VISorAUDnotMO)/len(neuronList_SS),
              len(neuronList_MOandVISorAUD)/len(neuronList_SS),]
fig1 = plt.figure(figsize=(4,6))
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.7
xtick=np.asarray(range(len(pecentage_)))
ax1.bar(x=xtick[:],height=np.asanyarray(pecentage_[:])*100,width=bar_width,label='',color=regionNameColor_s[1])
plt.xticks(xtick, name_)
plt.ylabel('Percentage of neurons (%)')
plt.title('p = {:.3f} (Fisher exact test)'.format(p0))
plt.ylim(0,65)
# plt.legend()
plt.savefig(dirName+'barGraph_projection_percentage_from_{}.pdf'.format(regionNameColor_s[0]),format='pdf')

# mycolor = [regionNameColor0[1],[0.5,0.5,0.5]]
# labels = venn.get_labels( [set(nlID.list2ID(neuronList_MO)),set(nlID.list2ID(neuronList_VISorAUD))],fill=['percent'] )
# venn.venn2( labels,names=list('AB'),colors=mycolor )
# In[0-4]
fig1 = plt.figure(figsize=(4,3))
v = venn2( [set(nlID.list2ID(neuronList_MO)), set(nlID.list2ID(neuronList_VISorAUD))],
          set_labels = ('{} to MO'.format(regionNameColor_s[0]), 
        '{} to {} or {}'.format(regionNameColor_s[0],regionNameColor_t1[0],regionNameColor_t2[0])),
          set_colors=(regionNameColor_s[1],regionNameColor_t0[1]),alpha=1.0 )
plt.title('p = {:.3f} (Fisher exact test)'.format(p0))
plt.savefig(dirName+'venn_projection_percentage_from_{}.pdf'.format(regionNameColor_s[0]),format='pdf')