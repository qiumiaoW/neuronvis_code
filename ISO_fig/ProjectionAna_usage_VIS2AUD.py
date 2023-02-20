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


layer = [120, 400, 570, 850, 1200] # in micron, SS results employing ../neuronVis/LayerThickness.py
layerName = ['L1','L2/3','L4','L5','L6']

# In[0-0]
pa = copy.deepcopy(pa_0)
# regionNameColor = ['SS',[0,0,1]]
regionNameColor_s = pa.setSourceRegion('VIS',color = [(1, 0, 1)])
regionNameColor_t = pa.setTargetRegion('AUD',color = [(0, 1, 0)])
thresholdNum = 0
prop_ = 'project'
# In[0]
neuronList = pa.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=thresholdNum,prop_=prop_)

# In[0-1]
# dirName = '../resource/SS_2_VIS/'
dirName = '../resource/'+regionNameColor_s[0]+'_2_'+regionNameColor_t[0]+'_20230220/'
if not os.path.exists(dirName):
    os.mkdir(dirName)

# In[2] cluster in TH
pa.getTargetRegion(neuronList=neuronList, st_level=11,root='AUD',higherLevel=True)
df = pa.getTargetProperty(neuronList=neuronList, prop_=prop_)  

# In[2-1]
ndf=(np.log2(df/1000+1))
# ndf = copy.deepcopy(df)
ndf['Parent'] = pa.parentbrIpsi + pa.parentbrContra
parentbr__ = []
for item_ in pa.parentbrIpsi:
    parentbr__.append(item_[-4:]+item_[-5]+item_[0:-5])
for item_ in pa.parentbrContra:
    parentbr__.append(item_[-6:]+item_[-7]+item_[0:-7])
ndf['Parent__'] = parentbr__
# nndf = ndf.sort_values(by='Parent__',ascending=False,axis = 0)
# nndf = copy.deepcopy(ndf)
nndf = ndf.iloc[:int(df.shape[0]/2),:] # get ipsi
nndf.set_index(pd.Index(pa.subbrUnique_),inplace=True, drop=True)
nndf.pop('Parent__')
parent_ = nndf.pop('Parent')
sub_ = list(nndf.index)
sub = []
for i in sub_[:int(len(sub_)/2)]:
    sub.append(i[:-5])

# In[2-3]
lut1 = dict(zip(parent_.unique(), sns.color_palette("tab20",len(pa.parentbrUnique))*2))
c_parent = parent_.map(lut1)

g = sns.clustermap(nndf, fmt="d", metric='euclidean', method='ward', cmap='plasma',
                   xticklabels=False, yticklabels=True, row_cluster=False, 
                   row_colors=c_parent)

species = pd.Series(data = c_parent)
lut = dict(zip(pd.Series(pa.parentbrUnique).unique(), species.unique()))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Parent',
           bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
fig = g.fig
fig.savefig((dirName+'clusterHeatmap_parentLegend_st11_{:>03d}neurons.pdf').format(len(neuronList)),format='pdf')

# In[6] project region num
nnndf = copy.deepcopy(nndf)
rmLength = 1
nnndf[nnndf<np.log2(rmLength+1)] = 0 # remove < rmLength mm
brNum = nndf.shape[0]
missBrNum = (nnndf == 0).astype(int).sum(axis=0)
targetBrNum = brNum - missBrNum
data = pd.DataFrame(targetBrNum)
data.columns = ['Num']

fig1 = plt.figure()
ax1 = fig1.add_subplot(1, 1, 1)  
ax1 = sns.histplot(data=targetBrNum,bins=list(range(0,11,1)),kde=False)
ax1.set_xlabel("Number of brain regions")
ax1.set_ylabel("Number of neurons")
plt.savefig((dirName+'brNum_distribution_rm{:d}mm.pdf').format(rmLength),format='pdf')

# # In[6-1]
# sampleid = '212258'; neuronid = '041.swc'
# neuronvis = nv.neuronVis((800,600))
# neuronvis.addNeuronByID(sampleid,neuronid,color=[(1,0,1)],dendriteHide=True)
# neuronvis.addRegion('PO',[(0,1,0)])
# neuronvis.addRegion('VPM',[(0,0,1)])
# # neuronvis.addRegion('PO',[(0,1,0)])
# # neuronvis.addRegion('MD',[(0,1,0)])
# neuronvis.addRegion('PF',[(0,1,1)])
# neuronvis.render.setLineWidth(2)
# neuronvis.render.setBackgroundColor([1,1,1])
# neuronvis.render.run()
# neuronvis.render.savepng((dirName+'_{}_{}.png').format(sampleid,neuronid))
# neuronvis.render.closeWindow()

