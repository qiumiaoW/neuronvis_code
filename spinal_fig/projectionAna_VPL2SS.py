# -*- coding: utf-8 -*-
"""
Created on Mon Dec 12 09:27:22 2022

@author: pc
"""
import sys,os,inspect,copy
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
import seaborn as sns
from matplotlib.patches import Patch
import ProjectionAna as PA
pa_0 = PA.ProjectionAna()


layer = [120, 400, 570, 850, 1200] # in micron, SS results employing ../neuronVis/LayerThickness.py
layerName = ['L1','L2/3','L4','L5','L6']

prop_ =  'project'
regionName = 'VPL'
regionColor = [1,1,1]
side = 'contra'#'bilateral'
ipsi = False
somaSide='right'
thresholdNum = 0
thresholdLen = 0 # in mm

# In[0-0]
f = "../spinal_fig/cluster_eachNeuron_TH.csv"
neuronList_ID = list(pd.read_csv(f)['ID'])
neuronList_ = []
popID = []
ii = 0
for n in neuronList_ID:
    neuronid = {}
    neuronid['sampleid'] = str(n)[:6]
    neuronid['name'] = str(n)[6:] + '.swc'
    # if '210728' in neuronid['sampleid']:
    #     popID.append(ii)
    #     ii += 1
    #     continue
    neuronList_.append(neuronid)
    ii += 1
    
neuronList_ID = [i for num,i in enumerate(neuronList_ID) if num not in popID]
dirName = '../resource/spinalcord_VPL2ISO_LayerAna/'
if not os.path.exists(dirName):
    os.mkdir(dirName)    
    
pa = copy.deepcopy(pa_0)
pa.setSourceRegion(regionName=regionName,color=regionColor)
nList = pa.getNeuronList(neuronList=neuronList_,checkSwc=False,thresholdNum=thresholdLen,prop_=prop_)
neuronList=nList

# In[2] axon layer distribution
root = 'AUD'
st_level=11
pa.getTargetRegion(neuronList=neuronList,st_level=st_level,root=root,higherLevel=True)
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
fig.savefig((dirName+'clusterHeatmap_parentLegend_{:>03d}neurons_{:}.pdf').format(len(neuronList),root),format='pdf')