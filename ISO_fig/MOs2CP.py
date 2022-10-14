# -*- coding: utf-8 -*-
"""
Created on Fri Oct 14 15:50:02 2022

@author: trxie
"""

import sys,os,inspect
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")
import ProjectionAna as PA
import numpy as np
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
import seaborn as sns



pa = PA.ProjectionAna()

regionNameColor_s = pa.setSourceRegion('MOs',color = [0, 1, 0])
regionNameColor_t = pa.setTargetRegion('CP',color = [1, 0, 1])
prop_='project'
thres_length = 0

dirName = '../resource/'+regionNameColor_s[0]+'_2_'+regionNameColor_t[0]+'/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
    
# In[0]
# AP2x[-1000*float(p['B'])+5472], DV2y[1000*float(p['D'])], ML2z[float(p['L'])*1000+5700]
B1 = 1.7; B2 = 1.0; L1 = -1.2; L2 = 1.2; # in mm, from bregma
x1 = (-1000*float(B1)+5472) # in um
x2 = (-1000*float(B2)+5472)
z1 = (float(L1)*1000+5700)
z2 = (float(L2)*1000+5700)
lim = [[x1,0,z1],[x2,8000,z2]] # [[0,0,0],[13200,8000,11400]]
neuronList = pa.getNeuronList(prop_=prop_,checkSwc=False,side='ipsi',thresholdNum=0,somaLim=lim)

# In[1]
subbrUnique,parentbrUnique = pa.getTargetRegion(neuronList=neuronList,st_level=6,root='root',higherLevel=False)
df = pa.getTargetProperty(neuronList=neuronList, prop_=prop_)  

# In[1-1]
parent_ = pa.parent_
parent__ = parent_.loc[~(df<=thres_length).all(axis=1)]
ndf = df.loc[~(df<=thres_length).all(axis=1),:]
ndf = (np.log2(ndf+1))
neuronIDList = list(ndf)

# In[7-1]
g = sns.clustermap(ndf, fmt="d", metric='euclidean', method='ward', cmap='plasma',
                   xticklabels=False, yticklabels=True, row_cluster=False, col_cluster=True)
fig = g.fig
fig.savefig(dirName+'cluster_heatmap.pdf',format='pdf')
fig.savefig(dirName+'cluster_heatmap.png')