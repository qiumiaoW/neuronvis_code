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
import nrrd
import pickle


layer = [120, 400, 570, 850, 1200] # in micron, SS results employing ../neuronVis/LayerThickness.py
layerName = ['L1','L2/3','L4','L5','L6']

# In[0-0]
pa = copy.deepcopy(pa_0)
# regionNameColor = ['SS',[0,0,1]]
regionNameColor_s = pa.setSourceRegion('SS',color = [(1, 0, 1)])
regionNameColor_t = pa.setTargetRegion('RT',color = [(0, 1, 0)])
thresholdNum = 0
prop_ = 'terminal'
# In[0]
neuronList = pa.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=thresholdNum,prop_=prop_)

# In[0-1]
# dirName = '../resource/SS_2_VIS/'
dirName = '../resource/'+regionNameColor_s[0]+'_2_'+regionNameColor_t[0]+'_20221123/'
if not os.path.exists(dirName):
    os.mkdir(dirName)

# In[1] soma depth
pa.getSomaPosition()
somaD = pa.getSomaDepth()

# In[1-1]
data = pd.DataFrame(somaD, columns=['Depth'])
fig = plt.figure()
ax1 = fig.add_subplot(1, 1, 1)  
ax1 = sns.kdeplot(data=data,y='Depth',shade='fill',color='g')
ax1.set_ylabel("Depth ($\mu$m)")  
ax1.set_ylim([0,1250])
ax1.invert_yaxis()    
ax1.set_title('Somas in '+regionNameColor_s[0])

fontsize = 10
ii = 0
ymin = 0
tx1 = ax1.get_xlim()[1]*(1.05)
# tx2 = ax2.get_xlim()[1]*(1.05)
for ln in pa.layerName:
    ymax = pa.layer[ii]
    ymean = (ymin + ymax) / 2    
    if (ii % 2) == 0:
        ax1.axhspan(ymin, ymax, color='grey', alpha=0.2, linewidth=0)
        # ax2.axhspan(ymin, ymax, color='grey', alpha=0.2, linewidth=0)
    # else:
    #     ax1.axhspan(ymin, ymax, color='grey', alpha=0.1, linewidth=0)
    if fontsize>0:
        ax1.text(tx1, ymean, ln, fontdict={'va':'center', 'ha':'left', 'fontsize':fontsize})    
        # ax2.text(tx2, ymean, ln, fontdict={'va':'center', 'ha':'left', 'fontsize':fontsize})    
    ymin = ymax
    ii += 1
    
fig.savefig((dirName+regionNameColor_s[0]+'_{:0>3d}somaLayerDistribution.pdf').format(len(somaD)),format='pdf')

# In[2] terminal position
endP = pa.getEndPosition()

# In[2-1]
nrrdContext = nrrd.read('../resource/average_template_10_8bit.nrrd')
average_template = nrrdContext[0]
# nrrd.write('../resource/average_template_10_8bit_coronal.nrrd', average_template.T)
# In[8-1]
xyz = []
for points in endP:
    for p in points:
        xyz.append(list(np.asarray(p.xyz)/10))
with open(dirName+'endXYZ_'+regionNameColor_t[0]+'.pkl','wb') as f:
    pickle.dump(xyz, f)
APList = [-0.34, -0.46, -0.70, -0.94, -1.22, -1.46, -1.7,-1.94,-2.18] # in mm
# fig = plt.figure(figsize=(1.5, 3), dpi=300)
ii = 1
for AP in APList:
    x = int( (-1000*AP + 5472)/10 )
    slice_ = average_template[x,:,:]
    xyz_ = []
    for p in xyz:
        if p[0]-10 < x < p[0]+10:
            # if p[2] < 570:
            #     p[2] = 1140 - p[2]
            xyz_.append(p)
       
    fig = plt.figure()
    # ax = fig.add_subplot(4, 2, ii) 
    ax = plt.imshow(slice_,cmap='gray',vmin=0,vmax=255,zorder=0)
    if xyz_ != []:
        plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor_t[1],marker=',',zorder=1)
    plt.box(on=False)
    plt.xticks(ticks=[])
    plt.yticks(ticks=[])
    plt.title('Bregma {:.2f} mm'.format(AP),fontsize=20)
    ii += 1
    fig.savefig(dirName+'RT_slice_AP_{:.2f}_mm_2.pdf'.format(AP))
    fig.savefig(dirName+'RT_slice_AP_{:.2f}_mm_2.png'.format(AP))



