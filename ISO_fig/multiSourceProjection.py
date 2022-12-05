# -*- coding: utf-8 -*-
"""
Created on Thu Sep 15 13:26:39 2022

@author: pc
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
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
import json
import copy
from tqdm import tqdm
from matplotlib import cm
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
import Visual as nv
import GeometryAdapter


threshold_l = 1000 # in micron
threshold_t = 5 # terminal number
threshold_c = 0 # cell number
pa_0 = PA.ProjectionAna()
pa0 = copy.deepcopy(pa_0)
pa1 = copy.deepcopy(pa_0)
pa2 = copy.deepcopy(pa_0)

regionNameColor_s0 = pa0.setSourceRegion('SS',color=[1, 0, 1])
regionNameColor_s1 = pa1.setSourceRegion('VIS',color=[0, 1, 0])
regionNameColor_s2 = pa2.setSourceRegion('AUD',color=[1, 1, 0])

# pa3 = copy.deepcopy(pa_0)
# regionNameColor_s3 = pa3.setSourceRegion('VISa5',color=[1, 1, 0])
# neuronList3 = pa3.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=0)
# In[0]
prop_ = 'project'
neuronList0 = pa0.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=0,prop_=prop_)
neuronList1 = pa1.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=0,prop_=prop_)
neuronList2 = pa2.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=0,prop_=prop_)

# In[0-1]
dirName = '../resource/SS_VIS_AUD_projectionAna_20221128/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
    
# In[1] get target region
regionTarget0, _ = pa0.getTargetRegion(neuronList=neuronList0,st_level=8,root='root')
regionTarget1, _ = pa1.getTargetRegion(neuronList=neuronList1,st_level=8,root='root')
regionTarget2, _ = pa2.getTargetRegion(neuronList=neuronList2,st_level=8,root='root')

all_list = [regionTarget0, regionTarget1, regionTarget2]
regionIntersection = sorted(set.intersection(*map(set,all_list)))

# In[2] check terminal number
regionIntersection_ipsi_ = []
for regi in tqdm(regionIntersection[:]):
    pa2.setTargetRegion(regi)
    endP = pa2.getEndPosition(neuronList=neuronList2,side='ipsi',thresholdNum=threshold_t)
    if len(endP) <= threshold_c:
        continue
    pa1.setTargetRegion(regi)
    endP = pa1.getEndPosition(neuronList=neuronList1,side='ipsi',thresholdNum=threshold_t)
    if len(endP) <= threshold_c:
        continue
    pa0.setTargetRegion(regi)
    endP = pa0.getEndPosition(neuronList=neuronList0,side='ipsi',thresholdNum=threshold_t)
    if len(endP) <= threshold_c:
        continue
    regionIntersection_ipsi_.append(regi)
print(regionIntersection_ipsi_)

with open((dirName+'regionIntersection_ipsi_least{:0>1d}c.json').format(threshold_c+1), 'w') as f:
    json.dump(regionIntersection_ipsi_, f)
# with open((dirName+'regionIntersection_ipsi_least1c.json'), 'r') as f:
#     regionIntersection_ipsi = json.load(f)

# In[2] check terminal number
regionIntersection_contra_ = []
for regi in tqdm(regionIntersection[:]):
    pa2.setTargetRegion(regi)
    endP = pa2.getEndPosition(neuronList=neuronList2,side='contra',thresholdNum=threshold_t)
    if len(endP) <= threshold_c:
        continue
    pa1.setTargetRegion(regi)
    endP = pa1.getEndPosition(neuronList=neuronList1,side='contra',thresholdNum=threshold_t)
    if len(endP) <= threshold_c:
        continue
    pa0.setTargetRegion(regi)
    endP = pa0.getEndPosition(neuronList=neuronList0,side='contra',thresholdNum=threshold_t)
    if len(endP) <= threshold_c:
        continue
    regionIntersection_contra_.append(regi)
print(regionIntersection_contra_)

with open((dirName+'regionIntersection_contra_least{:0>1d}c.json').format(threshold_c+1), 'w') as f:
    json.dump(regionIntersection_contra_, f)
    
# In[2-1] show terminal number
endP2_ = []; endP1_ = []; endP0_ = []
for regi in ['VISa','VISrl']:
    pa2.setTargetRegion(regi)
    endP2 = pa2.getEndPosition(neuronList=neuronList2,side='ipsi',thresholdNum=threshold_t)
    if len(endP2) <= threshold_c:
        continue
    pa1.setTargetRegion(regi)
    endP1 = pa1.getEndPosition(neuronList=neuronList1,side='ipsi',thresholdNum=threshold_t)
    if len(endP1) <= threshold_c:
        continue
    pa0.setTargetRegion(regi)
    endP0 = pa0.getEndPosition(neuronList=neuronList0,side='ipsi',thresholdNum=threshold_t)
    if len(endP0) <= threshold_c:
        continue
    endP2_.extend(endP2); endP1_.extend(endP1); endP0_.extend(endP0); 

# In[2-2]
neuronvis = nv.neuronVis((800,600))
neuronvis.addRegion('VISa',[1,1,1])
neuronvis.addRegion('VISrl',[1,1,1])
ga = GeometryAdapter.GeometryAdapter()
ga.geometry.drawModel='points'
ii = 0
for points in endP2_:
    for p in points:
        ga.geometry.addPoint(p.xyz,color=regionNameColor_s2[1])
        ga.geometry.addIndex(ii)
        ii += 1
neuronvis.render.addGeometry(ga.geometry)

ga = GeometryAdapter.GeometryAdapter()
ga.geometry.drawModel='points'
ii = 0
for points in endP1_:
    for p in points:
        ga.geometry.addPoint(p.xyz,color=regionNameColor_s1[1])
        ga.geometry.addIndex(ii)
        ii += 1
neuronvis.render.addGeometry(ga.geometry)

ga = GeometryAdapter.GeometryAdapter()
ga.geometry.drawModel='points'
ii = 0
for points in endP0_:
    for p in points:
        ga.geometry.addPoint(p.xyz,color=regionNameColor_s0[1])
        ga.geometry.addIndex(ii)
        ii += 1
neuronvis.render.addGeometry(ga.geometry)
neuronvis.render.setPointSize(5)
neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
neuronvis.render.savepng(dirName+'VISa_VISrl_dorsal.png')
neuronvis.render.setLookAt(eye=(0,0,20000),center=(0,0,0),up=(-1,0,0)) # right
neuronvis.render.savepng(dirName+'VISa_VISrl_right.png')
neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
neuronvis.render.savepng(dirName+'VISa_VISrl_posterior.png')
neuronvis.render.run()  
neuronvis.render.savepng(dirName+'VISa_VISrl_manual.png')
neuronvis.render.closeWindow()    
# In[3] get arbor length data frame of all neurons in sub regions
with open((dirName+'regionIntersection_ipsi_least1c.json'), 'r') as f:
    regionIntersection_ipsi = json.load(f)

pa0.getParentbr(subbrUnique_=regionIntersection_ipsi)
df = pa0.getTargetProperty(neuronList=neuronList0+neuronList1+neuronList2, prop_='project')  

# df['Parent'] = pa0.parentbrIpsi + pa0.parentbrContra
# parent_ = df.pop('Parent')  
ndf=(np.log2(df[0:len(pa0.subbrUnique_)]/1000+1))
ndf['Parent'] = pa0.parentbr_
ndf['Region'] = pa0.regionList_
nndf = ndf.sort_values(by='Parent',ascending=False,axis = 0)
parentbr = list(nndf['Parent'].values)
subbr = list(nndf['Region'].values)
parentbrUnique = list(set(parentbr))
parentbrUnique.sort(key=parentbr.index)
nndf.pop('Parent'); nndf.pop('Region')

# In[3-1] show heatmap of df
fig = plt.figure(figsize=[8,8])
ax = plt.axes((0.2,0.1,0.6,0.88))
# color_list = ['r','w','g']
# my_cmap = LinearSegmentedColormap.from_list('RG', color_list)
# cm.register_cmap(cmap=my_cmap)
g = sns.heatmap(nndf,cmap='Spectral',vmin=0,vmax=5,center=0,\
                yticklabels=subbr,xticklabels=[],cbar=True)   
g.plot([0,len(neuronList0)],[-0.5,-0.5],lw=8,c='m')  
g.plot([len(neuronList0),len(neuronList0)+len(neuronList1)],[-0.5,-0.5],lw=8,c='g') 
g.plot([len(neuronList0)+len(neuronList1),len(neuronList0)+len(neuronList1)+len(neuronList2)],[-0.5,-0.5],lw=8,c='y') 
g.set_ylim([-1,len(pa0.subbrUnique_)])

# In[6-1] br shade
layerName = parentbrUnique
layerName_ = parentbr
fontsize = 10
ii = 0
ymin = 0
tx = ax.get_xlim()[1]*1.02
for ln in layerName[:]:
    layer = layerName_.index(ln)+layerName_.count(ln)-1+1
    ymax = layer
    ymean = (ymin + ymax) / 2   
    if fontsize>0:
        ax.text(tx, ymean, ln, fontdict={'va':'center', 'ha':'left', 'fontsize':fontsize})    
    ymin = ymax
    ii += 1
# plt.savefig(dirName+'all_axonLength_heamap_cbar.pdf',format='pdf')
# plt.savefig(dirName+regionNameColor[0]+'_terminalNum_scatter.png')
        
# In[4] get arbor length data frame of all neurons in PPC    
pa0.getTargetRegion(neuronList=neuronList0+neuronList1+neuronList2, st_level=11,root='PTLp',higherLevel=True)
df = pa0.getTargetProperty(neuronList=neuronList0+neuronList1+neuronList2, prop_=prop_)      
# In[4-1] show heatmap of df
ndf=(np.log2(df[0:len(pa0.subbrUnique_)]/1000+1))
ndf['Parent'] = pa0.parentbr_
ndf['Region'] = pa0.regionList_
nndf = ndf.sort_values(by='Parent',ascending=False,axis = 0)
parentbr = list(nndf['Parent'].values)
subbr = list(nndf['Region'].values)
parentbrUnique = list(set(parentbr))
parentbrUnique.sort(key=parentbr.index)
nndf.pop('Parent'); nndf.pop('Region')    

fig = plt.figure(figsize=[8,8])
ax = plt.axes((0.2,0.1,0.6,0.44))
g = sns.heatmap(nndf,cmap='plasma',vmin=0,vmax=4,center=2,\
                yticklabels=subbr,xticklabels=[],cbar=True)   
g.plot([0,len(neuronList0)],[-0.2,-0.2],lw=8,c='m')  
g.plot([len(neuronList0),len(neuronList0)+len(neuronList1)],[-0.2,-0.2],lw=8,c='g') 
g.plot([len(neuronList0)+len(neuronList1),len(neuronList0)+len(neuronList1)+len(neuronList2)],[-0.2,-0.2],lw=8,c='y') 
g.set_ylim([-1,len(pa0.subbrUnique_)])
g.grid(False)   

layerName = parentbrUnique
layerName_ = parentbr
fontsize = 10
ii = 0
ymin = 0
tx = ax.get_xlim()[1]*1.02
for ln in layerName[:]:
    layer = layerName_.index(ln)+layerName_.count(ln)-1+1
    ymax = layer
    ymean = (ymin + ymax) / 2   
    if fontsize>0:
        ax.text(tx, ymean, ln, fontdict={'va':'center', 'ha':'left', 'fontsize':fontsize})    
    ymin = ymax
    ii += 1
# plt.savefig(dirName+'all_axonLength_heamap_cbar_PPC.pdf',format='pdf',bbox_inches='tight')
# plt.savefig(dirName+'all_axonLength_heamap_cbar_PPC.eps',dpi=600,format='eps')
# plt.savefig(dirName+'all_axonLength_heamap_cbar_PPC.png')
    
    
    
    
    
    
    
    
    
    
    
    
    