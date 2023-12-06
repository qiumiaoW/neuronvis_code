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
import BrainRegion as BR 
br = BR.BrainRegion()
br.praseJson()
import mahotas
import pandas as pd


threshold_l = 1000 # in micron
threshold_t = 5 # terminal number
threshold_c = 0 # cell number
pa_0 = PA.ProjectionAna()
pa0 = copy.deepcopy(pa_0)
pa1 = copy.deepcopy(pa_0)
pa2 = copy.deepcopy(pa_0)

regionNameColor_s0 = pa0.setSourceRegion('SS',color=[1.0,0.5,1.0])
regionNameColor_s1 = pa1.setSourceRegion('VIS',color=[0.5,1.0,0.5])
regionNameColor_s2 = pa2.setSourceRegion('AUD',color=[0.5,0.5,1.0])

prop_ = 'project'
# pa3 = copy.deepcopy(pa_0)
# regionNameColor_s3 = pa3.setSourceRegion('PTLp',color=[1, 1, 0])
# neuronList3 = pa3.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=0)
# In[0]
neuronList0 = pa0.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=0,prop_=prop_)
neuronList1 = pa1.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=0,prop_=prop_)
neuronList2 = pa2.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=0,prop_=prop_)

# In[0-1]
dirName = '../resource/SS_VIS_AUD_projectionAna_20230707_1124/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
# with open((dirName+'neuronList.json'), 'w') as f:
#     json.dump([neuronList0,neuronList1,neuronList2], f)
with open(('../resource/SS_VIS_AUD_projectionAna_20230707/neuronList.json'), 'r') as f:
    neuronList0,neuronList1,neuronList2 = json.load(f)
# In[1] get target region
regionTarget0, _ = pa0.getTargetRegion(neuronList=neuronList0,st_level=8,root='root')
regionTarget1, _ = pa1.getTargetRegion(neuronList=neuronList1,st_level=8,root='root')
regionTarget2, _ = pa2.getTargetRegion(neuronList=neuronList2,st_level=8,root='root')

all_list = [regionTarget0, regionTarget1, regionTarget2]
regionIntersection = sorted(set.intersection(*map(set,all_list)))

# In[2] check terminal number
regionIntersection_ipsi_ = []
for regi in tqdm(regionIntersection[:]):
    for neuron in neuronList2:
        pa2.setProperty(neuron,'terminal')
        ipsi, contra = pa2.getPropertyBiRegion(regi)
        if ipsi > threshold_t:
            # print('2')
            break
    if ipsi <= threshold_t:
        continue
    for neuron in neuronList1:
        pa1.setProperty(neuron,'terminal')
        ipsi, contra = pa1.getPropertyBiRegion(regi)
        if ipsi > threshold_t:
            # print('1')
            break
    if ipsi <= threshold_t:
        continue
    for neuron in neuronList0:
        pa0.setProperty(neuron,'terminal')
        ipsi, contra = pa0.getPropertyBiRegion(regi)
        if ipsi > threshold_t:
            # print('0')
            regionIntersection_ipsi_.append(regi)
            break
    # pa2.setTargetRegion(regi)
    # endP = pa2.getEndPosition(neuronList=neuronList2,side='ipsi',thresholdNum=threshold_t)
    # if len(endP) <= threshold_c:
    #     continue
    # pa1.setTargetRegion(regi)
    # endP = pa1.getEndPosition(neuronList=neuronList1,side='ipsi',thresholdNum=threshold_t)
    # if len(endP) <= threshold_c:
    #     continue
    # pa0.setTargetRegion(regi)
    # endP = pa0.getEndPosition(neuronList=neuronList0,side='ipsi',thresholdNum=threshold_t)
    # if len(endP) <= threshold_c:
    #     continue
    # regionIntersection_ipsi_.append(regi)
# regionIntersection_ipsi_ = list(set(regionIntersection_ipsi_))
print(regionIntersection_ipsi_)

# with open((dirName+'regionIntersection_ipsi_least{:0>1d}c.json').format(threshold_c+1), 'w') as f:
#     json.dump(regionIntersection_ipsi_, f)
with open((dirName+'regionIntersection_ipsi_least1c.json'), 'r') as f:
    regionIntersection_ipsi = json.load(f)

# In[2] check terminal number
# regionIntersection_contra_ = []
# for regi in tqdm(regionIntersection[:]):
#     pa2.setTargetRegion(regi)
#     endP = pa2.getEndPosition(neuronList=neuronList2,side='contra',thresholdNum=threshold_t)
#     if len(endP) <= threshold_c:
#         continue
#     pa1.setTargetRegion(regi)
#     endP = pa1.getEndPosition(neuronList=neuronList1,side='contra',thresholdNum=threshold_t)
#     if len(endP) <= threshold_c:
#         continue
#     pa0.setTargetRegion(regi)
#     endP = pa0.getEndPosition(neuronList=neuronList0,side='contra',thresholdNum=threshold_t)
#     if len(endP) <= threshold_c:
#         continue
#     regionIntersection_contra_.append(regi)
# print(regionIntersection_contra_)

# with open((dirName+'regionIntersection_contra_least{:0>1d}c.json').format(threshold_c+1), 'w') as f:
#     json.dump(regionIntersection_contra_, f)
# # with open((dirName+'regionIntersection_contra_least1c.json'), 'r') as f:
# #     regionIntersection_contra = json.load(f)    
    
# # In[2-1] show terminal number
# endP2_ = []; endP1_ = []; endP0_ = []
# for regi in ['VISa','VISrl']:
#     pa2.setTargetRegion(regi)
#     endP2 = pa2.getEndPosition(neuronList=neuronList2,side='ipsi',thresholdNum=threshold_t)
#     if len(endP2) <= threshold_c:
#         continue
#     pa1.setTargetRegion(regi)
#     endP1 = pa1.getEndPosition(neuronList=neuronList1,side='ipsi',thresholdNum=threshold_t)
#     if len(endP1) <= threshold_c:
#         continue
#     pa0.setTargetRegion(regi)
#     endP0 = pa0.getEndPosition(neuronList=neuronList0,side='ipsi',thresholdNum=threshold_t)
#     if len(endP0) <= threshold_c:
#         continue
#     endP2_.extend(endP2); endP1_.extend(endP1); endP0_.extend(endP0); 

# # In[2-2]
# neuronvis = nv.neuronVis((800,600))
# neuronvis.addRegion('VISa',[1,1,1])
# neuronvis.addRegion('VISrl',[1,1,1])
# ga = GeometryAdapter.GeometryAdapter()
# ga.geometry.drawModel='points'
# ii = 0
# for points in endP2_:
#     for p in points:
#         ga.geometry.addPoint(p.xyz,color=regionNameColor_s2[1])
#         ga.geometry.addIndex(ii)
#         ii += 1
# neuronvis.render.addGeometry(ga.geometry)

# ga = GeometryAdapter.GeometryAdapter()
# ga.geometry.drawModel='points'
# ii = 0
# for points in endP1_:
#     for p in points:
#         ga.geometry.addPoint(p.xyz,color=regionNameColor_s1[1])
#         ga.geometry.addIndex(ii)
#         ii += 1
# neuronvis.render.addGeometry(ga.geometry)

# ga = GeometryAdapter.GeometryAdapter()
# ga.geometry.drawModel='points'
# ii = 0
# for points in endP0_:
#     for p in points:
#         ga.geometry.addPoint(p.xyz,color=regionNameColor_s0[1])
#         ga.geometry.addIndex(ii)
#         ii += 1
# neuronvis.render.addGeometry(ga.geometry)
# neuronvis.render.setPointSize(5)
# neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
# neuronvis.render.savepng(dirName+'VISa_VISrl_dorsal.png')
# neuronvis.render.setLookAt(eye=(0,0,20000),center=(0,0,0),up=(-1,0,0)) # right
# neuronvis.render.savepng(dirName+'VISa_VISrl_right.png')
# neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
# neuronvis.render.savepng(dirName+'VISa_VISrl_posterior.png')
# neuronvis.render.run()  
# neuronvis.render.savepng(dirName+'VISa_VISrl_manual.png')
# neuronvis.render.closeWindow()    
# In[3] get arbor length data frame of all neurons in sub regions
with open(('../resource/SS_VIS_AUD_projectionAna_20230707/regionIntersection_ipsi_least1c.json'), 'r') as f:
    regionIntersection_ipsi = json.load(f)

pa_ = copy.deepcopy(pa_0)
pa_.getParentbr(subbrUnique_=regionIntersection_ipsi)

ii = 0
reg = []
for r in pa_.regionList_:
    if 'SS' not in pa_.parentbr_[ii] and 'VIS' not in pa_.parentbr_[ii] and 'AUD' not in pa_.parentbr_[ii]:
        reg.append(r)    
    ii += 1
pa_ = copy.deepcopy(pa_0)
pa_.getParentbr(subbrUnique_=reg)

neuronListAll = neuronList0+neuronList1+neuronList2
df = pa_.getTargetProperty(neuronList=neuronListAll, prop_=prop_)  

# df['Parent'] = pa0.parentbrIpsi + pa0.parentbrContra
# parent_ = df.pop('Parent')  
ndf=(np.log2(df[0:len(pa_.subbrUnique_)]/1000+1))
ndf['Parent'] = pa_.parentbr_
ndf['Region'] = pa_.regionList_
nndf = ndf.sort_values(by='Parent',ascending=False,axis = 0)
parentbr = list(nndf['Parent'].values)
subbr = list(nndf['Region'].values)
parentbrUnique = list(set(parentbr))
parentbrUnique.sort(key=parentbr.index)
nndf.pop('Parent'); nndf.pop('Region')

# In[3-0] quantify
ndf_ = copy.deepcopy(nndf)
ndf_[ndf_<1] = 0 # remove < 1 mm, np.log2(1000/1000+1) = 1
num0 = len(neuronList0); num1 = len(neuronList1); num2 = len(neuronList2)
ndf_0 = ndf_.iloc[:,0:num0]
ndf_1 = ndf_.iloc[:,num0:num0+num1]
ndf_2 = ndf_.iloc[:,num0+num1:]
ndf_0['Percentage'] = 0; ndf_1['Percentage'] = 0; ndf_2['Percentage'] = 0

subRegionName0 = []
subRegion0 = br.getRegionList(regionNameColor_s0[0]) 
for sub_ in subRegion0:
    subRegionName0.append(sub_[0])
subRegionName1 = []
subRegion1 = br.getRegionList(regionNameColor_s1[0]) 
for sub_ in subRegion1:
    subRegionName1.append(sub_[0])
subRegionName2 = []
subRegion2 = br.getRegionList(regionNameColor_s2[0]) 
for sub_ in subRegion2:
    subRegionName2.append(sub_[0])
    
for regi in ndf_.index:
    rmNum0 = 0; rmNum1 = 0; rmNum2 = 0
    if regi[:-5] in subRegionName0:
        pa_.setSourceRegion(regi[:-5])
        neuronList_ = pa_.getNeuronList(neuronList=neuronList0,checkSwc=False,side='bilateral',thresholdNum=0,prop_=prop_)
        rmNum0 = len(neuronList_)    
    if regi[:-5] in subRegionName1:
        pa_.setSourceRegion(regi[:-5])
        neuronList_ = pa_.getNeuronList(neuronList=neuronList1,checkSwc=False,side='bilateral',thresholdNum=0,prop_=prop_)
        rmNum1 = len(neuronList_)        
    if regi[:-5] in subRegionName2:
        pa_.setSourceRegion(regi[:-5])
        neuronList_ = pa_.getNeuronList(neuronList=neuronList2,checkSwc=False,side='bilateral',thresholdNum=0,prop_=prop_)
        rmNum2 = len(neuronList_)
    ndf_0.loc[regi,'Percentage'] = ((ndf_0.loc[regi]>0).sum()-rmNum0)/(num0-rmNum0)
    ndf_1.loc[regi,'Percentage'] = ((ndf_1.loc[regi]>0).sum()-rmNum1)/(num1-rmNum1)
    ndf_2.loc[regi,'Percentage'] = ((ndf_2.loc[regi]>0).sum()-rmNum2)/(num2-rmNum2)
perc0 = ndf_0.pop('Percentage')
perc1 = ndf_1.pop('Percentage')
perc2 = ndf_2.pop('Percentage')

# In[3-0-2] volume of brain region
volume_ = []
for regi in [regionNameColor_s0[0],regionNameColor_s1[0],regionNameColor_s2[0]]:
    br1= br.getRegion(regi)
    br1.annotation()
    regiMask = br1.readdata.astype(np.uint8) # left mask only
    print('Region(left) mask of:',regi)
    volume_.append(regiMask.sum())
volume__ = []
for regi in subbr:
    br1= br.getRegion(regi)
    br1.annotation()
    regiMask = br1.readdata.astype(np.uint8) # left mask only
    print('Region(left) mask of:',regi)
    volume__.append(regiMask.sum())
perc0_ = perc0 #/ volume__ * volume_[0]
perc1_ = perc1 #/ volume__ * volume_[1]
perc2_ = perc2 #/ volume__ * volume_[2]

# In[3-0-1] bar graph
fig = plt.figure(figsize=(5, 10), dpi=100)
ax = fig.add_subplot(1, 1, 1)
bar_width = 0.3
ytick=np.asarray(range(len(subbr)))
ax.barh(y=ytick,width=np.asanyarray(perc0_)*100,height=bar_width,label=regionNameColor_s0[0],color=regionNameColor_s0[1])
ax.barh(y=ytick+bar_width,width=np.asanyarray(perc1_)*100,height=bar_width,label=regionNameColor_s1[0],color=regionNameColor_s1[1])
ax.barh(y=ytick+2*bar_width,width=np.asanyarray(perc2_)*100,height=bar_width,label=regionNameColor_s2[0],color=regionNameColor_s2[1])
ax.plot([5,5],[-0.5,len(subbr)+0.5],'r--',)
plt.yticks(ytick+bar_width, subbr)
plt.ylim([-0.5,len(subbr)+0.5])
plt.xlabel('Percentage of projection neurons (%)')
plt.legend()
plt.savefig(dirName+'barGraph_percentage_of_projection_neurons_removeSelf.pdf',format='pdf')

# In[3-0-3]
percAll = [perc0_, perc1_, perc2_]
ii = 0
for regi in [regionNameColor_s0[0],regionNameColor_s1[0],regionNameColor_s2[0]]:
    perc_ = np.asarray(percAll[ii]*40).astype(np.uint8)
    th_ = mahotas.thresholding.rc(perc_,ignore_zeros=True)/40
    fig = plt.figure()
    ax1 = fig.add_subplot(1, 1, 1)  
    ax1 = sns.kdeplot(data=percAll[ii],shade='fill',color='g')
    ax1.set_xlabel("Pecentage")  
    ax1.set_title('Threshold is {:.2f}% in {}'.format(th_*100,regi))
    ii += 1
    plt.savefig(dirName+'threshold of pecentage in '+regi+'.pdf',format='pdf')

# In[3-1] show heatmap of df
fig = plt.figure(figsize=[8,8])
ax = plt.axes((0.2,0.1,0.6,0.88))
# color_list = ['r','w','g']
# my_cmap = LinearSegmentedColormap.from_list('RG', color_list)
# cm.register_cmap(cmap=my_cmap)
g = sns.heatmap(nndf,cmap='plasma',\
                yticklabels=subbr,xticklabels=[],cbar=True)   
g.plot([0,len(neuronList0)],[-0.5,-0.5],lw=8,c=regionNameColor_s0[1])  
g.plot([len(neuronList0),len(neuronList0)+len(neuronList1)],[-0.5,-0.5],lw=8,c=regionNameColor_s1[1]) 
g.plot([len(neuronList0)+len(neuronList1),len(neuronList0)+len(neuronList1)+len(neuronList2)],[-0.5,-0.5],lw=8,c=regionNameColor_s2[1]) 
g.set_ylim([-1,len(pa_.subbrUnique_)])

# In[3-2] br shade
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
plt.savefig(dirName+'all_axonLength_heamap_cbar.pdf',format='pdf')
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
# In[4-1]
fig = plt.figure(figsize=[8,8])
ax = plt.axes((0.2,0.1,0.6,0.44))
g = sns.heatmap(nndf,cmap='plasma',\
                yticklabels=subbr,xticklabels=[],cbar=True)   
g.plot([0,len(neuronList0)],[-0.2,-0.2],lw=8,c=regionNameColor_s0[1])  
g.plot([len(neuronList0),len(neuronList0)+len(neuronList1)],[-0.2,-0.2],lw=8,c=regionNameColor_s1[1]) 
g.plot([len(neuronList0)+len(neuronList1),len(neuronList0)+len(neuronList1)+len(neuronList2)],[-0.2,-0.2],lw=8,c=regionNameColor_s2[1]) 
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
plt.savefig(dirName+'all_axonLength_heamap_cbar_PPC.pdf',format='pdf',bbox_inches='tight')
# plt.savefig(dirName+'all_axonLength_heamap_cbar_PPC.eps',dpi=600,format='eps')
# plt.savefig(dirName+'all_axonLength_heamap_cbar_PPC.png')
    
# In[5] quantify
regionRange = [6,12]
# regionRange = [0,6]
ndf_ = copy.deepcopy(nndf[regionRange[0]:regionRange[1]])
ndf_[ndf_<1] = 0 # remove < 1 mm, np.log2(1000/1000+1) = 1
num0 = len(neuronList0); num1 = len(neuronList1); num2 = len(neuronList2)
ndf_0 = ndf_.iloc[:,0:num0]
ndf_1 = ndf_.iloc[:,num0:num0+num1]
ndf_2 = ndf_.iloc[:,num0+num1:]
ndf_0['Num'] = 0; ndf_1['Num'] = 0; ndf_2['Num'] = 0

for regi in ndf_.index:
    ndf_0.loc[regi,'Num'] = (ndf_0.loc[regi]>0).sum()
    ndf_1.loc[regi,'Num'] = (ndf_1.loc[regi]>0).sum()
    ndf_2.loc[regi,'Num'] = (ndf_2.loc[regi]>0).sum()
num_0 = ndf_0.pop('Num')
num_1 = ndf_1.pop('Num')
num_2 = ndf_2.pop('Num')
    
# In[5-1] hist
num_0_ = num_0#/num_0.sum()
num_1_ = num_1#/num_1.sum()
num_2_ = num_2#/num_2.sum()
fig1 = plt.figure()
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.3
ytick=np.asarray(range(len(num_0.index)))
ax1.barh(y=ytick,width=np.asanyarray(num_0_),height=bar_width,label=regionNameColor_s0[0],color=regionNameColor_s0[1])
ax1.barh(y=ytick+bar_width,width=np.asanyarray(num_1_),height=bar_width,label=regionNameColor_s1[0],color=regionNameColor_s1[1])
ax1.barh(y=ytick+2*bar_width,width=np.asanyarray(num_2_),height=bar_width,label=regionNameColor_s2[0],color=regionNameColor_s2[1])
ax1.invert_yaxis()
plt.yticks(ytick+bar_width, subbr[regionRange[0]:regionRange[1]])
plt.xlabel('Number of projection neurons')
plt.legend()
if regionRange[0] == 0:
    plt.savefig(dirName+'barGraph_num_of_projection_neurons_in_VISrl.pdf',format='pdf')
else:
    plt.savefig(dirName+'barGraph_num_of_projection_neurons_in_VISa.pdf',format='pdf')
        
    
    
    