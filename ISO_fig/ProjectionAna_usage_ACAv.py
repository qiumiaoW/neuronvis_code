# -*- coding: utf-8 -*-
"""
Created on Tue Aug 23 13:55:07 2022

@author: Xie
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
from scipy.stats.stats import pearsonr
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from scipy.cluster import hierarchy
import Visual as nv
import json
import seaborn as sns
import matplotlib.pyplot as plt
import nrrd


colormap = [ [(0.7, 0, 0)], [(0, 0.7, 0)], [(0, 0, 0.7)],
    [(0.7,0.7, 0)], [(0, 0.7, 0.7)], [(0.7, 0, 0.7)], [(0.3, 0.3, 0.3)] ]
pa = PA.ProjectionAna()

# regionNameColor = ['SS',[0,0,1]]
regionNameColor_s = pa.setSourceRegion('ACA',color = [0, 1, 0])
regionNameColor_t = pa.setTargetRegion('CP',color = [1, 0, 1])
# In[0]
# AP2x[-1000*float(p['B'])+5472], DV2y[1000*float(p['D'])], ML2z[float(p['L'])*1000+5700]
lim = [[-1000*float(1.4)+5472,0,0],[-1000*float(1.0)+5472,8000,11400]] # [[0,0,0],[13200,8000,11400]]
neuronList = pa.getNeuronList(prop_='project',checkSwc=False,side='bilateral',thresholdNum=0,somaLim=lim)
# neuronList1 = pa.getNeuronList(prop_='terminal',checkSwc=False,side='onlybilateral',thresholdNum=0,somaLim=lim)
# neuronList2 = pa.getNeuronList(neuronList=neuronList,checkSwc=False,side='onlyipsi',thresholdNum=0,somaLim=lim)
# neuronList3 = pa.getNeuronList(prop_='terminal',checkSwc=False,side='onlycontra',thresholdNum=0,somaLim=lim)
regionNameColor_t = pa.setTargetRegion('ACA',color = [1, 0, 1])
neuronList4 = pa.getNeuronList(neuronList=neuronList,prop_='project',checkSwc=False,side='contra',thresholdNum=0,somaLim=lim)
# regionNameColor_t = pa.setTargetRegion('ACAd',color = [1, 0, 1])
# neuronList2 = pa.getNeuronList(neuronList=neuronList,checkSwc=False,side='contra',thresholdNum=0,somaLim=lim)
regionNameColor_t = pa.setTargetRegion('CP',color = [1, 0, 1])
neuronList4_1 = pa.getNeuronList(neuronList=neuronList4,prop_='project',checkSwc=False,side='onlybilateral',thresholdNum=0,somaLim=lim)
neuronList4_2 = pa.getNeuronList(neuronList=neuronList4,prop_='project',checkSwc=False,side='onlyipsi',thresholdNum=0,somaLim=lim)
neuronList4_3 = pa.getNeuronList(neuronList=neuronList4,prop_='project',checkSwc=False,side='onlycontra',thresholdNum=0,somaLim=lim)

# In[0-1]
# dirName = '../resource/ACAv_2_contraACAv/'
dirName = '../resource/'+regionNameColor_s[0]+'_2_'+regionNameColor_t[0]+'/'
if not os.path.exists(dirName):
    os.mkdir(dirName)

# In[1] get property data frame
rootBR = 'STRd'
subBr, parentBr = pa.getTargetRegion(st_level=8,root=rootBR)  
df = pa.getTargetProperty(prop_='project')
ndf = df.loc[:,~(df==0).all(axis=0)]
ndf = (np.log2(ndf+1))
neuronIDList = list(ndf)
# In[2] heat map
lut1 = dict(zip(pa.parent_.unique(), sns.color_palette("tab10",len(parentBr))*2))
c_parent = pa.parent_.map(lut1)
g = sns.clustermap(ndf, fmt="d", metric='euclidean', method='ward', cmap='plasma',
                   xticklabels=False, yticklabels=True, row_cluster=False, 
                   col_cluster=True, row_colors=c_parent)
species = pd.Series(data = c_parent)
lut = dict(zip(pd.Series(parentBr).unique(), species.unique()))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Parent',
           bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
fig = g.fig
# g.figure.savefig((dirName+'AxonLength_in_{:d}neurons_parentLegend_'+rootBR+'.png').format(len(neuronIDList)))
# g.figure.savefig((dirName+'AxonLength_in_{:d}neurons_parentLegend_'+rootBR+'.pdf').format(len(neuronIDList)),format='pdf')

# In[3] get depth    
somaPoint, somaRegion = pa.getSomaPosition(neuronList4)
endP_STR= pa.getEndPosition(regionName='CP',neuronList=neuronList4_3)
endP_ACAd= pa.getEndPosition(regionName='ACA',neuronList=neuronList4_3)
# endP= pa.getEndPosition(regionName='root',neuronList=neuronList)
somaPoint1,_ = pa.getSomaPosition(neuronList4_1)
somaPoint2,_ = pa.getSomaPosition(neuronList4_2)
somaPoint3,_ = pa.getSomaPosition(neuronList4_3)
# In[4]
nrrdContext = nrrd.read('../resource/average_template_10_8bit.nrrd')
average_template = nrrdContext[0]
# In[4-2]
xyz1 = []
for p in somaPoint1:
    xyz1.append(list(np.asarray(p.xyz)/10))
xyz2 = []
for p in somaPoint2:
    xyz2.append(list(np.asarray(p.xyz)/10))
xyz3 = []
for p in somaPoint3:
    xyz3.append(list(np.asarray(p.xyz)/10))
        
APList = [1.4,1.2,1.0] # in mm
ii = 1
for AP in APList:
    x = int( (-1000*AP + 5472)/10 )
    slice_ = average_template[x,:,:]
    xyz1_ = []
    for p in xyz1:
        if p[0]-10 < x < p[0]+10:
            if p[2] < 570: 
                p[2] = 1140 - p[2] # mirror to right
            xyz1_.append(p)
    xyz2_ = []
    for p in xyz2:
        if p[0]-10 < x < p[0]+10:
            if p[2] < 570: 
                p[2] = 1140 - p[2] # mirror to right
            xyz2_.append(p)
    xyz3_ = []
    for p in xyz3:
        if p[0]-10 < x < p[0]+10:
            if p[2] < 570: 
                p[2] = 1140 - p[2] # mirror to right
            xyz3_.append(p)
       
    fig = plt.figure()
    # ax = fig.add_subplot(4, 2, ii) 
    ax = plt.imshow(slice_,cmap='gray',vmin=0,vmax=255,zorder=0)
    if xyz1_ != []:
        plt.scatter(np.asarray(xyz1_)[:,2],np.asarray(xyz1_)[:,1],s=2,c=[(0.7,0,0)],marker=',',zorder=1)
    if xyz2_ != []:
        plt.scatter(np.asarray(xyz2_)[:,2],np.asarray(xyz2_)[:,1],s=2,c=[(0,0.7,0)],marker=',',zorder=2)
    if xyz3_ != []:
        plt.scatter(np.asarray(xyz3_)[:,2],np.asarray(xyz3_)[:,1],s=2,c=[(0,0,0.7)],marker=',',zorder=3)       

    plt.box(on=False)
    plt.xticks(ticks=[])
    plt.yticks(ticks=[])
    plt.title('Bregma {:.2f} mm'.format(AP),fontsize=20)
    ii += 1
    # fig.savefig(dirName+'slice_AP_{:.2f}_mm.pdf'.format(AP),format='pdf')
    fig.savefig(dirName+'slice_AP_{:.2f}_mm_1.png'.format(AP))
# In[4-1]
xyz = []
for points in endP_STR:
    for p in points:
        xyz.append(list(np.asarray(p.xyz)/10))
xyz1 = []
for points in endP_ACAd:
    for p in points:
        xyz1.append(list(np.asarray(p.xyz)/10))
# xyz = []
# for points in endP:
#     for p in points:
#         xyz.append(list(np.asarray(p.xyz)/10))
xyz2 = []
for p in somaPoint3:
    xyz2.append(list(np.asarray(p.xyz)/10))
# with open(dirName+'endXYZ_'+regionNameColor[0]+'.pkl','wb') as f:
#     pickle.dump(xyz, f)
APList = [1.94, 1.54,1.34, 1.18, 0.98, 0.62, 0.14, -0.22, -0.58, -0.94] # in mm
# APList = np.asarray(range(-15,8))*0.5# in mm
# fig = plt.figure(figsize=(1.5, 3), dpi=300)
ii = 1
for AP in APList[:]:
    x = int( (-1000*AP + 5472)/10 )
    slice_ = average_template[x,:,:]
    xyz_ = []
    for p in xyz:
        if p[0]-10 < x < p[0]+10:
            xyz_.append(p)
    xyz1_ = []
    for p in xyz1:
        if p[0]-10 < x < p[0]+10:
            xyz1_.append(p)
    xyz2_ = []
    for p in xyz2:
        if p[0]-10 < x < p[0]+10:
            if p[2] < 570: 
                p[2] = 1140 - p[2] # mirror to right
            xyz2_.append(p)
       
    fig = plt.figure()
    # ax = fig.add_subplot(4, 2, ii) 
    ax = plt.imshow(slice_,cmap='gray',vmin=0,vmax=255,zorder=0)
    if xyz_ != []:
        plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=[(1,0,1)],marker=',',zorder=1)
    if xyz1_ != []:
        plt.scatter(np.asarray(xyz1_)[:,2],np.asarray(xyz1_)[:,1],s=2,c=[(1,0,1)],marker=',',zorder=2)
    if xyz2_ != []:
        plt.scatter(np.asarray(xyz2_)[:,2],np.asarray(xyz2_)[:,1],s=2,c=[(1,1,1)],marker=',',zorder=3)       

    plt.box(on=False)
    plt.xticks(ticks=[])
    plt.yticks(ticks=[])
    plt.title('Bregma {:.2f} mm'.format(AP),fontsize=20)
    ii += 1
    # fig.savefig(dirName+'slice_AP_{:.2f}_mm_2.pdf'.format(AP),format='pdf')
    fig.savefig(dirName+'slice_AP_{:.2f}_mm_2.png'.format(AP))

# In[5]
tag = 2
pa.getParentbr(['CP','ACA','grey'])
df = pa.getTargetProperty(neuronList=neuronList4_3,prop_='project')
ndf = df.loc[:,~(df==0).all(axis=0)]
ndf = (np.log2(ndf+1))
# total_ = ndf.T['grey-ipsi']+ndf.T['grey-contra']
total_ = ndf.T['ACA-contra']+ndf.T['CP-ipsi']+ndf.T['CP-contra']
neuronIDList = list(ndf)
# nndf = ndf.drop('ACA-ipsi', axis=0)

# In[5-1]
# fig = plt.figure()
# ax = plt.axes(projection='3d')
ax.scatter3D(ndf.T['ACA-contra'],ndf.T['CP-ipsi'],ndf.T['CP-contra'],c=colormap[tag])
ax.set_xlabel('ACA-contra')
ax.set_ylabel('CP-ipsi')
ax.set_zlabel('CP-contra')

# In[6]
neuronvis = nv.neuronVis((800,600))
# In[6-2]
tag = 0
neuronList_ = neuronList4_1
neuronvis.addNeuronByList(neuronList_,mirrorToRight=True,color=colormap[tag],somaColor=[(0,0.7,0.7)])            
neuronvis.addRegion('ACA',[(0,0,0)])
neuronvis.addRegion('CP',[(0,0,0)])
neuronvis.render.setLineWidth(1)
neuronvis.render.setBackgroundColor([1,1,1])
neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
neuronvis.render.savepng((dirName+'cluster_{:0>3d}_num{:0>3d}_dorsal.png').format(tag,len(neuronList_)))
neuronvis.render.setLookAt(eye=(0,0,-20000),center=(0,0,0),up=(-1,0,0)) # left
neuronvis.render.savepng((dirName+'cluster_{:0>3d}_num{:0>3d}_left.png').format(tag,len(neuronList_)))
neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
neuronvis.render.savepng((dirName+'cluster_{:0>3d}_num{:0>3d}_posterior.png').format(tag,len(neuronList_)))
neuronvis.clear() 

# neuronvis.render.closeWindow()

# In[7]
thres_length = 0
prop_ = 'project'
subbrUnique,parentbrUnique = pa.getTargetRegion(neuronList=neuronList4,st_level=8,root='root',higherLevel=False)
df = pa.getTargetProperty(neuronList=neuronList4, prop_=prop_)  
parent_ = pa.parent_
parent__ = parent_.loc[~(df<=thres_length).all(axis=1)]
ndf = df.loc[~(df<=thres_length).all(axis=1),:]
# ndf = (np.log2(ndf+1))
neuronIDList = list(ndf)

mdf = pd.DataFrame()
mdf['mean'] = np.nanmean(df,axis=1)
mdf['sem'] = np.nanstd(np.asarray(df),axis=1)/((len(neuronList4))**0.5)
mdf_ipsi = mdf.iloc[:int(df.shape[0]/2),:]
mdf_contra = mdf.iloc[int(df.shape[0]/2):,:]

nmdf_ipsi = mdf_ipsi.sort_values(by='mean',axis=0,ascending=False)
nmdf_contra = mdf_contra.sort_values(by='mean',axis=0,ascending=False)
# In[7-1]
g = sns.clustermap(ndf, fmt="d", metric='euclidean', method='ward', cmap='plasma',
                   xticklabels=False, yticklabels=True, row_cluster=False, col_cluster=True)
fig = g.fig
fig.savefig(dirName+'cluster_heatmap.pdf',format='pdf')

# In[7-2]
brNum = 10
fig, ax = plt.subplots()
ax.barh(y=range(brNum),width=nmdf_contra['mean'][:brNum],xerr=nmdf_contra['sem'][:brNum],
        tick_label=nmdf_contra.index[:brNum],align='center',ecolor='black',capsize=5)
ax.set_xlabel('Axon length ($\mu$m)')
plt.tight_layout()
plt.savefig(dirName+'barPlot_axonLength_contra.pdf',format='pdf')
plt.savefig(dirName+'barPlot_axonLength_contra.png')

fig, ax = plt.subplots()
ax.barh(y=range(brNum),width=nmdf_ipsi['mean'][:brNum],xerr=nmdf_ipsi['sem'][:brNum],
        tick_label=nmdf_ipsi.index[:brNum],align='center',ecolor='black',capsize=5)
ax.set_xlabel('Axon length ($\mu$m)')
plt.tight_layout()
plt.savefig(dirName+'barPlot_axonLength_ipsi.pdf',format='pdf')
plt.savefig(dirName+'barPlot_axonLength_ipsi.png')
