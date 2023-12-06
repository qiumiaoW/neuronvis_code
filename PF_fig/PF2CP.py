# -*- coding: utf-8 -*-
"""
Created on Fri Jun 16 13:49:16 2023

@author: pc
"""
import sys,os,inspect,copy
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")
from tqdm import tqdm
import IONData
iondata = IONData.IONData()
import RenderEdges
re = RenderEdges.RenderEdges()
import ProjectionAna as PA
pa_0 = PA.ProjectionAna()
import Visual as nv
from tqdm import tqdm
import numpy as np
import nrrd
import BrainRegion as BR 
br = BR.BrainRegion()
br.praseJson()
import cv2
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
import NeuronListID as NLID
nlID = NLID.NeuronListID()
import scipy
from matplotlib_venn import venn3
from matplotlib_venn import venn2
import venn
from scipy.cluster import hierarchy
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch


# In[0]
nL__ = []
nL_ID = []
fn = ['../PF_fig/neuronlist_wt.txt','../PF_fig/neuronlist_cre.txt']
for fn_ in fn:
    with open(fn_, "r") as f:
        for line in f.readlines():
            line = line.strip('\n')
            neuronid = {}
            neuronid['sampleid'] = line[:6]
            neuronid['name'] = line[6:]
            nL__.append(neuronid)
            nL_ID.append(line)
# In[1]
pa = copy.deepcopy(pa_0)
region01 = 'MOs'
region0 = 'PF'
region1 = 'CP'
region2 = 'ACA'
region3 = 'MOs'
region4 = 'STN'
region5 = 'ACB' # NAc
region6 = 'MOp'
region7 = 'SS'
region8 = 'GPe'
region9 = 'SCm'
region10 = 'SNr'
regionNameColor_s = pa.setSourceRegion(region0,[(1,0,1)])
nL_0 = pa.getNeuronList()

# In[1-1] load template
nrrdContext = nrrd.read('../resource/average_template_10_8bit.nrrd')
average_template = nrrdContext[0]

# In[1-1]
for region_ in [region1,region8,region4,region5,region9,region10][0:1]:
    regionNameColor_t1 = pa.setTargetRegion(region_,[(0,1,0)])
    nL_4 = pa.getNeuronList(neuronList=nL_0)
    regionNameColor_t2 = pa.setTargetRegion(region5,[(0,0,1)])
    nL_5 = pa.getNeuronList(neuronList=nL_4,prop_='terminal')
    
    dirName = '../resource/PF2CP_20230630/'
    if not os.path.exists(dirName):
        os.mkdir(dirName)
    dirName = '../resource/PF2CP_20230630/'+regionNameColor_t2[0]+'/'
    if not os.path.exists(dirName):
        os.mkdir(dirName)
    # dirName = '../resource/PF_20231007/'
    # if not os.path.exists(dirName):
    #     os.mkdir(dirName)
    # dirName = '../resource/PF_20231007/'+regionNameColor_t1[0]+'/'
    # if not os.path.exists(dirName):
    #     os.mkdir(dirName)
    # In[2]    
    neuronvis = nv.neuronVis((800,600),renderModel=0)
    neuronvis.addRegion(region0,[0,0,0])
    neuronvis.addRegion(region1,[0,0,0])
    neuronvis.addRegion(region4,[0,0,0])
    neuronvis.render.setBackgroundColor([1,1,1])
    neuron={'sampleid':'221624','name':'046.swc'}
    neuronvis.addNeuronByID(neuron['sampleid'], neuron['name'],color=[0,0,0.7],axonColor=[1, 0, 1],mirrorToRight=True,dendriteHide=True,axonHide=False)
    neuronvis.render.setClip(enable=True,clipplane=[0,0,1,-5700.0])
    pngName = '{}_{}'.format(neuron['sampleid'],neuron['name'][:3])
    re.save3View(dirName,pngName,dist=20000,neuronvis=neuronvis)
    neuronvis.render.run()
    neuronvis.render.savepng(dirName+pngName+'_manual.png')
    neuronvis.render.closeWindow()
    
    # nL_ = nL_5
    # neuronvis = nv.neuronVis((1200,900),renderModel=0)
    # neuronvis.addRegion(region1,[0,0,0])
    # neuronvis.addRegion(region2,[0,0,0])
    # neuronvis.addRegion(region3,[0,0,0])
    # neuronvis.render.setBackgroundColor([1,1,1])
    
    # re.regionName = region2
    # re.regionColor = [0,0,1]
    # re.getRegionMask()
    # for neuron in tqdm(nL_):
    #     tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    #     edges = re.tree2edges(tree)
    #     if edges:   
    #         re.buildTree(edges,somaHide=True)
    #         neuronvis = re.renderTree(lineWidth=2,color=[0.7,0,0.7],somaColor=[1,1,1],
    #                                     backgroundColor=[1,1,1],clearRoot=False,neuronvis=neuronvis,clip=[0,0,1,-5700.0])
    # re.regionName = region3
    # re.regionColor = [0,0,1]
    # re.getRegionMask()
    # for neuron in tqdm(nL_):
    #     tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    #     edges = re.tree2edges(tree)
    #     if edges:   
    #         re.buildTree(edges,somaHide=True)
    #         neuronvis = re.renderTree(lineWidth=2,color=[0,0.7,0],somaColor=[1,1,1],
    #                                     backgroundColor=[1,1,1],clearRoot=False,neuronvis=neuronvis,clip=[0,0,1,-5700.0])
    #     neuronvis.addNeuronByID(neuron['sampleid'], neuron['name'],color=[0,0,0.7],axonColor=[1, 0.8, 1],mirrorToRight=True,dendriteHide=True,axonHide=True)
    # pngName = '{:>03d}neurons_1'.format(len(nL_))
    # re.save3View(dirName,pngName,dist=20000,neuronvis=neuronvis)
    # neuronvis.render.run()
    # neuronvis.render.savepng(dirName+pngName+'_manual.png')
    # neuronvis.render.closeWindow()
    
    # In[3]
    somaP,_ = pa.getSomaPosition()
    endP1 = pa.getEndPosition(regionName=regionNameColor_t1[0])
    endP2 = pa.getEndPosition(regionName=regionNameColor_t2[0])
    if len(endP2) != len(endP1):
        endP1 = pa.getEndPosition(regionName=regionNameColor_t1[0])
    somaP = pa.somaPosition
    xyzSoma = []
    xyzEnd1 = []
    xyzEnd2 = []
    ii = 0
    for p in somaP:
        mirror = False
        pXYZ = list(np.asarray(p.xyz)/10)
        if pXYZ[2] > 570:
            mirror = True
            pXYZ[2] = 1140 - pXYZ[2] # mirror to left
        xyzSoma.append(pXYZ)
        
        points = endP1[ii]
        for p in points:
            pXYZ = list(np.asarray(p.xyz)/10)
            pXYZ[2] = 1140 - pXYZ[2] # mirror
            xyzEnd1.append(pXYZ)
            
        points = endP2[ii]
        for p in points:
            pXYZ = list(np.asarray(p.xyz)/10)
            pXYZ[2] = 1140 - pXYZ[2] # mirror
            xyzEnd2.append(pXYZ)
        ii += 1
        
    # xyzEnd1 = []
    # for points in endP1:
    #     for p in points:
    #         xyzEnd1.append(list(np.asarray(p.xyz)/10))
    # xyzEnd2 = []
    # for points in endP2:
    #     for p in points:
    #         xyzEnd2.append(list(np.asarray(p.xyz)/10))
        
    # # In[1-2] load mask of brain region 
    # xyz = xyzSoma
    # regionNameColor = regionNameColor_s
    APList = np.asarray(range(-30,44,2))/10 # in mm
    # xyz = xyzEnd
    # regionNameColor = regionNameColor_t
    # APList = np.asarray(range(-30,10,2))/10 # in mm
    regiMask_all = []
    for regi in [regionNameColor_s[0],regionNameColor_t1[0],regionNameColor_t2[0]]:#[regionNameColor_s[0],regionNameColor_t1[0],regionNameColor_t2[0]]:
        br1= br.getRegion(regi)
        br1.annotation()
        regiMask = br1.readdata.astype(np.uint8) # left mask only
        print('Region(left) mask of:',regi)
        regiMask_all.append(regiMask)
    
    # # In[1-3] find edge of brain region 
    for AP in APList:
        # y = int(1000*float(1.2)/10)
        x = int( (-1000*AP + 5472)/10 )
        slice_ = average_template[x,:,:]
        tag = True
        fig = plt.figure()
        ax = plt.imshow(slice_,cmap='gray',vmin=0,vmax=255,zorder=0)
        for regiMask in regiMask_all:
            regiMask_ = regiMask[x,:,:]
            # regiMask_ = regiMask.sum(1).astype(np.uint8)
            regiMask_[regiMask_>0] = 255
            kernel = np.ones((2,2),np.uint8)
            regiMask_ = cv2.morphologyEx(regiMask_,cv2.MORPH_CLOSE,kernel)
            regiEdge_ = cv2.Canny(regiMask_,0,255)
            cv2.imshow('raw', regiMask_)
            cv2.imshow('Canny', regiEdge_)
            edgeP = []
            for ii in range(regiEdge_.shape[0]):
                for jj in range(regiEdge_.shape[1]):
                    if regiEdge_[ii,jj] == 255:
                        edgeP.append([ii,jj])
            edgeP = np.asarray(edgeP)
            # # In[1-4] show template and edge
            if edgeP != []:
                tag = False
                plt.scatter(edgeP[:,1],edgeP[:,0],s=0.01,c=[(1,1,1)],zorder=2)
        # if tag:
        #     continue
        tag = True
        xyz_ = []
        for p in xyzSoma:
            if p[0]-10 < x < p[0]+10:
                # if p[2] > 570:
                #     p[2] = 1140 - p[2] # mirror to left
                xyz_.append(p)
        if xyz_ != []:
            plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor_s[1],marker=',',zorder=1)
            tag = False
            
        xyz_ = []
        for p in xyzEnd1:
            if p[0]-10 < x < p[0]+10:
                # if p[2] > 570:
                    # p[2] = 1140 - p[2] # mirror to left
                xyz_.append(p)
        if xyz_ != []:
            plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor_t1[1],marker=',',zorder=1)
            tag = False
            
        xyz_ = []
        for p in xyzEnd2:
            if p[0]-10 < x < p[0]+10:
                # if p[2] > 570:
                    # p[2] = 1140 - p[2] # mirror to left
                xyz_.append(p)
        if xyz_ != []:
            plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor_t2[1],marker=',',zorder=1)
            tag = False
            
        if tag:
            continue
        plt.box(on=False)
        plt.xticks(ticks=[])
        plt.yticks(ticks=[])
        plt.title('Bregma {:.2f} mm'.format(AP),fontsize=20)
        fig.savefig(dirName+'slice_AP_{:.2f}_mm_{:}_neurons.pdf'.format(AP,len(xyzSoma)))
        fig.savefig(dirName+'slice_AP_{:.2f}_mm_{:}_neurons.png'.format(AP,len(xyzSoma)))
    plt.close('all')

# In[4-0]
dirName = '../resource/PF_20231008/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
    
# In[4] venn diagram
prop = 'terminal'
regionNameColor_t8 = pa.setTargetRegion(region8,[1,0,1])
nL_GPe = pa.getNeuronList(neuronList=nL_0,prop_=prop)
regionNameColor_t5 = pa.setTargetRegion(region5,[0,1,1])
nL_NAc = pa.getNeuronList(neuronList=nL_0,prop_=prop)
regionNameColor_t4 = pa.setTargetRegion(region4,[0,1,0])
nL_STN = pa.getNeuronList(neuronList=nL_0,prop_=prop)
regionNameColor_t1 = pa.setTargetRegion(region1,[1,1,0])
nL_CP = pa.getNeuronList(neuronList=nL_0,prop_=prop)
regionNameColor_t10 = pa.setTargetRegion(region10,[0,0,1])
nL_SNr = pa.getNeuronList(neuronList=nL_0,prop_=prop)

# In[4-1]
fig1 = plt.figure(figsize=(4,3))
v = venn3( [set(nlID.list2ID(nL_GPe)), set(nlID.list2ID(nL_NAc)), set(nlID.list2ID(nL_STN))],
          set_labels = ('PF to {}'.format(regionNameColor_t8[0]), 
        'PF to {}'.format(regionNameColor_t5[0]),'PF to {}'.format(regionNameColor_t4[0])),
          set_colors=(regionNameColor_t8[1],regionNameColor_t5[1],regionNameColor_t4[1]),alpha=0.5)
# plt.title('p = {:.3f} (Fisher exact test)'.format(p0))
# plt.savefig(dirName+'venn_projection_percentage_from_{}_to_{}.pdf'.format(regionNameColor_s[0],regionNameColor_t1[0]),format='pdf')
plt.savefig(dirName+'venn_projection_percentage_{}2{}_vs_{}_vs_{}.pdf'.format(regionNameColor_s[0],regionNameColor_t8[0],regionNameColor_t5[0],regionNameColor_t4[0]),format='pdf')
# In[4-1]
fig1 = plt.figure(figsize=(4,3))
v = venn3( [set(nlID.list2ID(nL_CP)), set(nlID.list2ID(nL_NAc)), set(nlID.list2ID(nL_STN))],
          set_labels = ('PF to {}'.format(regionNameColor_t1[0]), 
        'PF to {}'.format(regionNameColor_t5[0]),'PF to {}'.format(regionNameColor_t4[0])),
          set_colors=(regionNameColor_t1[1],regionNameColor_t5[1],regionNameColor_t4[1]),alpha=0.5)
# plt.title('p = {:.3f} (Fisher exact test)'.format(p0))
# plt.savefig(dirName+'venn_projection_percentage_from_{}_to_{}.pdf'.format(regionNameColor_s[0],regionNameColor_t1[0]),format='pdf')
plt.savefig(dirName+'venn_projection_percentage_{}2{}_vs_{}_vs_{}.pdf'.format(regionNameColor_s[0],regionNameColor_t1[0],regionNameColor_t5[0],regionNameColor_t4[0]),format='pdf')
# In[4-1]
fig1 = plt.figure(figsize=(4,3))
v = venn3( [set(nlID.list2ID(nL_SNr)), set(nlID.list2ID(nL_NAc)), set(nlID.list2ID(nL_STN))],
          set_labels = ('PF to {}'.format(regionNameColor_t10[0]), 
        'PF to {}'.format(regionNameColor_t5[0]),'PF to {}'.format(regionNameColor_t4[0])),
          set_colors=(regionNameColor_t10[1],regionNameColor_t5[1],regionNameColor_t4[1]),alpha=0.5)
# plt.title('p = {:.3f} (Fisher exact test)'.format(p0))
# plt.savefig(dirName+'venn_projection_percentage_from_{}_to_{}.pdf'.format(regionNameColor_s[0],regionNameColor_t1[0]),format='pdf')
plt.savefig(dirName+'venn_projection_percentage_{}2{}_vs_{}_vs_{}.pdf'.format(regionNameColor_s[0],regionNameColor_t10[0],regionNameColor_t5[0],regionNameColor_t4[0]),format='pdf')
# In[4-1]
fig1 = plt.figure(figsize=(4,3))
v = venn3( [set(nlID.list2ID(nL_SNr)), set(nlID.list2ID(nL_GPe)), set(nlID.list2ID(nL_CP))],
          set_labels = ('PF to {}'.format(regionNameColor_t10[0]), 
        'PF to {}'.format(regionNameColor_t8[0]),'PF to {}'.format(regionNameColor_t1[0])),
          set_colors=(regionNameColor_t10[1],regionNameColor_t8[1],regionNameColor_t1[1]),alpha=0.5)
# plt.title('p = {:.3f} (Fisher exact test)'.format(p0))
# plt.savefig(dirName+'venn_projection_percentage_from_{}_to_{}.pdf'.format(regionNameColor_s[0],regionNameColor_t1[0]),format='pdf')
plt.savefig(dirName+'venn_projection_percentage_{}2{}_vs_{}_vs_{}.pdf'.format(regionNameColor_s[0],regionNameColor_t10[0],regionNameColor_t8[0],regionNameColor_t1[0]),format='pdf')
# In[4-1]
fig1 = plt.figure(figsize=(4,3))
v = venn2( [set(nlID.list2ID(nL_NAc)), set(nlID.list2ID(nL_STN))],
          set_labels = ('PF to {}'.format(regionNameColor_t5[0]),'PF to {}'.format(regionNameColor_t4[0])),
          set_colors=(regionNameColor_t5[1],regionNameColor_t4[1]),alpha=0.5)
# plt.title('p = {:.3f} (Fisher exact test)'.format(p0))
# plt.savefig(dirName+'venn_projection_percentage_from_{}_to_{}.pdf'.format(regionNameColor_s[0],regionNameColor_t1[0]),format='pdf')
plt.savefig(dirName+'venn_projection_percentage_{}2{}_vs_{}.pdf'.format(regionNameColor_s[0],regionNameColor_t5[0],regionNameColor_t4[0]),format='pdf')
# In[4-1]
fig1 = plt.figure(figsize=(4,3))
v = venn2( [set(nlID.list2ID(nL_STN)), set(nlID.list2ID(nL_GPe))],
          set_labels = ('PF to {}'.format(regionNameColor_t4[0]),'PF to {}'.format(regionNameColor_t8[0])),
          set_colors=(regionNameColor_t4[1],regionNameColor_t8[1]),alpha=0.5)
plt.savefig(dirName+'venn_projection_percentage_{}2{}_vs_{}.pdf'.format(regionNameColor_s[0],regionNameColor_t4[0],regionNameColor_t8[0]),format='pdf')

# In[4-2]
alpha = 0.5
labels = venn.get_labels( [set(nlID.list2ID(nL_NAc)),set(nlID.list2ID(nL_STN)),
                           set(nlID.list2ID(nL_GPe)),set(nlID.list2ID(nL_CP))],fill=['number','percent'])
c5 = copy.deepcopy(regionNameColor_t5[1])
c5.append(alpha)
c4 = copy.deepcopy(regionNameColor_t4[1])
c4.append(alpha)
c8 = copy.deepcopy(regionNameColor_t8[1])
c8.append(alpha)
c1 = copy.deepcopy(regionNameColor_t1[1])
c1.append(alpha)
mycolor = [c5,c4,c8,c1]
namelist = [regionNameColor_t5[0],regionNameColor_t4[0],regionNameColor_t8[0],regionNameColor_t1[0]]
# In[4-3]
fig, ax = venn.venn4( labels,names=namelist,colors=mycolor )
plt.savefig(dirName+'venn_projection_percentage_{}2{}_vs_{}_vs_{}_vs_{}.pdf'.format(regionNameColor_s[0],
            regionNameColor_t5[0],regionNameColor_t4[0],regionNameColor_t8[0],regionNameColor_t1[0]),format='pdf')

labels = venn.get_labels( [set(nlID.list2ID(nL_NAc)),set(nlID.list2ID(nL_STN))],fill=['number','percent'])
fig, ax = venn.venn2( labels,names=namelist[:2],colors=mycolor[:2] )
plt.savefig(dirName+'venn_projection_percentage_{}2{}_vs_{}.pdf'.format(regionNameColor_s[0],regionNameColor_t5[0],regionNameColor_t4[0]),format='pdf')
# In[4-4]
labels = venn.get_labels( [set(nlID.list2ID(nL_STN)),set(nlID.list2ID(nL_GPe))],fill=['number','percent'])
fig, ax = venn.venn2( labels,names=namelist[1:3],colors=mycolor[1:3] )
plt.savefig(dirName+'venn_projection_percentage_{}2{}_vs_{}.pdf'.format(regionNameColor_s[0],regionNameColor_t4[0],regionNameColor_t8[0]),format='pdf')

# In[3] get arbor length data frame of all neurons
subbrUnique,parentbrUnique = pa.getTargetRegion(neuronList=nL_0,st_level=6,root='root',higherLevel=False)
df = pa.getTargetProperty(neuronList=nL_0, prop_='project')  
ndf=(np.log2(df/1000+1))
ndf['Parent'] = pa.parentbrIpsi + pa.parentbrContra
parentbr__ = []
for item_ in pa.parentbrIpsi:
    parentbr__.append(item_[-4:]+item_[-5]+item_[0:-5])
for item_ in pa.parentbrContra:
    parentbr__.append(item_[-6:]+item_[-7]+item_[0:-7])
ndf['Parent__'] = parentbr__
nndf = ndf.sort_values(by='Parent__',ascending=False,axis = 0)
nndf.pop('Parent__')
parent_ = nndf.pop('Parent')
sub_ = list(nndf.index)
sub = []
for i in sub_[:int(len(sub_)/2)]:
    sub.append(i[:-5])

# In[5]
cutTree = 12
dfT = nndf.T
dfT = dfT.reset_index(drop = True)
Z = hierarchy.linkage(dfT,  method='ward',
                      metric='euclidean', optimal_ordering=False)
fig = plt.figure(figsize=(3.5, 1.5), dpi=300)
ax = fig.add_subplot(1, 1, 1) 
ax.set_ylabel("Distance") 
color_list = ['r','g','b','c','m','y','chocolate','gold','lawngreen','dodgerblue','blueviolet','hotpink',
              'lightcoral','darkred','orangered','saddlebrown','orange','khaki','yellowgreen','lightgreen',
              'cyan','skyblue','slateblue','indigo','violet','deeppink','pink','gray']
hierarchy.set_link_color_palette(color_list)
dn = hierarchy.dendrogram(Z, labels=['']*(Z.shape[0]+1),color_threshold=cutTree,
                          above_threshold_color='k')
fig.savefig((dirName+regionNameColor_s[0]+'clusterScore_{:0>3d}cells.pdf'.format(len(nL_0))),format='pdf')

# In[2-2-1]
df_c = pd.DataFrame()
df_c['leaves'] = dn['leaves']
df_c['leaves_color_list'] = dn['leaves_color_list']
df_c.index = np.asarray(dfT.index)[dn['leaves']]
df_c = df_c.sort_values(by='leaves',ascending=True,axis = 0)

color_list_dic = {}
colormap = []
ii = 0
for c in color_list:
    color_list_dic[c] = ii
    colormap.append(matplotlib.colors.to_rgb(c))
    ii += 1
    
cluster = []
for i in df_c['leaves_color_list']:
    cluster.append(color_list_dic.get(i)) 

dfT['Cluster'] = cluster
clusterTag = sorted(np.unique(cluster))
print(clusterTag)
cluster_ = dfT.pop("Cluster")

lut1 = dict(zip(parent_.unique(), sns.color_palette("tab10",len(pa.parentbrUnique))*2))
c_parent = parent_.map(lut1)
# c_cent = (len(clusterTag)+3)//2
# cc = sns.diverging_palette(10,100, s=80, l=30, n=len(clusterTag)+3)
# cc.remove(cc[c_cent]);  cc.remove(cc[c_cent-1]);  cc.remove(cc[c_cent-1])
# lut2 = dict(zip(cluster_.unique(),cc))
# c_cluster = cluster_.map(lut2)
lut2 = dict(zip(sorted(cluster_.unique()),color_list))
c_cluster = cluster_.map(lut2)
# colors = pd.concat([c_parent, c_cluster],axis=1,ignore_index=False)
g = sns.clustermap(dfT.T, fmt="d", metric='euclidean', method='ward', cmap='plasma',
                   xticklabels=False, yticklabels=True, row_cluster=False, 
                   col_colors=c_cluster, row_colors=c_parent)

species = pd.Series(data = c_parent)
lut = dict(zip(pd.Series(parent_).unique(), species.unique()))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Parent',
           bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
fig = g.fig
fig.savefig(dirName+regionNameColor_s[0]+'clusterHeatmap_parentLegend.pdf',format='pdf')

species = pd.Series(data = c_cluster)
lut = dict(sorted(zip(pd.Series(cluster_).unique(), species.unique())))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Cluster',
            bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
fig = g.fig
fig.savefig(dirName+regionNameColor_s[0]+'clusterHeatmap_clusterLegend.pdf',format='pdf')