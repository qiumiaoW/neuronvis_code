# -*- coding: utf-8 -*-
"""
Created on Thu Jul 14 09:44:13 2022

@author: Xie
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
import json
from tqdm import tqdm
import IONData
import BrainRegion as BR 
import nrrd
from skimage import measure
from mayavi import mlab
from sklearn.cluster import KMeans
import random
import ProjectionAna as PA
pa_0 = PA.ProjectionAna()
from tqdm import tqdm
import pickle
import RenderEdges
re = RenderEdges.RenderEdges()
import time
from scipy.cluster import hierarchy
import seaborn as sns
from matplotlib.patches import Patch
import trimesh
import Visual as nv
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats import multicomp
import math
from scipy import stats


pa = copy.deepcopy(pa_0)
subSize = [50, 50, 50] # in 10 microns
regionNameColor = ['CP', [1.0,0.5,0.5]]
br = BR.BrainRegion()
br.praseJson()
br1= br.getRegion(regionNameColor[0])
br1.annotation()
allBr = br1.readdata.astype(np.uint8) # only left brain region
iondata = IONData.IONData()
def distance_(p1,p2):
    return ((p1.x-p2.x)**2+(p1.y-p2.y)**2+(p1.z-p2.z)**2)**0.5

# In[0]
dirName = '../resource/'+regionNameColor[0]+'_subdivision_20231229_20240103/'
if not os.path.exists(dirName):
    os.mkdir(dirName)

# In[1] initialization
regionNameColor_t = pa_0.setTargetRegion(regionNameColor[0],color=[0, 0, 1])
pa0 = copy.deepcopy(pa_0)
pa1 = copy.deepcopy(pa_0)
pa2 = copy.deepcopy(pa_0)
regionNameColor_s0 = pa0.setSourceRegion('SS',color=[1.0,0.5,1.0])
regionNameColor_s1 = pa1.setSourceRegion('VIS',color=[0.5,1.0,0.5])
regionNameColor_s2 = pa2.setSourceRegion('AUD',color=[0.5,0.5,1.0])
prop_ = 'terminal'
threshold_ = 5
side_ = 'ipsi'
brMicron = 10
ipsi = True
thresholdLen = 0
# In[0_1]
neuronList0 = pa0.getNeuronList(checkSwc=False,side=side_,thresholdNum=threshold_,prop_=prop_)
neuronList1 = pa1.getNeuronList(checkSwc=False,side=side_,thresholdNum=threshold_,prop_=prop_)
neuronList2 = pa2.getNeuronList(checkSwc=False,side=side_,thresholdNum=threshold_,prop_=prop_)
    
# In[2] subdivision 
xyz = np.where(allBr == 1)
x1 = np.min(np.array(xyz[0]))
x2 = np.max(np.array(xyz[0]))
y1 = np.min(np.array(xyz[1]))
y2 = np.max(np.array(xyz[1]))
z1 = np.min(np.array(xyz[2]))
z2 = np.max(np.array(xyz[2]))

subdivisionNum = 0
subdivisionInd = []
allBr_all = np.zeros(allBr.shape).astype(np.uint8)
for ii in tqdm(range((x2-x1)//subSize[0]+1)):
    for jj in range((y2-y1)//subSize[1]+1):
        for kk in range((z2-z1)//subSize[2]+1):
            subdivision = np.zeros(allBr.shape).astype(np.uint8)
            subdivision[x1+ii*subSize[0]:x1+(ii+1)*subSize[0],
                        y1+jj*subSize[1]:y1+(jj+1)*subSize[1],
                        z1+kk*subSize[2]:z1+(kk+1)*subSize[2]] = 1
            subdivision = subdivision * allBr
            vol_ = subdivision.sum()
            if vol_:
                subdivisionNum += 1
                allBr_all = allBr_all + subdivision*subdivisionNum
                subdivisionInd.append([ii,jj,kk])

with open(dirName+'allBr_all.pkl', 'wb') as f:
    pickle.dump([allBr_all, subdivisionInd], f)


# In[2-1] axon length in subdivision
with open(dirName+'allBr_all.pkl', 'rb') as f:
    allBr_all, subdivisionInd = pickle.load(f)
region_all = ['VIS','AUD','SS']
pieceNum = allBr_all.max()
ii = 0
for neuronList in [neuronList1, neuronList2, neuronList0]:
    region = region_all[ii]
    axonLength_all = []
    axonLength_all_norm = []
    
    startT = time.time()    
    for jj in tqdm(range(pieceNum)):
        subdivision = np.zeros(allBr.shape).astype(np.uint8)
        subdivision[allBr_all==jj+1] = 1
        axonLength = []
        for neuron in tqdm(neuronList[:]):
            neuronT = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
            axonInLen_ = 0
            rootz = int(neuronT.root.z/brMicron)
            if allBr.shape[2]>rootz:
                somaSide = 'left'
            else:
                somaSide = 'right'
            for edge in neuronT.edges:
                pointsin = []
                axonInLen = 0
                for point in edge.data:
                    # z=int(point.z/10) # left
                    # z=allBr.shape[2]*2-int(point.z/10) # right
                    if ipsi:
                        z=int(point.z/brMicron) if allBr.shape[2]>rootz else allBr.shape[2]*2-int(point.z/brMicron) # ipsi
                    else:
                        z=int(point.z/brMicron) if allBr.shape[2]<rootz else allBr.shape[2]*2-int(point.z/brMicron) # contra
                    if int(point.x/brMicron) >= allBr.shape[0] or int(point.y/brMicron) >= allBr.shape[1] or z >= allBr.shape[2] or point.type == 3:
                        continue 
                    if subdivision[int(point.x/brMicron),int(point.y/brMicron),z]:
                        if pointsin != []:
                            axonInLen += distance_(pointsin[-1],point)
                        pointsin.append(point)
                axonInLen_ += axonInLen
            if axonInLen_ > thresholdLen*1000:
                axonLength.append(axonInLen_)
            else:
                axonLength.append(0)
        axonLength_all.append(axonLength)
        axonLength_all_norm.append(axonLength/subdivision.sum())
    
    endT = time.time()
    print(endT-startT)   
    
    fn = (dirName+'axonLength_all_{}_{:0>3d}_neurons.pkl').format(region,len(neuronList))
    with open(fn, 'wb') as f:
        pickle.dump([axonLength_all, axonLength_all_norm], f)   
    
    ii += 1

# In[3] cluster
with open(('../resource/CP_subdivision_20231229/axonLength_all_SS_1147_neurons.pkl'), 'rb') as f:
     axonLength_all, axonLength_all_norm = pickle.load(f)
mat = np.asarray(axonLength_all_norm)
mat__ = np.mean(mat,axis=1)
mat_all = copy.deepcopy(mat__)
with open(('../resource/CP_subdivision_20231229/axonLength_all_VIS_216_neurons.pkl'), 'rb') as f:
     axonLength_all, axonLength_all_norm = pickle.load(f)
mat = np.asarray(axonLength_all_norm)
mat__ = np.mean(mat,axis=1)
mat_all = np.vstack((mat_all,mat__))
with open(('../resource/CP_subdivision_20231229/axonLength_all_AUD_404_neurons.pkl'), 'rb') as f:
     axonLength_all, axonLength_all_norm = pickle.load(f)
mat = np.asarray(axonLength_all_norm)
mat__ = np.mean(mat,axis=1)
mat_all = np.vstack((mat_all,mat__))
df = pd.DataFrame(mat_all)
df.index = ['SS', 'VIS', 'AUD']
# ndf=(np.log2(df/1000+1))
# ndf = stats.zscore(df,axis=1)
ndf = df*10**6/brMicron**3 # mm/mm^3

# In[3-1]
cutTree = 25
dfT = ndf.T
dfT = dfT.reset_index(drop = True)
Z = hierarchy.linkage(dfT,  method='ward',
                      metric='euclidean', optimal_ordering=False)
fig = plt.figure(figsize=(3.5, 1.5), dpi=300)
ax = fig.add_subplot(1, 1, 1) 
ax.set_ylabel("Distance") 
color_list = ['r','g','b','c','m','y','chocolate','gold','lawngreen','dodgerblue','blueviolet','hotpink','gray']
hierarchy.set_link_color_palette(color_list)
dn = hierarchy.dendrogram(Z, labels=['']*(Z.shape[0]+1),color_threshold=cutTree,
                          above_threshold_color='k')
# fig.savefig(dirName+regionNameColor[0]+'_dendrogram.png')
fig.savefig((dirName+regionNameColor[0]+'_dendrogram.pdf'),format='pdf')

# In[3-2]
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
    if color_list_dic.get(i) or color_list_dic.get(i) == 0:
        cluster.append(color_list_dic.get(i)+1) 
    else:
        cluster.append(-1)
cluster_n = []
for c in cluster:
    if c < 0:
        cluster_n.append(np.asarray(cluster).max()+1)
    else:
        cluster_n.append(c)
dfT['Module'] = cluster_n
clusterTag = sorted(np.unique(cluster_n))
print(clusterTag)
cluster_ = dfT.pop("Module")

# cmap= sns.light_palette([0,0,0.8],reverse=True,n_colors=9)
# cmap2=sns.light_palette([1,1,1],reverse=True,n_colors=1)
# cmap3=sns.light_palette([1,1,1],reverse=True,n_colors=1)
# cmap4=sns.light_palette([0.8,0,0],reverse=False,n_colors=36)
# cmap.extend(cmap2)
# cmap.extend(cmap3);     cmap.extend(cmap3);     cmap.extend(cmap3);     cmap.extend(cmap3);
# cmap.extend(cmap4)
cmap=sns.light_palette([0.8,0,0],reverse=False,n_colors=20)

lut2 = dict(zip(sorted(cluster_.unique()),color_list))
c_cluster = cluster_.map(lut2)
g = sns.clustermap(dfT.T, fmt="d", metric='euclidean', method='ward', cmap=cmap,
                   xticklabels=False, yticklabels=True, row_cluster=False, 
                   col_colors=c_cluster,vmin=0,vmax=20)

species = pd.Series(data = c_cluster)
lut = dict(sorted(zip(pd.Series(cluster_).unique(), species.unique())))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Module',
            bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
fig = g.fig
fig.savefig(dirName+regionNameColor[0]+'_clusterHeatmap_clusterLegend.pdf')
# fig.savefig(dirName+regionNameColor[0]+'_clusterHeatmap_clusterLegend.png')

# with open(dirName+'cluster_.pkl', 'wb') as f:
#     pickle.dump(cluster_, f)

# In[3] creat modules
for mod in tqdm(sorted(cluster_.unique())[:]):
    module_0mask = np.zeros(allBr.shape).astype(np.uint8)
    for c in range(pieceNum):
        module_0mask_ = np.zeros(allBr.shape).astype(np.uint8)
        if cluster_[c] == mod:
            module_0mask_[allBr_all==c+1] = 1
            module_0mask += module_0mask_
        # for jj in range(len(layerList)):
        #     if cluster_[c*len(layerList)+jj] == mod:
        #         module_0mask += allBr_all[c*len(layerList)+jj]    
    module_mask = np.zeros(allBr.shape).astype(np.uint8)
    module_mask[module_0mask!=0] = 1
    moduleName = 'module_{}'.format(mod)
    nrrd.write((dirName+regionNameColor[0]+'_{}.nrrd').format(moduleName),module_mask)
    verts,faces,_,_ = measure.marching_cubes(module_mask,0,method='lorensen',spacing=(10,10,10))
    mesh = trimesh.Trimesh(vertices=verts*1,faces=faces) # *2: up sample
    mesh.export((dirName+regionNameColor[0]+'_{}.obj').format(moduleName)) # 10 um

# In[3-1]
for mod in tqdm(sorted(cluster_.unique())[:]):
    moduleName = 'module_{}'.format(mod)
    neuronvis = nv.neuronVis((1200,900))
    neuronvis.addRegion('CP',[0,0,0])
    neuronvis.addRegion(regionFileName=(dirName+'{}_{}.obj').format(regionNameColor[0],moduleName),color=matplotlib.colors.to_rgb(color_list[mod-1]))
    neuronvis.render.setBackgroundColor([1,1,1])        
    neuronvis.clear(root=True,neurons=False,regions=False)
    neuronvis.render.setClip(enable=True,clipplane=[0,0,-1,5700.0])
    re.save3View(dirName, moduleName,dist=15000,neuronvis=neuronvis)
    neuronvis.render.run()
    neuronvis.render.savepng(dirName+moduleName+'_manual_0.png')
    neuronvis.render.closeWindow()
    
# In[4-1] Quantification of axon length of each neuron in each module 
neuronList = neuronList0 + neuronList1 + neuronList2
axonLength_mod = []
axonLength_mod_norm = []
for mod in tqdm(sorted(cluster_.unique())[:]):
    moduleName = 'module_{}'.format(mod)
    module_mask,_ = nrrd.read((dirName+regionNameColor[0]+'_{}.nrrd').format(moduleName))
    
    axonLength = []
    for neuron in tqdm(neuronList[:]):
        if module_mask.max():
            neuronT = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
            axonInLen_ = 0
            rootz = int(neuronT.root.z/brMicron)
            if module_mask.shape[2]>rootz:
                somaSide = 'left'
            else:
                somaSide = 'right'
            for edge in neuronT.edges:
                pointsin = []
                axonInLen = 0
                for point in edge.data:
                    # z=int(point.z/10) # left
                    # z=allBr.shape[2]*2-int(point.z/10) # right
                    if ipsi:
                        z=int(point.z/brMicron) if module_mask.shape[2]>rootz else module_mask.shape[2]*2-int(point.z/brMicron) # ipsi
                    else:
                        z=int(point.z/brMicron) if module_mask.shape[2]<rootz else module_mask.shape[2]*2-int(point.z/brMicron) # contra
                    if int(point.x/brMicron) >= module_mask.shape[0] or int(point.y/brMicron) >= module_mask.shape[1] or z >= module_mask.shape[2] or point.type == 3:
                        continue 
                    if module_mask[int(point.x/brMicron),int(point.y/brMicron),z]:
                        if pointsin != []:
                            axonInLen += distance_(pointsin[-1],point)
                        pointsin.append(point)
                axonInLen_ += axonInLen
        else:
            axonInLen_ = 0
        if axonInLen_ > thresholdLen*1000:
            axonLength.append(axonInLen_)
        else:
            axonLength.append(0)
    axonLength_mod.append(axonLength)
    axonLength_mod_norm.append(axonLength/module_mask.sum()) # normalized by block volume

# In[4-2]
Length_ = [];   Region_ = [];   Module_ = []
for mod in sorted(cluster_.unique())[:]:
    # Length_.extend( axonLength_mod_norm[mod] ) 
    Length_.extend( axonLength_mod_norm[mod-1]*10**6/brMicron**3 ) # mm/mm^3
    Region_.extend( ['SS']*len(neuronList0)+['VIS']*len(neuronList1)+['AUD']*len(neuronList2) )
    Module_.extend( ['Module_{}'.format(mod)]*len(axonLength_mod[0]) )

data0 = pd.DataFrame()    
data0['Length'] = Length_
data0['Region'] = Region_
data0['Module'] = Module_

data0_SS = data0.loc[data0['Region']=='SS']
data0_VIS = data0.loc[data0['Region']=='VIS']
data0_AUD = data0.loc[data0['Region']=='AUD']
SS_mean = [];   SS_sem = []
VIS_mean = [];   VIS_sem = []
AUD_mean = [];   AUD_sem = []
for mod in sorted(cluster_.unique())[:]:
    SS_mean.append( data0_SS.loc[data0_SS['Module']=='Module_{}'.format(mod)]['Length'].mean() )
    SS_sem.append( data0_SS.loc[data0_SS['Module']=='Module_{}'.format(mod)]['Length'].std()/math.sqrt(len(neuronList0)) )
    VIS_mean.append( data0_VIS.loc[data0_VIS['Module']=='Module_{}'.format(mod)]['Length'].mean() )
    VIS_sem.append( data0_VIS.loc[data0_VIS['Module']=='Module_{}'.format(mod)]['Length'].std()/math.sqrt(len(neuronList1)) )
    AUD_mean.append( data0_AUD.loc[data0_AUD['Module']=='Module_{}'.format(mod)]['Length'].mean() )
    AUD_sem.append( data0_AUD.loc[data0_AUD['Module']=='Module_{}'.format(mod)]['Length'].std()/math.sqrt(len(neuronList2)) )

# In[4-3]
figsize = (2, 2.5)
fig1 = plt.figure(figsize=figsize)
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.3
ytick=np.asarray(range(len(cluster_.unique())))
ax1.barh(y=ytick,width=np.asanyarray(SS_mean),height=bar_width,label=regionNameColor_s0[0],color=regionNameColor_s0[1])
ax1.barh(y=ytick+bar_width,width=np.asanyarray(VIS_mean),height=bar_width,label=regionNameColor_s1[0],color=regionNameColor_s1[1])
ax1.barh(y=ytick+2*bar_width,width=np.asanyarray(AUD_mean),height=bar_width,label=regionNameColor_s2[0],color=regionNameColor_s2[1])
ax1.invert_yaxis()
plt.yticks(ticks=ytick+bar_width,labels=sorted(data0['Module'].unique()))
# plt.xlabel('Mean axon length ($\mu$m)')
plt.xlabel('Normalized mean axon length (mm/mm$^3$)')
plt.legend()

plt.errorbar(y=ytick,x=np.asanyarray(SS_mean),xerr=np.asanyarray(SS_sem),
             fmt='+',ms=0,ecolor=regionNameColor_s0[1],color=regionNameColor_s0[1],elinewidth=1,capsize=2,capthick=1)
plt.errorbar(y=ytick+bar_width,x=np.asanyarray(VIS_mean),xerr=np.asanyarray(VIS_sem),
             fmt='+',ms=0,ecolor=regionNameColor_s1[1],color=regionNameColor_s1[1],elinewidth=1,capsize=2,capthick=1)
plt.errorbar(y=ytick+2*bar_width,x=np.asanyarray(AUD_mean),xerr=np.asanyarray(AUD_sem),
             fmt='+',ms=0,ecolor=regionNameColor_s2[1],color=regionNameColor_s2[1],elinewidth=1,capsize=2,capthick=1)

plt.savefig(dirName+'barGraph_projection_length_in_each_module.pdf',format='pdf')

# In[4-4] 2 way ANOVA
model = ols('Length~Region+Module+Region:Module',data=data0).fit()
anova_results = sm.stats.anova_lm(model)
print(anova_results)
mc = multicomp.MultiComparison(data0['Length'],data0['Module'])
tukeyhsd_results = mc.tukeyhsd()
print(tukeyhsd_results)
mc = multicomp.MultiComparison(data0['Length'],data0['Region'])
tukeyhsd_results = mc.tukeyhsd()
print(tukeyhsd_results)

# In[4-5] 1 way ANOVA
p_anova = [];       p_AUD_SS = [];      p_AUD_VIS = [];     p_SS_VIS = []
for mod in sorted(cluster_.unique())[:]:
    data0_mod = data0.loc[data0['Module']=='Module_{}'.format(mod)]
    model = ols('Length~C(Region)',data=data0_mod).fit()
    anova_results = sm.stats.anova_lm(model,typ=2)
    # print(anova_results)
    mc = multicomp.MultiComparison(data0_mod['Length'],data0_mod['Region'])
    tukeyhsd_results = mc.tukeyhsd()
    # print(tukeyhsd_results)
    p_anova.append(anova_results.iloc[0,-1])
    p_AUD_SS.append(tukeyhsd_results.pvalues[0])
    p_AUD_VIS.append(tukeyhsd_results.pvalues[1])
    p_SS_VIS.append(tukeyhsd_results.pvalues[2])

res = pd.DataFrame()
res['p_ANOVA'] = p_anova
res['p_AUD_SS'] = p_AUD_SS
res['p_AUD_VIS'] = p_AUD_VIS
res['p_SS_VIS'] = p_SS_VIS
# res = res.set_index(pd.Index(pa.subbrUnique_))
res = res.set_index(pd.Index(sorted(cluster_.unique())))

res.to_csv(dirName+'barGraph_projection_length_in_each_module_pValue.csv',sep=',',index=True,header=True)








# In[5] cluster
dfT = df.T
Z = hierarchy.linkage(dfT,  method='average',
                      metric='euclidean', optimal_ordering=False)
fig = plt.figure(figsize=(12, 9), dpi=300)
ax = fig.add_subplot(2, 2, 1) 
ax.set_ylabel("Distance") 
hierarchy.dendrogram(Z, labels=(dfT.index))
# plt.show()
# # In[5-1] Silhouette Coefficient
score = []
clusterNum = []
temp = Z[375:,2]
height_ = []
for ii in range(0,len(temp),10):
    height_.append(temp[ii])
    cluster = hierarchy.cut_tree(Z, height=temp[ii])
    clusterTag = sorted(np.unique(cluster))
    clusterNum.append(len(clusterTag))
    kmeans = KMeans(n_clusters = len(clusterTag))	
    result_list = kmeans.fit_predict(dfT)
    score.append( silhouette_score(dfT, result_list) )

ax = fig.add_subplot(2, 2, 2)  
ax.set_xlabel("Distance")
ax.set_ylabel("Silhouette Coefficient")
ax.plot(height_,score)
ax = fig.add_subplot(2, 2, 4)
ax.set_xlabel("Cluster number")
ax.set_ylabel("Silhouette Coefficient")  
ax.plot(clusterNum,score)
ax = fig.add_subplot(2, 2, 3)  
ax.set_xlabel("Cluster number")
ax.set_ylabel("Distance")  
ax.scatter(clusterNum,height_)
# fig.savefig(dirName+'STR_subdivision_clusterScore.pdf')
plt.show()

# In[5-2]
temp = max(score)
maxScoreInd = score.index(temp)
print(Z[maxScoreInd+1,2])
# cluster = hierarchy.cut_tree(Z, height=Z[maxScoreInd+1,2]) # automatic
cluster = hierarchy.cut_tree(Z, height=cutTree) # Customized, height=6.5 for SS, height=8 for VIS
dfT['Cluster'] = cluster
clusterTag = sorted(np.unique(cluster))
print(clusterTag)
cluster_ = dfT.pop("Cluster")
# In[6]
x1 = np.min(np.array(xyz[0]))
x2 = np.max(np.array(xyz[0]))
y1 = np.min(np.array(xyz[1]))
y2 = np.max(np.array(xyz[1]))
z1 = np.min(np.array(xyz[2]))
z2 = np.max(np.array(xyz[2]))

subCluster0 = np.zeros(br1.readdata.shape).astype(np.uint8)
subCluster1 = np.zeros(br1.readdata.shape).astype(np.uint8)
subCluster2 = np.zeros(br1.readdata.shape).astype(np.uint8)
subCluster3 = np.zeros(br1.readdata.shape).astype(np.uint8)
subCluster4 = np.zeros(br1.readdata.shape).astype(np.uint8)
subCluster5 = np.zeros(br1.readdata.shape).astype(np.uint8)
subCluster6 = np.zeros(br1.readdata.shape).astype(np.uint8)
subClusterx = np.zeros(br1.readdata.shape).astype(np.uint8)
for ii in range((x2-x1)//subSize[0]+1):
    for jj in range((y2-y1)//subSize[1]+1):
        for kk in range((z2-z1)//subSize[2]+1):
            subdivision = np.zeros(br1.readdata.shape).astype(np.uint8)
            subdivision[x1+ii*subSize[0]:x1+(ii+1)*subSize[0],
                        y1+jj*subSize[1]:y1+(jj+1)*subSize[1],
                        z1+kk*subSize[2]:z1+(kk+1)*subSize[2]] = 1
            if [ii,jj,kk] in subdivisionInd:
                ind = subdivisionInd.index([ii,jj,kk])
                if cluster[ind] == 0:
                    print(ind,'='*5,0)
                    subCluster0 += subdivision
                elif cluster[ind] == 1:
                    print(ind,'='*5,1)
                    subCluster1 += subdivision
                elif cluster[ind] == 2:
                    print(ind,'='*5,2)
                    subCluster2 += subdivision
                elif cluster[ind] == 3:
                    print(ind,'='*5,3)
                    subCluster3 += subdivision
                elif cluster[ind] == 4:
                    print(ind,'='*5,4)
                    subCluster4 += subdivision
                elif cluster[ind] == 5:
                    print(ind,'='*5,5)
                    subCluster5 += subdivision
                elif cluster[ind] == 6:
                    print(ind,'='*5,6)
                    subCluster6 += subdivision
            # else:
                # print([ii,jj,kk],'='*5,'x')
                # subClusterx += subdivision
del subdivision
# In[6-1]
subCluster0 = subCluster0.astype(np.uint8)+allBr
subCluster0[np.where(subCluster0==1)] = 0
subCluster0[np.where(subCluster0==2)] = 1
subCluster1 = subCluster1.astype(np.uint8)+allBr
subCluster1[np.where(subCluster1==1)] = 0
subCluster1[np.where(subCluster1==2)] = 1
subCluster2 = subCluster2.astype(np.uint8)+allBr
subCluster2[np.where(subCluster2==1)] = 0
subCluster2[np.where(subCluster2==2)] = 1
subCluster3 = subCluster3.astype(np.uint8)+allBr
subCluster3[np.where(subCluster3==1)] = 0
subCluster3[np.where(subCluster3==2)] = 1
subCluster4 = subCluster4.astype(np.uint8)+allBr
subCluster4[np.where(subCluster4==1)] = 0
subCluster4[np.where(subCluster4==2)] = 1
subCluster5 = subCluster5.astype(np.uint8)+allBr
subCluster5[np.where(subCluster5==1)] = 0
subCluster5[np.where(subCluster5==2)] = 1
subCluster6 = subCluster6.astype(np.uint8)+allBr
subCluster6[np.where(subCluster6==1)] = 0
subCluster6[np.where(subCluster6==2)] = 1
subClusterx = subClusterx.astype(np.uint8)+allBr
subClusterx[np.where(subClusterx==1)] = 0
subClusterx[np.where(subClusterx==2)] = 1
subClusterx = allBr-subCluster0-subCluster1-subCluster2-subCluster3-subCluster4-subCluster5-subCluster6
# In[6-2]                  
nrrd.write(dirName+"subCluster0_1.nrrd", subCluster0)     
nrrd.write(dirName+"subCluster1_1.nrrd", subCluster1)     
nrrd.write(dirName+"subCluster2_1.nrrd", subCluster2)    
nrrd.write(dirName+"subCluster3_1.nrrd", subCluster3)    
nrrd.write(dirName+"subCluster4_1.nrrd", subCluster4)    
nrrd.write(dirName+"subCluster5_1.nrrd", subCluster5)   
nrrd.write(dirName+"subCluster6_1.nrrd", subCluster6)   
nrrd.write(dirName+"subClusterx_1.nrrd", subClusterx) 
# nrrd.write(dirName+"STR.nrrd", allBr)                      
# In[6-3]
regionNameColor = ['VIS', [1.0,0.5,0.5]]
dirName = '../resource/'+regionNameColor[0]+'_subdivision/'
subCluster0,_ = nrrd.read(dirName+"subCluster0_1.nrrd") 
subCluster1,_ = nrrd.read(dirName+"subCluster1_1.nrrd") 
subCluster2,_ = nrrd.read(dirName+"subCluster2_1.nrrd") 
subCluster3,_ = nrrd.read(dirName+"subCluster3_1.nrrd") 
subCluster4,_ = nrrd.read(dirName+"subCluster4_1.nrrd") 
subCluster5,_ = nrrd.read(dirName+"subCluster5_1.nrrd") 
subCluster6,_ = nrrd.read(dirName+"subCluster6_1.nrrd") 
subClusterx,_ = nrrd.read(dirName+"subClusterx_1.nrrd")  
# subClusterCombine,_ = nrrd.read(dirName+"subClusterCombine.nrrd")    
# allBr,_ = nrrd.read(dirName+"STR.nrrd")           
# In[7]
# subCluster0[np.where(subCluster0==1)] = 1
# subCluster1[np.where(subCluster1==1)] = 2
# subCluster2[np.where(subCluster2==1)] = 3
# subCluster3[np.where(subCluster3==1)] = 4
# subCluster4[np.where(subCluster4==1)] = 5
# subCluster5[np.where(subCluster5==1)] = 6
# subCluster6[np.where(subCluster6==1)] = 7
# subClusterx[np.where(subClusterx==1)] = 8
# subClusterCombine = subCluster0+subCluster1+subCluster2+subCluster3+\
#     subCluster4+subCluster5+subCluster6+subClusterx
# nrrd.write(dirName+"subClusterCombine.nrrd", subClusterCombine) 
# In[7-1]
verts0, faces0, _, _ = measure.marching_cubes(subCluster0, 0,method='lorensen')
verts1, faces1, _, _ = measure.marching_cubes(subCluster1, 0,method='lorensen')
verts2, faces2, _, _ = measure.marching_cubes(subCluster2, 0,method='lorensen')
verts3, faces3, _, _ = measure.marching_cubes(subCluster3, 0,method='lorensen')
verts4, faces4, _, _ = measure.marching_cubes(subCluster4, 0,method='lorensen')
verts5, faces5, _, _ = measure.marching_cubes(subCluster5, 0,method='lorensen')
verts6, faces6, _, _ = measure.marching_cubes(subCluster6, 0,method='lorensen')
vertsx, facesx, _, _ = measure.marching_cubes(subClusterx, 0,method='lorensen')
# mesh = trimesh.Trimesh(vertices=verts0, faces=faces0, process = False)
# mesh.show()
# In[7-2]
mlab.triangular_mesh([vert[0] for vert in verts0],
                        [vert[1] for vert in verts0],
                        [vert[2] for vert in verts0],
                        faces0,color = (1,0,0))
mlab.triangular_mesh([vert[0] for vert in verts1],
                        [vert[1] for vert in verts1],
                        [vert[2] for vert in verts1],
                        faces1,color = (0,1,0))

mlab.triangular_mesh([vert[0] for vert in verts2],
                        [vert[1] for vert in verts2],
                        [vert[2] for vert in verts2],
                        faces2,color = (0,0,1))
mlab.triangular_mesh([vert[0] for vert in verts3],
                        [vert[1] for vert in verts3],
                        [vert[2] for vert in verts3],
                        faces3,color = (1,1,0))
                        
mlab.triangular_mesh([vert[0] for vert in verts4],
                        [vert[1] for vert in verts4],
                        [vert[2] for vert in verts4],
                        faces4,color = (1,0,1))
mlab.triangular_mesh([vert[0] for vert in verts5],
                        [vert[1] for vert in verts5],
                        [vert[2] for vert in verts5],
                        faces5,color = (0,1,1))
                        
mlab.triangular_mesh([vert[0] for vert in verts6],
                        [vert[1] for vert in verts6],
                        [vert[2] for vert in verts6],
                        faces6,color = (1,1,1))
mlab.triangular_mesh([vert[0] for vert in vertsx],
                        [vert[1] for vert in vertsx],
                        [vert[2] for vert in vertsx],
                        facesx,color = (0.5,0.5,0.5))
# In[8]
nrrdContext = nrrd.read('../resource/average_template_10_8bit.nrrd')
average_template = nrrdContext[0]
# nrrd.write('../resource/average_template_10_8bit_coronal.nrrd', average_template.T)
# In[8-1]
APList = [1.7, 1.1, 0.74, 0.38, -0.1, -0.58, -1.06, -1.46] # in mm
# fig = plt.figure(figsize=(1.5, 3), dpi=300)
ii = 1
for AP in APList[3:4]:
    x = int( (-1000*AP + 5472)/10 )
    slice_ = average_template[x,:,:]
    
    subSlice0 = subCluster0[x,:,:]
    ind0 = np.where(subSlice0 == 1)
    subSlice1 = subCluster1[x,:,:]
    ind1 = np.where(subSlice1 == 1)
    subSlice2 = subCluster2[x,:,:]
    ind2 = np.where(subSlice2 == 1)
    subSlice3 = subCluster3[x,:,:]
    ind3 = np.where(subSlice3 == 1)
    subSlice4 = subCluster4[x,:,:]
    ind4 = np.where(subSlice4 == 1)
    subSlice5 = subCluster5[x,:,:]
    ind5 = np.where(subSlice5 == 1)
    subSlice6 = subCluster6[x,:,:]
    ind6 = np.where(subSlice6 == 1)
    subSlicex = subClusterx[x,:,:]
    indx = np.where(subSlicex == 1)
    
    fig = plt.figure()
    # ax = fig.add_subplot(4, 2, ii) 
    ax = plt.imshow(slice_,cmap='gray',vmin=0,vmax=255,zorder=0)
    
    plt.scatter(ind0[1],ind0[0],s=0.06,c=[1,0,0],marker=',',zorder=2)
    plt.scatter(ind1[1],ind1[0],s=0.06,c=[0,1,0],marker=',',zorder=3)
    plt.scatter(ind2[1],ind2[0],s=0.06,c=[0,0,1],marker=',',zorder=4)
    plt.scatter(ind3[1],ind3[0],s=0.06,c=[1,1,0],marker=',',zorder=5)
    plt.scatter(ind4[1],ind4[0],s=0.06,c=[1,0,0],marker=',',zorder=6)
    plt.scatter(ind5[1],ind5[0],s=0.06,c=[0,1,1],marker=',',zorder=7)
    plt.scatter(ind6[1],ind6[0],s=0.06,c=[1,1,1],marker=',',zorder=8)
    # plt.scatter(indx[1],indx[0],s=0.06,c=[0.5,0.5,0.5],marker=',',zorder=1)
    plt.box(on=False)
    plt.xticks(ticks=[])
    plt.yticks(ticks=[])
    plt.title('Bregma {:.2f} mm'.format(AP),fontsize=20)
    ii += 1
    fig.savefig(dirName+'STR_slice_AP_{:.2f}_mm_2.pdf'.format(AP))

# fig.savefig(dirName+'STR_slice.pdf')

# # In[9] Superfacets
# regionNameColor = ['VIS', [1.0,0.5,0.5]]
# dirName = '../resource/'+regionNameColor[0]+'_subdivision/'
# br = BR.BrainRegion()
# br.praseJson()
# br1= br.getRegion('VIS')
# br1.annotation()
# allBr = br1.readdata.astype(np.uint8) 
# # allBr_ = allBr[0::5,0::5,0::5]
# # verts, faces, _, _ = measure.marching_cubes(allBr_, 0,method='lorensen')
# # verts0, faces0, _, _ = measure.marching_cubes(subCluster0, 0,method='lorensen')

# # In[9-3]  Get superficial part from the surface
# iondata = IONData.IONData()
# _,boundaryPath=iondata.getFileFromServer('isocortex_boundary_10.nrrd')
# boundary,_ = nrrd.read(boundaryPath,index_order='F')
# mask_combined = allBr
# # [ROW, COL, SLICE] = mask_combined.shape
# # verts, faces, _, _ = measure.marching_cubes(mask_combined, 0,method='lorensen')
# # mesh = trimesh.Trimesh(vertices=verts,faces=faces)
# # x,y,z=np.where(boundary==1)
# # boundaryvert = np.hstack((x.reshape(-1,1),y.reshape(-1,1),z.reshape(-1,1)))
# # verts = mesh.vertices.astype(np.uint64)
# # faces = mesh.faces

# # vertsflat=verts[:,0]+verts[:,1]*ROW+verts[:,2]*ROW*COL
# # boundaryvertflat=boundaryvert[:,0]+boundaryvert[:,1]*ROW+boundaryvert[:,2]*ROW*COL
# # # vertsback = np.array([(vertsflat%ROW).astype(np.Uint64),((vertsflat/ROW).astype(np.Uint64)%COL).astype(np.Uint64),((vertsflat/COL).astype(np.Uint64)/ROW).astype(np.Uint64)])
# # flag_vertex_superficial=np.in1d(vertsflat,boundaryvertflat)
# # faceflag=flag_vertex_superficial[mesh.faces]
# # flag_face_superficial=sum(faceflag.T)==3

# # index=faces[flag_face_superficial==1,:]
# # # In[9-4]
# # vertsUp = verts[index,:]
# # vertsUp = []
# # for ii in index:
# #     vertsUp.extend(verts[ii,:])
# # vertsUpStr = []    
# # for v in vertsUp:
# #     vertsUpStr.append(str(v)[1:-2])
    
# # vertsUpStr = sorted(set(vertsUpStr))
# # vertsUp_ = []
# # for v in vertsUpStr:
# #     strList = v.split()
# #     num_ = []
# #     for s in strList:
# #         num_.append(int(s))        
# #     vertsUp_.append(num_)

# # vertsUp = np.array(vertsUp_)
# # In[9-3-1]
# maskUp = mask_combined + boundary[:,:,0:570].astype(np.uint8)
# maskUp[np.where(maskUp==1)] = 0
# maskUp[np.where(maskUp==2)] = 1
# maskUp[np.where(maskUp>1)] = 0
# x,y,z = np.where(maskUp==1)
# # In[9-5]
# vertsUp, facesUp, _, _ = measure.marching_cubes(maskUp, 0,method='lorensen')
# mlab.triangular_mesh([vert[0] for vert in vertsUp],
#                         [vert[1] for vert in vertsUp],
#                         [vert[2] for vert in vertsUp],
#                         facesUp,color = (1,0,0))
# # fig = plt.figure()
# # ax = fig.add_subplot(111, projection = '3d')
# # ax.scatter(x,y,z)

# # In[9-1] creat .tri file
# # v0 = verts[0,:];    v1 = verts[1,:];    v2 = verts[2,:];

# verts_ = verts/np.max(verts)
# faces_ = index
# with open(dirName+"VIS10up1.tri","w") as f:
#     f.write('{:.0f}\n'.format(len(verts_)))
#     for v in verts_:
#         f.write(str(v)[1:-2]+'\n')
#     f.write('{:.0f}\n'.format(len(faces_)))
#     for v in faces_:
#         f.write(str(v)[1:-2]+'\n')
# # In[9-2] creat .tri file
# verts_ = verts0/np.max(verts0)
# faces_ = faces0
# with open(dirName+"subCluster0.tri","w") as f:
#     f.write('{:.0f}\n'.format(len(verts_)))
#     for v in verts_:
#         f.write(str(v)[1:-2]+'\n')
#     f.write('{:.0f}\n'.format(len(faces_)))
#     for v in faces_:
#         f.write(str(v)[1:-2]+'\n')        
    


