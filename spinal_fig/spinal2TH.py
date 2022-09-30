# -*- coding: utf-8 -*-
"""
Created on Thu Sep 22 10:24:03 2022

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
import BrainRegion as BR 
import IONData
from tqdm import tqdm
import Visual as nv
import GeometryAdapter
import ProjectionAna as PA
import seaborn as sns
from scipy.cluster import hierarchy
from matplotlib.patches import Patch
import json
import SwcLoader
import RenderEdges


re = RenderEdges.RenderEdges()
iondata = IONData.IONData()
br = BR.BrainRegion()
br.praseJson()
pa = PA.ProjectionAna()

f = "../spinal_fig/neuronlist_manual_438.csv"
neuronList_ID = list(pd.read_csv(f)['ID'])
neuronList = []
popID = []
ii = 0
for n in neuronList_ID:
    neuronid = {}
    neuronid['sampleid'] = n[:6]
    neuronid['name'] = n[6:]
    if '210728' in neuronid['sampleid']:
        popID.append(ii)
        continue
    neuronList.append(neuronid)
    ii += 1
    
neuronList_ID = [i for num,i in enumerate(neuronList_ID) if num not in popID] 
dirName = '../resource/spinalcord2TH_cluster/'
if not os.path.exists(dirName):
    os.mkdir(dirName)    
# In[0]
prop_ =  'project'
regionName = 'TH'
regionColor = [1,0.5,1]
side = 'bilateral'#'bilateral'
thresholdNum = 0
pa.setTargetRegion(regionName=regionName,color=regionColor)
nList = pa.getNeuronList(neuronList=neuronList,checkSwc=False,side=side,thresholdNum=thresholdNum,prop_=prop_,somaSide='right')

# nList = []
# nList_ID = []
# ii = 0
# for neuron in tqdm(neuronList):
#     property_ = iondata.getNeuronPropertyByID(
#         neuron['sampleid'], neuron['name'])
#     brpropertyLeft = BR.RegionProperty(copy.deepcopy(br))
#     brpropertyRight = BR.RegionProperty(copy.deepcopy(br))
#     brpropertyLeft.setProperty(property_[prop_+'leftregion'])
#     brpropertyRight.setProperty(property_[prop_+'rightregion'])
#     leftSum = brpropertyLeft.getSumProperty(regionName)
#     rightSum = brpropertyRight.getSumProperty(regionName)
#     ipsi = rightSum
#     contra = leftSum
#     if 'bi' in side:
#         if ipsi + contra > thresholdNum:
#             nList.append(neuron)
#             nList_ID.append(neuronList_ID[ii])
#     elif 'ip' in side:
#         if ipsi > thresholdNum:
#             nList.append(neuron)
#             nList_ID.append(neuronList_ID[ii])
#     elif 'co' in side:
#         if contra > thresholdNum:
#             nList.append(neuron)
#             nList_ID.append(neuronList_ID[ii])
#     ii += 1
# print('Number of neurons:',len(nList),side,regionName)

# In[0-1] swc in TH
br1= br.getRegion('TH')
br1.annotation()
allBr = br1.readdata.astype(np.uint8) 
# xyz = np.where(allBr == 1)

# In[0-1-1]
re.setRegion(regionName,regionColor)
ii = 0
for neuron in tqdm(neuronList[:]):
    pngName = neuronList_ID[ii]
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    edges = []
    for edge in tree.edges:
        if edge.data[0].type == 3:
            continue
        edge_ = SwcLoader.Edge()
        for p in edge.data:
            x = int(p.x/10); y = int(p.y/10); z = int(p.z/10)
            if x >= allBr.shape[0] or y >= allBr.shape[1] or z >= allBr.shape[2]:
                continue
            if allBr[x,y,z] == 1:
                edge_.addPoint(p)
            else:
                if edge_.data:
                    edges.append(edge_)
                edge_ = SwcLoader.Edge()
        if edge_.data:
            edges.append(edge_)
    if edges:   
        re.buildNeuron(edges,somaHide=True)
        neuronvis = re.renderEdges(lineWidth=2,color=[0,0.5,0],somaColor=[1,1,1],
                                   backgroundColor=[1,1,1],clearRoot=True,axis_=False,neuronvis=[])
        # re.render3D()
        re.save3View(dirName, pngName)
        neuronvis.render.closeWindow()
    ii += 1              
    

# In[1] show single neuron
neuronvis = nv.neuronVis((800,600))
neuronvis.addRegion(regionName,regionColor)
neuronvis.addRegion('VPL',[0,0,1])
neuronvis.addRegion('VPM',[0,1,1])
neuronvis.addRegion('PB',[1,1,0])
neuronvis.render.setBackgroundColor([1,1,1])
ii = 0
for neuron in tqdm(neuronList[:]):
    if '210728' in neuron['sampleid']:
        continue
    neuronvis.addNeuronByID(neuron['sampleid'], neuron['name'],color=[0,0.5,0],dendriteHide=True)
    neuronvis.render.setLineWidth(2)
    # neuronvis.render.run()
    neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
    neuronvis.render.savepng(dirName+neuronList_ID[ii]+'_dorsal.png')
    neuronvis.render.setLookAt(eye=(0,0,-20000),center=(0,0,0),up=(-1,0,0)) # left
    neuronvis.render.savepng(dirName+neuronList_ID[ii]+'_left.png')
    neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
    neuronvis.render.savepng(dirName+neuronList_ID[ii]+'_posterior.png')
    neuronvis.clear(root=False,neurons=True,regions=False)
    ii += 1
    
neuronvis.render.closeWindow()

# In[2]
pa.getTargetRegion(neuronList=nList, st_level=8,root='TH')
df = pa.getTargetProperty(neuronList=nList, prop_=prop_,somaSide='right')  

# In[2-1]
cutTree = 14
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
nndf = copy.deepcopy(ndf)
nndf.pop('Parent__')
parent_ = nndf.pop('Parent')
sub_ = list(nndf.index)
sub = []
for i in sub_[:int(len(sub_)/2)]:
    sub.append(i[:-5])

dfT = nndf.T
Z = hierarchy.linkage(dfT,  method='ward',
                      metric='euclidean', optimal_ordering=False)
fig = plt.figure(figsize=(3.5, 1.5), dpi=300)
ax = fig.add_subplot(1, 1, 1) 
ax.set_ylabel("Distance") 
color_list = ['r','g','b','c','m','y','gray']
hierarchy.set_link_color_palette(color_list)
dn = hierarchy.dendrogram(Z, labels=['']*(Z.shape[0]+1),color_threshold=cutTree,
                          above_threshold_color='k')
# fig.savefig(dirName+regionName+'clusterScore.pdf',format='pdf')
# fig.savefig(dirName+regionName+'clusterScore.png')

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

# In[2-2]
# cluster = hierarchy.cut_tree(Z, height=cutTree) # Customized, height=6.5 for SS, height=8 for VIS
dfT['Cluster'] = cluster
clusterTag = sorted(np.unique(cluster))
print(clusterTag)
cluster_ = dfT.pop("Cluster")

# In[2-3]
lut1 = dict(zip(parent_.unique(), sns.color_palette("tab20",len(pa.parentbrUnique))*2))
c_parent = parent_.map(lut1)
# c_cent = (len(clusterTag)+3)//2
# cc = sns.diverging_palette(10,100, s=80, l=30, n=len(clusterTag)+3)
# cc.remove(cc[c_cent]);  cc.remove(cc[c_cent-1]);  cc.remove(cc[c_cent-1])
# lut2 = dict(zip(sorted(cluster_.unique()),cc))
lut2 = dict(zip(sorted(cluster_.unique()),color_list))
c_cluster = cluster_.map(lut2)
# colors = pd.concat([c_parent, c_cluster],axis=1,ignore_index=False)
g = sns.clustermap(nndf, fmt="d", metric='euclidean', method='ward', cmap='plasma',
                   xticklabels=False, yticklabels=True, row_cluster=False, 
                   col_colors=c_cluster, row_colors=c_parent)

species = pd.Series(data = c_parent)
lut = dict(zip(pd.Series(pa.parentbrUnique).unique(), species.unique()))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Parent',
           bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
fig = g.fig
fig.savefig(dirName+regionName+'clusterHeatmap_parentLegend.pdf',format='pdf')

species = pd.Series(data = c_cluster)
lut = dict(sorted(zip(pd.Series(cluster_).unique(), species.unique())))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Cluster',
            bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
fig = g.fig
fig.savefig(dirName+regionName+'clusterHeatmap_clusterLegend.pdf',format='pdf')


# In[6] show neuron
clusterSorted = cluster_.sort_values()
neuronvis = nv.neuronVis((800,600))
colorIndex = 0
# colormap = [ [(0.7, 0, 0)], [(0, 0.7, 0)], [(0, 0, 0.7)],
#     [(0.7,0.7, 0)], [(0, 0.7, 0.7)], [(0.7, 0, 0.7)], [(0.3, 0.3, 0.3)] ]
jj = 0
for tag in tqdm(clusterTag):
    clusterNeuronList =[]
    for ii in tqdm(range(jj,len(clusterSorted))):
        print(ii)
        if clusterSorted[ii] == tag:
            sampleid, name = clusterSorted.index[ii].split('-')
            temp = {}
            temp['sampleid'] = sampleid
            temp['name'] = name
            clusterNeuronList.append(temp)
            jj = ii
            if ii == len(clusterSorted)-1:
                with open((dirName+regionName+'_neuronList_cluster_{:0>3d}.json').format(tag), 'w') as result_file:
                    json.dump(clusterNeuronList, result_file) 
                neuronvis.addNeuronByList(clusterNeuronList,mirrorToRight=False,color=colormap[colorIndex])                
                colorIndex = (colorIndex+1) % len(colormap)
                neuronvis.addRegion(regionName,regionColor)
                neuronvis.render.setLineWidth(1)
                neuronvis.render.setBackgroundColor([1,1,1])
                neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
                neuronvis.render.savepng((dirName+regionName+'_cluster_{:0>3d}_dorsal.png').format(tag))
                neuronvis.render.setLookAt(eye=(0,0,-20000),center=(0,0,0),up=(-1,0,0)) # left
                neuronvis.render.savepng((dirName+regionName+'_cluster_{:0>3d}_left.png').format(tag))
                neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
                neuronvis.render.savepng((dirName+regionName+'_cluster_{:0>3d}_posterior.png').format(tag))
                neuronvis.clear() 
        else:
            with open((dirName+regionName+'_neuronList_cluster_{:0>3d}.json').format(tag), 'w') as result_file:
                json.dump(clusterNeuronList, result_file)   
            neuronvis.addNeuronByList(clusterNeuronList,mirrorToRight=False,color=colormap[colorIndex])                
            colorIndex = (colorIndex+1) % len(colormap)
            neuronvis.addRegion(regionName,regionColor)
            neuronvis.render.setLineWidth(1)
            neuronvis.render.setBackgroundColor([1,1,1])
            neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
            neuronvis.render.savepng((dirName+regionName+'_cluster_{:0>3d}_dorsal.png').format(tag))
            neuronvis.render.setLookAt(eye=(0,0,-20000),center=(0,0,0),up=(-1,0,0)) # left
            neuronvis.render.savepng((dirName+regionName+'_cluster_{:0>3d}_left.png').format(tag))
            neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
            neuronvis.render.savepng((dirName+regionName+'_cluster_{:0>3d}_posterior.png').format(tag))
            neuronvis.clear() 
            jj += 1
            break
neuronvis.render.closeWindow()

# In[6-1] show neuron in TH
clusterSorted = cluster_.sort_values()
neuronvis = nv.neuronVis((800,600))
colorIndex = 0
# colormap = [ [(0.7, 0, 0)], [(0, 0.7, 0)], [(0, 0, 0.7)],
#     [(0.7,0.7, 0)], [(0, 0.7, 0.7)], [(0.7, 0, 0.7)], [(0.3, 0.3, 0.3)] ]
jj = 0
for tag in tqdm(clusterTag):
    clusterNeuronList =[]
    for ii in tqdm(range(jj,len(clusterSorted))):
        print(ii)
        if clusterSorted[ii] == tag:
            sampleid, name = clusterSorted.index[ii].split('-')
            temp = {}
            temp['sampleid'] = sampleid
            temp['name'] = name
            clusterNeuronList.append(temp)
            jj = ii
            if ii == len(clusterSorted)-1:
                with open((dirName+regionName+'_neuronList_cluster_{:0>3d}.json').format(tag), 'w') as result_file:
                    json.dump(clusterNeuronList, result_file) 
                re.setRegion(regionName=[], regionColor=[])
                for neuron in tqdm(clusterNeuronList[:]):
                    pngName = neuronList_ID[ii]
                    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
                    edges = []
                    for edge in tree.edges:
                        if edge.data[0].type == 3:
                            continue
                        edge_ = SwcLoader.Edge()
                        for p in edge.data:
                            x = int(p.x/10); y = int(p.y/10); z = int(p.z/10)
                            if x >= allBr.shape[0] or y >= allBr.shape[1] or z >= allBr.shape[2]:
                                continue
                            if allBr[x,y,z] == 1:
                                edge_.addPoint(p)
                            else:
                                if edge_.data:
                                    edges.append(edge_)
                                edge_ = SwcLoader.Edge()
                        if edge_.data:
                            edges.append(edge_)
                    if edges:   
                        re.buildNeuron(edges,somaHide=True)
                        neuronvis = re.renderEdges(lineWidth=1,color=colormap[colorIndex],somaColor=[1,1,1],
                                                   backgroundColor=[1,1,1],clearRoot=True,axis_=False,neuronvis=neuronvis)
                               
                colorIndex = (colorIndex+1) % len(colormap)
                neuronvis.addRegion(regionName,regionColor)
                neuronvis.render.setLookAt(eye=(0,-10000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
                neuronvis.render.savepng((dirName+regionName+'_cluster_{:0>3d}_inTH_dorsal.png').format(tag))
                neuronvis.render.setLookAt(eye=(0,0,-10000),center=(0,0,0),up=(-1,0,0)) # left
                neuronvis.render.savepng((dirName+regionName+'_cluster_{:0>3d}_inTH_left.png').format(tag))
                neuronvis.render.setLookAt(eye=(10000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
                neuronvis.render.savepng((dirName+regionName+'_cluster_{:0>3d}_inTH_posterior.png').format(tag))
                neuronvis.clear() 
        else:
            with open((dirName+regionName+'_neuronList_cluster_{:0>3d}.json').format(tag), 'w') as result_file:
                json.dump(clusterNeuronList, result_file) 
            re.setRegion(regionName=[], regionColor=[])  
            for neuron in tqdm(clusterNeuronList[:]):
                pngName = neuronList_ID[ii]
                tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
                edges = []
                for edge in tree.edges:
                    if edge.data[0].type == 3:
                        continue
                    edge_ = SwcLoader.Edge()
                    for p in edge.data:
                        x = int(p.x/10); y = int(p.y/10); z = int(p.z/10)
                        if x >= allBr.shape[0] or y >= allBr.shape[1] or z >= allBr.shape[2]:
                            continue
                        if allBr[x,y,z] == 1:
                            edge_.addPoint(p)
                        else:
                            if edge_.data:
                                edges.append(edge_)
                            edge_ = SwcLoader.Edge()
                    if edge_.data:
                        edges.append(edge_)
                if edges:   
                    re.buildNeuron(edges,somaHide=True)
                    neuronvis = re.renderEdges(lineWidth=1,color=colormap[colorIndex],somaColor=[1,1,1],
                                               backgroundColor=[1,1,1],clearRoot=True,axis_=False,neuronvis=neuronvis)
                           
            colorIndex = (colorIndex+1) % len(colormap)
            neuronvis.addRegion(regionName,regionColor)
            neuronvis.render.setLookAt(eye=(0,-10000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
            neuronvis.render.savepng((dirName+regionName+'_cluster_{:0>3d}_inTH_dorsal.png').format(tag))
            neuronvis.render.setLookAt(eye=(0,0,-10000),center=(0,0,0),up=(-1,0,0)) # left
            neuronvis.render.savepng((dirName+regionName+'_cluster_{:0>3d}_inTH_left.png').format(tag))
            neuronvis.render.setLookAt(eye=(10000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
            neuronvis.render.savepng((dirName+regionName+'_cluster_{:0>3d}_inTH_posterior.png').format(tag))
            neuronvis.clear() 
            jj += 1
            break
neuronvis.render.closeWindow()

# In[7] terminal distribution
# pa.getParentbr(subbrUnique_=sub)
# clusterTag = [0,1,2,3,4,5]
dfAllMean1 = pd.DataFrame()
for tag in clusterTag:
    with open((dirName+regionName+'_neuronList_cluster_{:0>3d}.json').format(tag), 'r') as result_file:
        neuronList_ = json.load(result_file)   
        print(len(neuronList_))
    df1 = pa.getTargetProperty(neuronList=neuronList_, prop_='terminal')  
    name_ = 'dfCluster '+'{:0>2d}'.format(tag)
    locals()[name_] = df1   
    dfMean = np.mean(df1,axis=1)
    dfMean = pd.DataFrame(dfMean)
    dfMean.columns = [name_[2:]]
    dfAllMean1[name_[2:]] = dfMean[name_[2:]]
dfAllMean1['Parent'] = pa.parentbrIpsi + pa.parentbrContra
dfAllMean = dfAllMean1.iloc[::-1]
parent_ = dfAllMean.pop('Parent')

# In[7-1]
fig = plt.figure(figsize=[6,8])
ax = plt.axes((0.2,0.1,0.6,0.88))
scatter_ = ax.scatter(np.asarray([range(dfAllMean.shape[1])]*dfAllMean.shape[0]),
                      np.asarray([range(dfAllMean.shape[0])]*dfAllMean.shape[1]).T,
                      s = dfAllMean[dfAllMean>1].fillna(0))

plt.xticks(ticks=range(dfAllMean.shape[1]),labels=dfAllMean.columns,rotation=30)
plt.yticks(ticks=range(dfAllMean.shape[0]),labels=dfAllMean.index)
plt.xlim([0-0.5,dfAllMean.shape[1]-0.5])
plt.ylim([0-1,dfAllMean.shape[0]])
ax.plot([0-0.5,dfAllMean.shape[1]-0.5],[dfAllMean.shape[0]/2-0.5,dfAllMean.shape[0]/2-0.5],'--')

# In[7-2] br shade
layerName = []
for ln in pa.parentbrUnique[::-1]:
    layerName.append(ln+'-contra')
for ln in pa.parentbrUnique[::-1]:
    layerName.append(ln+'-ipsi')
# layerName_ = pa.parentbrIpsi + pa.parentbrContra
layerName_ = list(parent_)
fontsize = 10
ii = 0
ymin = 0 - 0.5
tx = ax.get_xlim()[1]*1.02

for ln in layerName[:len(pa.parentbrUnique)]:
    layer = layerName_.index(ln)+layerName_.count(ln)-1+0.5
    ymax = layer
    ymean = (ymin + ymax) / 2    
    if (ii % 2) == 0:
        ax.axhspan(ymin, ymax, color='grey', alpha=0.2, linewidth=0)
    # else:
    #     ax.axhspan(ymin, ymax, color='grey', alpha=0.1, linewidth=0)
    if fontsize>0:
        ax.text(tx, ymean, ln, fontdict={'va':'center', 'ha':'left', 'fontsize':fontsize})    
    ymin = ymax
    ii += 1
    
for ln in layerName[len(pa.parentbrUnique):]:
    layer = layerName_.index(ln)+layerName_.count(ln)-1+0.5
    ymax = layer
    ymean = (ymin + ymax) / 2    
    if (ii % 2) == (len(pa.parentbrUnique) % 2):
        ax.axhspan(ymin, ymax, color='grey', alpha=0.2, linewidth=0)
    # else:
    #     ax.axhspan(ymin, ymax, color='grey', alpha=0.1, linewidth=0)
    if fontsize>0:
        ax.text(tx, ymean, ln, fontdict={'va':'center', 'ha':'left', 'fontsize':fontsize})    
    ymin = ymax
    ii += 1

# ax.legend(*scatter_.legend_elements("sizes",5), loc="upper right", title="Terminal number") #!!!!!!!!!!
# plt.savefig(dirName+regionName+'_terminalNum_scatter.pdf',format='pdf')
# plt.savefig(dirName+regionName+'_terminalNum_scatter.png')