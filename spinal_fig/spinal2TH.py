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
import NeuronProcess 
import nrrd
from skimage import measure,io
import trimesh
import pickle


re = RenderEdges.RenderEdges()
iondata = IONData.IONData()
br = BR.BrainRegion()
br.praseJson()
pa_0 = PA.ProjectionAna()

# In[0-0]
# f = "../spinal_fig/cluster_eachNeuron.csv"
# neuronList_ID = list(pd.read_csv(f)['ID'])
# cluster_ID = list(pd.read_csv(f)['cluster_id'])

f = "../spinal_fig/neuronlist_799.pckl"
with open(f,'rb') as nf:
    neuronList_ID_799 = pickle.load(nf)
f = "../spinal_fig/left_neuronlist.pckl"
with open(f,'rb') as nf:
    neuronList_ID_left_ = pickle.load(nf)
f = "../spinal_fig/cluster_eachNeuron_20230413.pckl"
with open(f,'rb') as nf:
    neuronList_ID = pickle.load(nf)['ID']
    
neuronList_right = []
neuronList_ID_right= []
neuronList_left = []
neuronList_ID_left= []
# popID = []
ii = 0
for n in neuronList_ID:
    if n in neuronList_ID_left_:
        neuronid = {}
        neuronid['sampleid'] = n[:6]
        neuronid['name'] = n[6:]
        neuronList_left.append(neuronid)
        neuronList_ID_left.append(n)
    else:
        neuronid = {}
        neuronid['sampleid'] = n[:6]
        neuronid['name'] = n[6:]
        neuronList_right.append(neuronid)
        neuronList_ID_right.append(n)
    ii += 1
    
# neuronList_ID = [i for num,i in enumerate(neuronList_ID) if num not in popID] 

dataframe = pd.DataFrame()
dataframe['ID'] = neuronList_ID_left
# dataframe['cluster'] = cluster_ID
dataframe['neuron'] =  neuronList_left
# dataframe = dataframe.sort_values(by='cluster',axis=0,ascending=True)
neuronList_ID = list(dataframe['ID'])
# cluster_ID = list(dataframe['cluster'])
neuronList = list(dataframe['neuron'])

def distance_(p1,p2):
    return ((p1.x-p2.x)**2+(p1.y-p2.y)**2+(p1.z-p2.z)**2)**0.5
dirName = '../resource/spinalcord2TH_from_cluster_eachNeuron_20230413/leftSoma/'
if not os.path.exists(dirName):
    os.mkdir(dirName)    
    
# In[0]
pa = copy.deepcopy(pa_0)
prop_ =  'project'
regionName = 'TH'
regionColor = [1,1,1]
side = 'contra'#'bilateral'
ipsi = False
somaSide='left'
thresholdNum = 0
thresholdLen = 0 # in mm
pa.setTargetRegion(regionName=regionName,color=regionColor)
# nList = pa.getNeuronList(neuronList=neuronList,checkSwc=False,side=side,thresholdNum=thresholdNum,prop_=prop_,somaSide=somaSide)

# In[0-1] show axon in TH
re.setRegion(regionName,regionColor)
allBr = re.getRegionMask()

# In[0-1-2]
# neuron = nList[192:193][0]
# pngName = neuron['sampleid'] + neuron['name']
# tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
# newNeuronTree = NeuronProcess.UpSampleFromNeuronTree(tree,space=20)
# edges = re.tree2edges(newNeuronTree,side='left')
# if edges:   
#     re.buildTree(edges,somaHide=True)
#     neuronvis = re.renderTree(lineWidth=2,color=[0,0.5,0],somaColor=[1,1,1],
#                                backgroundColor=[1,1,1],clearRoot=True,axis_=False,neuronvis=[])
#     re.render3D()
#     re.save3View(dirName, pngName)
#     neuronvis.render.closeWindow()

# In[0-1-1]
ii = 0
for neuron in tqdm(neuronList[:]):
    pngName = neuronList_ID[ii]
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    edges = re.tree2edges(tree,side='bilateral')
    if edges:   
        re.buildTree(edges,somaHide=True)
        neuronvis = re.renderTree(lineWidth=2,color=[0,0.5,0],somaColor=[1,1,1],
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
    neuronvis.render.setLineWidth(10)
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

# In[2] cluster in TH
pa.getTargetRegion(neuronList=nList, st_level=9,root='TH',higherLevel=True)
df = pa.getTargetProperty(neuronList=nList, prop_=prop_,somaSide=somaSide)  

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
# nndf = copy.deepcopy(ndf)
nndf = ndf.iloc[int(df.shape[0]/2):,:] # get contraqian
nndf.set_index(pd.Index(pa.subbrUnique_),inplace=True, drop=True)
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
                   row_colors=c_parent)

species = pd.Series(data = c_parent)
lut = dict(zip(pd.Series(pa.parentbrUnique).unique(), species.unique()))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Parent',
           bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
fig = g.fig
fig.savefig(dirName+regionName+'clusterHeatmap_parentLegend.pdf',format='pdf')

# species = pd.Series(data = c_cluster)
# lut = dict(sorted(zip(pd.Series(cluster_).unique(), species.unique())))
# handles = [Patch(facecolor=lut[Key]) for Key in lut]
# plt.legend(handles, lut, title='Cluster',
#             bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
# fig = g.fig
# fig.savefig(dirName+regionName+'clusterHeatmap_clusterLegend.pdf',format='pdf')

# In[6] project region num
nnndf = copy.deepcopy(nndf)
nnndf[nnndf<np.log2(thresholdLen+1)] = 0 # remove < thresholdLen mm
nnndf = nnndf.sort_values(by='VPL',ascending=False,axis = 1)
nnndf = nnndf.sort_values(by='PO',ascending=False,axis = 1)
brNum = nndf.shape[0]
missBrNum = (nnndf == 0).astype(int).sum(axis=0)
targetBrNum = brNum - missBrNum
data = pd.DataFrame(targetBrNum)
data.columns = ['Num']

fig1 = plt.figure()
ax1 = fig1.add_subplot(1, 1, 1)  
ax1 = sns.histplot(data=targetBrNum,bins=list(range(0,11,1)),kde=False)
ax1.set_xlabel("Number of brain region")
plt.savefig(dirName+regionName+'_brNum_distribution1.pdf',format='pdf')
plt.savefig(dirName+regionName+'_brNum_distribution1.png')

# In[6-1]
sampleid = '211193'; neuronid = '013.swc'
neuronvis = nv.neuronVis((800,600))
neuronvis.addNeuronByID(sampleid,neuronid,color=[(1,0,1)],dendriteHide=True)
# neuronvis.addRegion('PO',[(0,1,0)])
neuronvis.addRegion('VPL',[(0,0,1)])
# neuronvis.addRegion('PO',[(0,1,0)])
# neuronvis.addRegion('MD',[(0,1,0)])
# neuronvis.addRegion('PF',[(0,1,1)])
neuronvis.render.setLineWidth(2)
neuronvis.render.setBackgroundColor([1,1,1])
neuronvis.clear(root=True,neurons=False,regions=False)
neuronvis.render.run()
neuronvis.render.savepng((dirName+'_{}_{}.png').format(sampleid,neuronid))
neuronvis.render.closeWindow()


# In[3] show clustered neuron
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
                neuronvis.addRegion(regionName,[0.5,0.5,0.5])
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
            neuronvis.addRegion(regionName,[0.5,0.5,0.5])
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

# In[3-1] show clustered neuron in TH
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
                    edges = re.tree2edges(tree,side='bilateral')
                    if edges:   
                        re.buildTree(edges,somaHide=True)
                        neuronvis = re.renderTree(lineWidth=1,color=colormap[colorIndex],somaColor=[1,1,1],
                                                   backgroundColor=[1,1,1],clearRoot=True,axis_=False,neuronvis=neuronvis)
                               
                colorIndex = (colorIndex+1) % len(colormap)
                neuronvis.addRegion(regionName,[0.9,0.9,0.9])
                neuronvis.render.setLookAt(eye=(0,-10000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
                neuronvis.render.savepng((dirName+regionName+'_cluster_{:0>3d}_inBiTH_dorsal.png').format(tag))
                neuronvis.render.setLookAt(eye=(0,0,-10000),center=(0,0,0),up=(-1,0,0)) # left
                neuronvis.render.savepng((dirName+regionName+'_cluster_{:0>3d}_inBiTH_left.png').format(tag))
                neuronvis.render.setLookAt(eye=(10000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
                neuronvis.render.savepng((dirName+regionName+'_cluster_{:0>3d}_inBiTH_posterior.png').format(tag))
                neuronvis.clear() 
        else:
            with open((dirName+regionName+'_neuronList_cluster_{:0>3d}.json').format(tag), 'w') as result_file:
                json.dump(clusterNeuronList, result_file) 
            re.setRegion(regionName=[], regionColor=[])  
            for neuron in tqdm(clusterNeuronList[:]):
                pngName = neuronList_ID[ii]
                tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
                edges = re.tree2edges(tree,side='bilateral')
                if edges:   
                    re.buildTree(edges,somaHide=True)
                    neuronvis = re.renderTree(lineWidth=1,color=colormap[colorIndex],somaColor=[1,1,1],
                                               backgroundColor=[1,1,1],clearRoot=True,axis_=False,neuronvis=neuronvis)
                           
            colorIndex = (colorIndex+1) % len(colormap)
            neuronvis.addRegion(regionName,[0.9,0.9,0.9])
            neuronvis.render.setLookAt(eye=(0,-10000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
            neuronvis.render.savepng((dirName+regionName+'_cluster_{:0>3d}_inBiTH_dorsal.png').format(tag))
            neuronvis.render.setLookAt(eye=(0,0,-10000),center=(0,0,0),up=(-1,0,0)) # left
            neuronvis.render.savepng((dirName+regionName+'_cluster_{:0>3d}_inBiTH_left.png').format(tag))
            neuronvis.render.setLookAt(eye=(10000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
            neuronvis.render.savepng((dirName+regionName+'_cluster_{:0>3d}_inBiTH_posterior.png').format(tag))
            neuronvis.clear() 
            jj += 1
            break
neuronvis.render.closeWindow()

# In[4] terminal distribution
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

# In[4-1]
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

# In[4-2] br shade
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

# In[5] get occupy volume in TH
occupyVolume_ = []
axonLength_ = []
# regionList = pa.parentbrUnique
# regionList = ['VPL','VPM','PO','VM']
regionList = ['VAL','SPFp','VPLpc','VPMpc','SPA','SPFm','PoT','MGm','MGv','PF','RT',
              'CL','MD','PCN','Eth','LP','RE','POL','LD','LGv','PIL','SGN','IntG','VPL','VPM','PO','VM']
# regionList = ['SPFp','VPMpc','MD','PIL']
# In[5_] get occupy volume in TH
for regionName in tqdm(regionList): 
    br1= br.getRegion(regionName)
    re.setRegion(regionName,regionColor)
    allBr = re.getRegionMask() # left mask only
    #In[5-0-0]
    occupyVolume = []
    axonLength = []
    nList_ = []
    # for neuron in tqdm(nList[:]):
    for neuron in tqdm(neuronList[:]):
        #In[5-0-0]
        # neuron = nList_[107]
        # pa.setProperty(neuron, prop_)
        # ipsi,contra = pa.getPropertyBiRegion(regionName,somaSide=somaSide)
        # axonLength.append(contra)    
        neuronTree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
        #In[5-0-0]
        # neuronTree = iondata.getNeuronTreeByID('211191', '003.swc')
        objName = dirName+regionName+'_occupy_Volume_{}-{}.obj'.format(neuron['sampleid'], neuron['name'])
        neuronT = neuronTree
        neuronT.dendriteHide=True
        # NeuronProcess.CalculateBranchMaxDepth(neuronT)
        # #In[5-0-0]
        # maxDepthRatio = 0.5 # (0:1)
        # # deapthThres = neuronT.rootAxonEdge.maxDepth*maxDepthRatio
        # # deapthThres = 4 # other branch including 4 3,2,1,0
        # deapthThres = min([100,neuronT.rootAxonEdge.maxDepth*maxDepthRatio])
        # mainbranch=[]
        # otherBranch = []
        # # if neuronT.rootAxonEdge is None:
        # #     continue
        # for edge in neuronT.edges:
        #     if edge.maxDepth>deapthThres or edge.maxLength>neuronT.rootAxonEdge.maxLength*0.1:
        #         edge.order=0
        #         mainbranch.append(edge)
        #     else:
        #         otherBranch.append(edge)
        # newneuron=SwcLoader.NeuronTree()
        # if len(mainbranch):
        #     newneuron.edges= otherBranch
        #     newneuron.rootAxonEdge = neuronT.rootAxonEdge
        #     newneuron.root=neuronT.root
        #     newneuron.dendriteHide=True
        # neuronvis = nv.neuronVis((800,600))
        # neuronvis.addNeuronTree(newneuron,'otherBranch',[(0,1,0)],depthIntensity=False,somaHide=True)
        # neuronvis.addNeuronTree(neuronT,'neuron',[(1,0,0)],depthIntensity=False)
        # neuronvis.addRegion(regionName,regionColor)
        # neuronvis.render.setBackgroundColor([1,1,1])
        # neuronvis.render.setLineWidth(2)
        # neuronvis.render.setLookAt(eye=(0,-30000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
        # neuronvis.render.savepng((dirName+'mainBranch_{}_dorsal.png').format(objName.split('/')[-1]))
        # neuronvis.render.setLookAt(eye=(0,0,-30000),center=(0,0,0),up=(-1,0,0)) # left
        # neuronvis.render.savepng((dirName+'mainBranch_{}_left.png').format(objName.split('/')[-1]))
        # neuronvis.render.setLookAt(eye=(30000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
        # neuronvis.render.savepng((dirName+'mainBranch_{}_posterior.png').format(objName.split('/')[-1]))
        # # neuronvis.render.run()
        # neuronvis.render.closeWindow()
        axonInLen_ = 0
        rootz = int(neuronT.root.z/10)
        for edge in neuronT.edges:
            pointsin = []
            axonInLen = 0
            for point in edge.data:
                # z=int(point.z/10) # left
                z=allBr.shape[2]*2-int(point.z/10) # right
                # if ipsi:
                #     z=int(point.z/10) if allBr.shape[2]>rootz else allBr.shape[2]*2-int(point.z/10) # ipsi
                # else:
                #     z=int(point.z/10) if allBr.shape[2]<rootz else allBr.shape[2]*2-int(point.z/10) # contra
                if int(point.x/10) >= allBr.shape[0] or int(point.y/10) >= allBr.shape[1] or z >= allBr.shape[2] or point.type == 3:
                    continue 
                if allBr[int(point.x/10),int(point.y/10),z]:
                    if pointsin != []:
                        axonInLen += distance_(pointsin[-1],point)
                    pointsin.append(point)
            axonInLen_ += axonInLen
        if axonInLen_ > thresholdLen*1000:
            axonLength.append(axonInLen_)
            nList_.append(neuron)
        else:
            axonLength.append(0)
            occupyVolume.append(0)
            continue
        #In[5-0-1]
        newNeuron1 = NeuronProcess.UpSampleFromNeuronTree(neuronT,space=10)
        v,mask = NeuronProcess.getOccupyVolume(newNeuron1,br1,occupyRange=20,ipsi=ipsi,somaSide=somaSide)
        occupyVolume.append(v)
        # # mask[mask==1] = 255
        # # nrrd.write(dirName+regionName+'_occupy_Volume_{}-{}.nrrd'.format(neuron['sampleid'], neuron['name']),mask)
        # verts,faces,_,_ = measure.marching_cubes(mask,0,method='lorensen',spacing=(10,10,10))
        # mesh = trimesh.Trimesh(vertices=verts,faces=faces)
        # mesh.export(objName)
        #In[5-0-2]
    occupyVolume_.append(occupyVolume)
    axonLength_.append(axonLength)
with open((dirName+'occupyVolume_axonLength_regionList.pkl'), 'wb') as result_file:
    pickle.dump((occupyVolume_,axonLength_,regionList), result_file) 
# # In[5__] get occupy volume in TH
df_v = pd.DataFrame()
df_v['ID'] = dataframe['ID']
# df_v['cluster'] = dataframe['cluster']
df_l = copy.deepcopy(df_v)
df_d = copy.deepcopy(df_v)
ii = 0
for regionName in tqdm(regionList):    
    occupyVolume = occupyVolume_[ii]
    axonLength = axonLength_[ii]
    axonDensity = np.asarray(axonLength) / np.asarray(occupyVolume)
    axonDensity[np.isinf(axonDensity)] = None
    # maxV_index = np.where(occupyVolume == np.nanmax(np.asanyarray(occupyVolume)))[0]
    # maxD_index = np.where(axonDensity == np.nanmax(np.asanyarray(axonDensity)))[0]
    
    # # In[5-0] show mask obj in neuronvis
    # neuronvis = nv.neuronVis((800,600))
    # neuronvis.addRegion(regionName,regionColor)
    # neuronvis.addRegion(name=None,color=[(0,0.7,0)],regionFileName=objName)
    # neuronvis.render.setBackgroundColor([1,1,1])
    # neuronvis.clear(root=True,regions=False)
    # neuronvis.render.setLookAt(eye=(0,-10000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
    # neuronvis.render.savepng((dirName+'{}_dorsal.png').format(objName.split('/')[-1]))
    # neuronvis.render.setLookAt(eye=(0,0,-10000),center=(0,0,0),up=(-1,0,0)) # left
    # neuronvis.render.savepng((dirName+'{}_left.png').format(objName.split('/')[-1]))
    # neuronvis.render.setLookAt(eye=(10000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
    # neuronvis.render.savepng((dirName+'{}_posterior.png').format(objName.split('/')[-1]))
    # neuronvis.render.run()
    # neuronvis.render.closeWindow()
    
    #In[5-1]
    dataframe['Volume'] = occupyVolume
    dataframe['Length'] = axonLength
    dataframe['Axon density'] = axonDensity
    dataframe.replace(0, np.nan, inplace=True)
    df_v[regionName] = dataframe['Volume']
    df_l[regionName] = dataframe['Length']
    df_d[regionName] = dataframe['Axon density']
#In[5-1]
# clusterTag_ = sorted(set(cluster_ID))
# for clusterTag in clusterTag_:
    clusterTag = 'All cluster'
    data = pd.DataFrame()
    data['Volume'] = dataframe['Volume']#[dataframe['cluster']==clusterTag]
    data['Length'] = dataframe['Length']#[dataframe['cluster']==clusterTag]
    data['Axon density'] = dataframe['Axon density']*1e3#[dataframe['cluster']==clusterTag]*1e3 # in 1e-3 um^-2
    #In[5-1-0]
    fig1 = plt.figure()
    ax1 = fig1.add_subplot(1, 1, 1)  
    # ax1 = sns.kdeplot(data=data,x='Volume')
    binNum = 25
    ax1 = sns.histplot(data=data,x='Volume',bins=range(0,int(8*1e7),int((8*1e7)/binNum)),kde=True)
    ax1.set_xlabel("Volume ($\mu$m$^3$)")
    ax1.set_ylabel("Number of neurons")
    ax1.set_xlim([0,7*1e7])
    ax1.set_ylim([0,70])
    # ax1.invert_yaxis()    
    ax1.set_title(('{}_in_{}').format(clusterTag,regionName))
    plt.savefig((dirName+regionName+'_occupy_Volume_{}_num{:0>3d}.pdf').format(clusterTag,data.shape[0]),format='pdf')
    plt.savefig((dirName+regionName+'_occupy_Volume_{}_num{:0>3d}.png').format(clusterTag,data.shape[0]))
    # # In[5-1-1]
    # fig1 = plt.figure()
    # ax1 = fig1.add_subplot(1, 1, 1)  
    # # ax1 = sns.kdeplot(data=data,x='Volume')
    # meanV = 6460000
    # ax1 = sns.histplot(data=data,x='Volume',bins=range(0,int(0.3*1e8),meanV),kde=True)
    # ax1.set_xlabel("Volume ($\mu$m$^3$)")  
    # ax1.set_xlim([0,0.3*1e8])
    # # ax1.invert_yaxis()    
    # ax1.set_title('Axon in '+regionName)
    # plt.savefig(dirName+regionName+'_occupy_Volume_1.pdf',format='pdf')
    # plt.savefig(dirName+regionName+'_occupy_Volume_1.png')
    #In[5-2]
    fig2 = plt.figure()
    ax2 = fig2.add_subplot(1, 1, 1)  
    binNum = 40
    ax2 = sns.histplot(data=data,x='Axon density',bins=np.asanyarray(range(0,int(2*1e3),int((2*1e3)/binNum)))/1e3,kde=True)
    ax2.set_xlabel("Axon density ($\mu$m$^-$$^2$)")  
    ax2.set_ylabel("Number of neurons")
    ax2.set_xlim([0.400,1.5])
    ax2.set_ylim([0,70])
    ax2.set_title(('{}_in_{}').format(clusterTag,regionName))
    plt.savefig((dirName+regionName+'_axon_density_{}_num{:0>3d}.pdf').format(clusterTag,data.shape[0]),format='pdf')
    plt.savefig((dirName+regionName+'_axon_density_{}_num{:0>3d}.png').format(clusterTag,data.shape[0]))
    ii += 1
df_v.to_csv((dirName+'occupy_Volume_rm{:0>3d}mm_right.csv').format(thresholdLen))
df_l.to_csv((dirName+'axon_Length_rm{:0>3d}mm_right.csv').format(thresholdLen))
df_d.to_csv((dirName+'axon_Density_rm{:0>3d}mm_right.csv').format(thresholdLen))
# In[7] dendrite of VP cell
f = "../spinal_fig/cluster_eachNeuron_TH.csv"
neuronList_ID = list(pd.read_csv(f)['ID'])
neuronList = []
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
    neuronList.append(neuronid)
    ii += 1
    
neuronList_ID = [i for num,i in enumerate(neuronList_ID) if num not in popID]
dirName = '../resource/spinalcord_LAT_1/'
if not os.path.exists(dirName):
    os.mkdir(dirName)    
    
pa = copy.deepcopy(pa_0)
pa.setSourceRegion(regionName=regionName,color=regionColor)
nList = pa.getNeuronList(neuronList=neuronList,checkSwc=False,thresholdNum=thresholdNum,prop_=prop_)

# In[7-1]
for neuron in tqdm(nList[:]):
    objName = dirName+regionName+'_occupy_Volume_{}-{}.obj'.format(neuron['sampleid'], neuron['name'])
    neuronvis = nv.neuronVis((800,600))
    neuronvis.addNeuronByID(neuron['sampleid'], neuron['name'],color=[(1,0,0)],somaHide=True,axonHide=True)
    neuronvis.addRegion(regionName,regionColor)
    neuronvis.render.setBackgroundColor([1,1,1])
    neuronvis.render.setLineWidth(1)
    neuronvis.clear(root=True,neurons=False,regions=False)
    neuronvis.render.setLookAt(eye=(0,-10000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
    neuronvis.render.savepng((dirName+'mainBranch_{}_dorsal.png').format(objName.split('/')[-1]))
    neuronvis.render.setLookAt(eye=(0,0,-10000),center=(0,0,0),up=(-1,0,0)) # left
    neuronvis.render.savepng((dirName+'mainBranch_{}_left.png').format(objName.split('/')[-1]))
    neuronvis.render.setLookAt(eye=(10000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
    neuronvis.render.savepng((dirName+'mainBranch_{}_posterior.png').format(objName.split('/')[-1]))
    # neuronvis.render.run()
    neuronvis.render.closeWindow()
# In[7-2]
objName = dirName+regionName+'_occupy_Volume_{}-{}.obj'.format(0, 5)
neuronvis = nv.neuronVis((800,600))
neuronvis.addNeuronByList(nList[0:5],color=[(1,0,0)],somaHide=True,axonHide=True)
neuronvis.addRegion(regionName,[(1,1,1)])
neuronvis.render.setBackgroundColor([1,1,1])
neuronvis.render.setLineWidth(1)
neuronvis.clear(root=True,neurons=False,regions=False)
neuronvis.render.setLookAt(eye=(0,-10000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
neuronvis.render.savepng((dirName+'mainBranch_{}_dorsal.png').format(objName.split('/')[-1]))
neuronvis.render.setLookAt(eye=(0,0,-10000),center=(0,0,0),up=(-1,0,0)) # left
neuronvis.render.savepng((dirName+'mainBranch_{}_left.png').format(objName.split('/')[-1]))
neuronvis.render.setLookAt(eye=(10000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
neuronvis.render.savepng((dirName+'mainBranch_{}_posterior.png').format(objName.split('/')[-1]))
# neuronvis.render.run()
neuronvis.render.closeWindow()
# In[8] get dendrite occupy volume
# regionName = 'VP'
br1= br.getRegion(regionName)
# In[8-0-0]
occupyVolume = []
axonLength = []
nList_ = []
for neuron in tqdm(nList[:]):
# for neuron in tqdm(neuronList[:]):
    # neuron = nList[192]
    neuronTree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])    
    #In[7-0-0]
    # neuronTree = iondata.getNeuronTreeByID('211191', '003.swc')
    objName = dirName+regionName+'_occupy_Volume_{}-{}.obj'.format(neuron['sampleid'], neuron['name'])
    neuronT = neuronTree
    neuronT.dendriteHide=False    
    #In[8-0-0]    
    dendrite = []
    for edge in neuronT.edges:
        if edge.data[0].type == 3:
            dendrite.append(edge)
    newneuron=SwcLoader.NeuronTree()
    if len(dendrite):
        newneuron.edges= dendrite
        newneuron.root=neuronT.root
        newneuron.dendriteHide=False
    # neuronvis = nv.neuronVis((800,600))
    # neuronvis.addNeuronTree(newneuron,'dendrite',[(1,0,0)],depthIntensity=False,somaHide=True)
    # neuronvis.addRegion(regionName,regionColor)
    # neuronvis.render.setBackgroundColor([1,1,1])
    # neuronvis.render.setLineWidth(1)
    # # neuronvis.render.setLookAt(eye=(0,-30000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
    # # neuronvis.render.savepng((dirName+'mainBranch_{}_dorsal.png').format(objName.split('/')[-1]))
    # # neuronvis.render.setLookAt(eye=(0,0,-30000),center=(0,0,0),up=(-1,0,0)) # left
    # # neuronvis.render.savepng((dirName+'mainBranch_{}_left.png').format(objName.split('/')[-1]))
    # # neuronvis.render.setLookAt(eye=(30000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
    # # neuronvis.render.savepng((dirName+'mainBranch_{}_posterior.png').format(objName.split('/')[-1]))
    # neuronvis.render.run()
    # neuronvis.render.closeWindow()
    #In[8-0-1]
    newNeuron1 = NeuronProcess.UpSampleFromNeuronTree(newneuron,space=10)
    v,mask = NeuronProcess.getOccupyVolume(newNeuron1,br1,occupyRange=20,ipsi=False,somaSide=somaSide)
    occupyVolume.append(v)
    # # mask[mask==1] = 255
    # # nrrd.write(dirName+regionName+'_occupy_Volume_{}-{}.nrrd'.format(neuron['sampleid'], neuron['name']),mask)
    # verts,faces,_,_ = measure.marching_cubes(mask,0,method='lorensen',spacing=(10,10,10))
    # mesh = trimesh.Trimesh(vertices=verts,faces=faces)
    # mesh.export(objName)

# In[8-1]
occupyVolume_mean = np.nanmean(np.asarray(occupyVolume))
occupyVolume_std = np.nanstd(np.asarray(occupyVolume))
occupyVolume_median = np.nanmedian(np.asarray(occupyVolume))
with open((dirName+regionName+'_occupyVolume_{:0>3d}neurons.json').format(len(occupyVolume)), 'w') as result_file:
    json.dump((occupyVolume_mean,occupyVolume_std,occupyVolume_median), result_file) 

# In[9] VPL vs PO
f = '../resource/spinalcord2TH_fromSpinalcordClassfication_4/keepMainBranch/axon_Density_rm001mm_left.csv'
density_ = pd.read_csv(f)
df = pd.DataFrame()
df['VPL'] = density_['VPL']
df['PO'] = density_['PO']
df = df.set_index(density_['ID'])
df = df.fillna(0)
ndf = df.loc[~(df==0).all(axis=1)] # remove all 0 row

# In[9-0]
ndf = ndf.sort_values(by=['PO','VPL'],ascending=False,axis = 0)
fig = plt.figure(figsize=(0.8, 4), dpi=400)
sns.heatmap(ndf*1000,cmap='coolwarm',yticklabels='')
plt.savefig('../resource/spinalcord2TH_fromSpinalcordClassfication_4/keepMainBranch/axon_Density_PO_VPL.pdf',format='pdf')

# In[9-1]
ndf = ndf.sort_values(by=['VPL','PO'],ascending=False,axis = 0)
fig = plt.figure(figsize=(0.8, 4), dpi=400)
sns.heatmap(ndf*1000,cmap='coolwarm',yticklabels='')
plt.savefig('../resource/spinalcord2TH_fromSpinalcordClassfication_4/keepMainBranch/axon_Density_VPL_PO.pdf',format='pdf')

# In[10] VPL
f = '../resource/spinalcord2TH_fromSpinalcordClassfication_4/keepMainBranch/axon_Density_rm001mm_left.csv'
density_ = pd.read_csv(f)
f = '../resource/spinalcord2TH_fromSpinalcordClassfication_4/keepMainBranch/occupy_Volume_rm001mm_left.csv'
volume_ = pd.read_csv(f)
f = '../resource/spinalcord2TH_fromSpinalcordClassfication_4/keepMainBranch/axon_Length_rm001mm_left.csv'
length_ = pd.read_csv(f)
df = pd.DataFrame()
df['Volume'] = volume_['VPL']
df['Length'] = length_['VPL']
df['Density'] = density_['VPL']
df = df.sort_values(by=['Volume'],ascending=False,axis=0)





