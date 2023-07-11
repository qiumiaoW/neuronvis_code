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
import SwcLoader
import IONData
iondata = IONData.IONData()
import RenderEdges
re = RenderEdges.RenderEdges()
from tqdm import tqdm
from sklearn.decomposition import PCA


layer = [120, 400, 570, 850, 1200] # in micron, SS results employing ../neuronVis/LayerThickness.py
layerName = ['L1','L2/3','L4','L5','L6']

# In[0-0]
pa = copy.deepcopy(pa_0)
# regionNameColor = ['SS',[0,0,1]]
regionNameColor_s = pa.setSourceRegion('SSp',color = [1, 0, 1])
regionNameColor_t = pa.setTargetRegion('SSs',color = [0, 1, 0])
thresholdNum = 5
# In[0]
neuronList = pa.getNeuronList(checkSwc=False,side='ipsi',thresholdNum=thresholdNum,prop_='terminal')

# In[0-1]
# dirName = '../resource/SS_2_VIS/'
dirName = '../resource/'+regionNameColor_s[0]+'_2_'+regionNameColor_t[0]+'_20230707/'
if not os.path.exists(dirName):
    os.mkdir(dirName)

# In[1] get depth    
pa.getSomaPosition(neuronList)
pa.getSomaDepth()
endD = pa.getEndDepth()
nList = pa.nList

# In[2] get median depth
endDepthMedian = []
endNum = []
for d in endD:
    endDepthMedian.append(np.median(np.asarray(d)))
    endNum.append(len(d))

somaD = pa.somaDepth
somaD = list(np.asarray(somaD)[np.asarray(endNum)>thresholdNum])
endDepthMedian = list(np.asarray(endDepthMedian)[np.asarray(endNum)>thresholdNum])
nList = list(np.asarray(nList)[np.asarray(endNum)>thresholdNum])
pa.nList = nList
nListID = []
for n in nList:
    nListID.append(n['sampleid']+'_'+n['name'][:-4])

# In[3] plot
fig = plt.figure()
ax = fig.add_subplot(1, 1, 1)  
ax.set_xlabel("Depth of soma ($\mu$m)")
ax.set_ylabel("Median depth of terminals ($\mu$m)")
ax.set_xlim([0,1250])
ax.set_ylim([0,1250])
ax.scatter(somaD, endDepthMedian)
r_value, p_value = pearsonr(somaD, endDepthMedian)
ax.text(1000, 150, ('r = {:.2f}\np = {:.4f}').format(r_value, p_value),\
        fontdict={'va':'center', 'ha':'left', 'fontsize':10}) 
fig.savefig((dirName+'somaD_vs_medianEndD_{:d}neuronds.png').format(len(somaD)))
fig.savefig((dirName+'somaD_vs_medianEndD_{:d}neuronds.pdf').format(len(somaD)),format='pdf')

# In[4] layer analysis
layerTag = []
s_layer123 = []; i_layer123 = []
s_layer4 = []; i_layer4 = []
s_layer5 = []; i_layer5 = []
s_layer6 = []; i_layer6 = []
endNum = []; e_layer1 = []
e_layer23 = []; e_layer4 = []
e_layer5 = []; e_layer6 = []
for ii in range(len(somaD)):
    if somaD[ii] < layer[1]:
        s_layer123.append(somaD[ii])
        i_layer123.append(ii)
        tag = 'Layer 123'
    elif layer[1] <= somaD[ii] < layer[2]:
        s_layer4.append(somaD[ii])
        i_layer4.append(ii)
        tag = 'Layer 4'
    elif layer[2] <= somaD[ii] < layer[3]:
        s_layer5.append(somaD[ii])
        i_layer5.append(ii)
        tag = 'Layer 5'
    elif layer[3] <= somaD[ii]:
        s_layer6.append(somaD[ii])
        i_layer6.append(ii)
        tag = 'Layer 6'
    layerTag.append(tag)
    array_ = np.asarray(endD[ii])
    endNum.append(len(endD[ii]))
    num1 = np.shape(np.where(array_ < layer[0]))[1]
    num23 = np.shape(np.where(array_ < layer[1]))[1]
    num4 = np.shape(np.where(array_ < layer[2]))[1]
    num5 = np.shape(np.where(array_ < layer[3]))[1]
    # num6 = np.shape(np.where(array_ < layer[4]))[1]
    num6 = len(endD[ii])
    e_layer1.append(num1)
    e_layer23.append(num23-num1)
    e_layer4.append(num4-num23)
    e_layer5.append(num5-num4)
    e_layer6.append(num6-num5)
    # np.median(endNum)
    # np.std(endNum)
    # np.percentile(endNum,(25,50,75))
    # counts, bins, _ = plt.hist(endNum,bins=70)
    outLierID = list(np.where(np.asanyarray(endNum)<=5)[0])

# In[5] build date frame
df = pd.DataFrame(0, index=range(8), columns=range(len(somaD)))
df.loc[0] = np.asarray(e_layer1)/endNum
df.loc[1] = np.asarray(e_layer23)/endNum
df.loc[2] = np.asarray(e_layer4)/endNum
df.loc[3] = np.asarray(e_layer5)/endNum
df.loc[4] = np.asarray(e_layer6)/endNum
df.loc[5] = somaD
df.loc[6] = layerTag
df.loc[7] = endNum
df.index = ['Layer 1','Layer 23','Layer 4','Layer 5','Layer 6','Depth of soma',
            'Layer of soma','Number of terminal']
ndf = df.drop(columns=outLierID)
terminalDepthMedian = [i for num,i in enumerate(endDepthMedian) if num not in outLierID]
somaD_ = [i for num,i in enumerate(somaD) if num not in outLierID]
nListID_ = [i for num,i in enumerate(nListID) if num not in outLierID]
nList_ = [i for num,i in enumerate(nList) if num not in outLierID]
ndf.columns = nListID_
dfT = ndf.sort_values(by='Depth of soma',axis = 1).T
somaDepth = dfT.pop('Depth of soma')
somaLayer = dfT.pop('Layer of soma')
terminalNum = dfT.pop('Number of terminal')

# In[3-1] plot
fig = plt.figure()
ax = fig.add_subplot(1, 1, 1)  
ax.set_xlabel("Depth of soma ($\mu$m)")
ax.set_ylabel("Median depth of terminals ($\mu$m)")
ax.set_xlim([0,1250])
ax.set_ylim([0,1250])
ax.scatter(somaD_, terminalDepthMedian)
r_value, p_value = pearsonr(somaD_, terminalDepthMedian)
ax.text(1000, 150, ('r = {:.2f}\np = {:.4f}').format(r_value, p_value),\
        fontdict={'va':'center', 'ha':'left', 'fontsize':10}) 
fig.savefig((dirName+'somaD_vs_medianEndD_{:d}neuronds.png').format(len(nListID_)))
fig.savefig((dirName+'somaD_vs_medianEndD_{:d}neuronds.pdf').format(len(nListID_)),format='pdf')

# In[6] dendrogram
cutTree = 1.5
fig = plt.figure()
Z = hierarchy.linkage(dfT, method='ward', metric='euclidean', optimal_ordering=False)
dn = hierarchy.dendrogram(Z, no_labels=False,color_threshold = cutTree,labels=(dfT.index))
ax = plt.gca()
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right')
sns.despine(trim=True, bottom=True)
ax.set_ylabel("Distance") 
fig.savefig((dirName+'dendrogram_{:d}neuronds.png').format(len(nListID_)))
fig.savefig((dirName+'dendrogram_{:d}neuronds.pdf').format(len(nListID_)),format='pdf')

# In[6] cut tree
cluster = hierarchy.cut_tree(Z, height=cutTree) # Customized height
dfT['Cluster'] = cluster
clusterTag = sorted(np.unique(cluster))
print(clusterTag)
cluster_ = dfT.pop("Cluster")
# In[6-0] clustermap
ndf = dfT.T.astype(float)
# fig = plt.figure()
# g = sns.heatmap(ndf,cmap='plasma')
lut1 = dict(zip(somaLayer.unique(), sns.color_palette("tab10",len(somaLayer.unique()))*2))
c_layer = somaLayer.map(lut1)

c_cent = (len(clusterTag)*2+3)//2
cc = sns.diverging_palette(10,100, s=80, l=30, n=len(clusterTag)*2+3)
cc.remove(cc[c_cent]);  cc.remove(cc[c_cent-1]);  cc.remove(cc[c_cent-1])
cc = cc[0::2]
lut2 = dict(zip(cluster_.unique(),cc))
c_cluster = cluster_.map(lut2)
g = sns.clustermap(ndf, method='ward', metric='euclidean',cmap='plasma',
                   row_cluster=False,col_cluster=True,col_colors=[c_cluster,c_layer])

# species = pd.Series(data = c_layer)
# lut = dict(zip(pd.Series(somaLayer).unique(), species.unique()))
# handles = [Patch(facecolor=lut[Key]) for Key in lut]
# plt.legend(handles, lut, title='Layer of soma',
#             bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')

species = pd.Series(data = c_cluster)
lut = dict(zip(pd.Series(cluster_).unique(), species.unique()))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Cluster',
            bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')

g.figure.savefig((dirName+'somaLayer_vs_EndLayer_{:d}neuronds_cluster_clusterLegend.png').format(len(nListID_)))
g.figure.savefig((dirName+'somaLayer_vs_EndLayer_{:d}neuronds_cluster_clusterLegend.pdf').format(len(nListID_)),format='pdf')

g = sns.clustermap(ndf, method='ward', metric='euclidean',cmap='plasma',
                   row_cluster=False,col_cluster=False,col_colors=c_layer)
species = pd.Series(data = c_layer)
lut = dict(zip(pd.Series(somaLayer).unique(), species.unique()))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Layer of soma',
            bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
g.figure.savefig((dirName+'somaLayer_vs_EndLayer_{:d}neuronds_layerLegend.png').format(len(nListID_)))
g.figure.savefig((dirName+'somaLayer_vs_EndLayer_{:d}neuronds_layerLegend.pdf').format(len(nListID_)),format='pdf')

# # In[6-1] cluster vis
# clusterSorted = cluster_.sort_values()
# clusterSortedDf=pd.DataFrame(clusterSorted)
# clusterSortedDf.reset_index(inplace=True)

# neuronvis = nv.neuronVis((800,600))
# jj = 0
# for tag in clusterTag[:]:
#     print('cluster:',tag)
#     clusterNeuronList =[]
#     for ii in range(jj,len(clusterSorted)):
#         # print(ii)
#         if clusterSortedDf['Cluster'][ii] == tag:
#             print(ii)
#             sampleid, name = clusterSorted.index[ii].split('_')
#             temp = {}
#             temp['sampleid'] = sampleid
#             temp['name'] = name+'.swc'
#             clusterNeuronList.append(temp)
#             jj = ii
#             if ii == len(clusterSorted)-1:
#                 _, somaRegion = pa.getSomaPosition(clusterNeuronList, st_level = 9)
#                 print(somaRegion)
#                 with open((dirName+'neuronList_somaRegion_cluster_{:0>3d}.json').format(tag), 'w') as result_file:
#                     json.dump([clusterNeuronList,somaRegion], result_file) 
#                 neuronvis.addNeuronByList(clusterNeuronList,somaColor=[1,1,1],mirrorToRight=True,dendriteHide=True)
#                 neuronvis.addRegion(regionNameColor_s[0],regionNameColor_s[1])
#                 neuronvis.addRegion(regionNameColor_t[0],regionNameColor_t[1])
#                 neuronvis.render.setLineWidth(1)
#                 neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
#                 neuronvis.render.savepng((dirName+'NeuronNum{:0>3d}_cluster{:0>3d}_dorsal.png').format(len(clusterNeuronList),tag))
#                 neuronvis.render.setLookAt(eye=(0,0,-20000),center=(0,0,0),up=(-1,0,0)) # left
#                 neuronvis.render.savepng((dirName+'NeuronNum{:0>3d}_cluster{:0>3d}_left.png').format(len(clusterNeuronList),tag))
#                 neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
#                 neuronvis.render.savepng((dirName+'NeuronNum{:0>3d}_cluster{:0>3d}_posterior.png').format(len(clusterNeuronList),tag))
#                 neuronvis.clear() 
#         else:
#             _, somaRegion = pa.getSomaPosition(clusterNeuronList, st_level = 9)
#             print(somaRegion)
#             with open((dirName+'neuronList_somaRegion_cluster_{:0>3d}.json').format(tag), 'w') as result_file:
#                 json.dump([clusterNeuronList,somaRegion], result_file)  
#             neuronvis.addNeuronByList(clusterNeuronList,somaColor=[1,1,1],mirrorToRight=True,dendriteHide=True)
#             neuronvis.addRegion(regionNameColor_s[0],regionNameColor_s[1])
#             neuronvis.addRegion(regionNameColor_t[0],regionNameColor_t[1])
#             neuronvis.render.setLineWidth(1)
#             neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
#             neuronvis.render.savepng((dirName+'NeuronNum{:0>3d}_cluster{:0>3d}_dorsal.png').format(len(clusterNeuronList),tag))
#             neuronvis.render.setLookAt(eye=(0,0,-20000),center=(0,0,0),up=(-1,0,0)) # left
#             neuronvis.render.savepng((dirName+'NeuronNum{:0>3d}_cluster{:0>3d}_left.png').format(len(clusterNeuronList),tag))
#             neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
#             neuronvis.render.savepng((dirName+'NeuronNum{:0>3d}_cluster{:0>3d}_posterior.png').format(len(clusterNeuronList),tag))
#             neuronvis.clear() 
#             jj += 1
#             print('breaked')
#             break
# neuronvis.render.closeWindow()


# In[4] SSp 2 SSs
pa = copy.deepcopy(pa_0)
regionNameColor_s = pa.setSourceRegion('SSp',color = [1, 0, 1])
regionNameColor_t = pa.setTargetRegion('SSs',color = [0, 1, 0])
dirName = '../resource/'+regionNameColor_s[0]+'_2_'+regionNameColor_t[0]+'_20230215/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
thresholdNum = 2000 # in micron
neuronList = pa.getNeuronList(checkSwc=False,side='ipsi',thresholdNum=thresholdNum,prop_='project')

# In[5] soma depth
pa.getSomaPosition()
pa.getSomaDepth()

# In[6] axon centroid in SSs
axonC = pa.getArborCentroid()

# In[6-1]
point = np.zeros(7); point[1] = 12
somaP_ = []
axonC_ = []
for item_ in axonC:
    point[2:5] = item_[0]
    p = SwcLoader.Point(point)
    somaP_.append(p)
    point[2:5] = item_[1]
    p = SwcLoader.Point(point)
    axonC_.append(p)
axonD_ = pa.getSomaDepth(somaPosition=axonC_)
somaD_ = pa.getSomaDepth(somaPosition=somaP_)
# In[6-2]
# pa.popNeuron([46])
# somaD_ = pa.somaDepth

# In[7] soma depth vs axon centroid depth
fig = plt.figure()
ax = plt.subplot(1,1,1)
ax.scatter(somaD_,axonD_)
ax.set_xlabel("Depth of soma ($\mu$m)")
ax.set_ylabel("Depth of axon centroid ($\mu$m)")
ax.set_xlim([0,1250])
ax.set_ylim([0,1250])
r_value, p_value = pearsonr(somaD_, axonD_)
ax.text(1000, 150, ('r = {:.2f}\np = {:.4f}').format(r_value, p_value),\
        fontdict={'va':'center', 'ha':'left', 'fontsize':10}) 
fig.savefig((dirName+'somaD_vs_centroidD_{:d}neurondsEqTerminalD.png').format(len(somaD_)))
fig.savefig((dirName+'somaD_vs_centroidD_{:d}neurondsEqTerminalD.pdf').format(len(somaD_)),format='pdf')

# In[5] topology 
thresholdNum = 0
prop_ = 'project'
regionName_2 = regionNameColor_t[0]
regionNameColor_t1 = pa.setTargetRegion(regionName_2,color = [(1, 1, 0)])
neuronList1 = pa.getNeuronList(neuronList=neuronList,checkSwc=False,side='onlyipsi',thresholdNum=thresholdNum,prop_=prop_)
centroidList = pa.getArborCentroid(neuronList=neuronList1,regionName=regionNameColor_t[0],ipsi=True)
somaP = np.asarray(pa.somaP_)
centroid = np.asarray(pa.centroid)
somaP[somaP[:,2]<5700,2] = 11400 - somaP[somaP[:,2]<5700,2]
centroid[centroid[:,2]<5700,2] = 11400 - centroid[centroid[:,2]<5700,2]

# In[5-1] show axon in SSs
temp0 = centroid[:,0]-np.min(centroid[:,0])
temp1 = centroid[:,1]-np.min(centroid[:,1])
temp2 = centroid[:,2]-np.min(centroid[:,2])
colorSet = np.asarray([temp0/np.max(temp0),temp1/np.max(temp1),temp2/np.max(temp2)]).T
# re.setRegion(regionName=regionNameColor_t[0],regionColor=[0.8,0.8,0.8])
re.setRegion(regionName=regionName_2,regionColor=[0,0,0])
pngName = re.regionName+'_right_colorCodedBy'+regionNameColor_t[0]+'_addSoma'
_ = re.getRegionMask()
ii = 0
for neuron in tqdm(pa.nList_[:]):
    # pngName = neuronList_ID[ii]
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    edges = re.tree2edges(tree,side='right',mirrorSomaTo='right')
    if edges:   
        re.buildTree(edges,somaHide=True)
        if ii == 0:
            neuronvis = re.renderTree(lineWidth=2,color=colorSet[ii],somaColor=[1,1,1],
                                   backgroundColor=[1,1,1],clearRoot=False,axis_=False,neuronvis=[])
        else:
            neuronvis = re.renderTree(lineWidth=1,color=colorSet[ii],somaColor=[1,1,1],
                                   backgroundColor=[1,1,1],clearRoot=False,axis_=False,neuronvis=neuronvis)
        neuronvis.addNeuronByID(neuron['sampleid'], neuron['name'],somaColor=colorSet[ii],axonColor=colorSet[ii],
                                somaHide=False,mirrorToRight=True,axonHide=True,dendriteHide=True)
        # re.render3D()
        # re.save3View(dirName, pngName)
        # neuronvis.render.closeWindow()
    ii += 1
neuronvis.addRegion(regionNameColor_s[0],[(1,1,1)])
neuronvis.addRegion(regionNameColor_t[0],[(0.5,0.5,0)])
neuronvis.render.setClip(enable=True,clipplane=[0,0,1,-5700.0])
re.save3View(dirName,pngName,dist=15000)
re.render3D()
neuronvis.render.savepng(dirName+pngName+'_manual.png')
neuronvis.render.closeWindow()

# In[5-4]
# somaP_D = np.asarray([somaP[:,0],somaD,somaP[:,2]]).T
model_=PCA(n_components=1)
somaP_1 = model_.fit_transform(somaP)
centroid_1 = model_.fit_transform(centroid)

fig = plt.figure()
ax = fig.add_subplot(1, 1, 1)  
ax.set_xlabel("PC1 of soma position")
ax.set_ylabel("PC1 of axon centroid")
for ii in range(somaP_1.shape[0]):
    ax.scatter(somaP_1[ii],centroid_1[ii],c=colorSet[ii])
r_value, p_value = pearsonr(somaP_1.reshape(somaP_1.shape[0]), centroid_1.reshape(centroid_1.shape[0]))
ax.set_title(('r = {:.2f}, p = {:.4f}').format(r_value, p_value))
fig.savefig((dirName+'somaP_C1_vs_centroid_C1_{:d}neuronds.pdf').format(len(somaP)),format='pdf')