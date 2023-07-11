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
regionNameColor_s = pa.setSourceRegion('ACA',color = [(1, 0, 1)])
regionNameColor_t = pa.setTargetRegion('ACA',color = [(0, 1, 0)])
thresholdNum = 0
prop_ = 'project'
# In[0]
neuronList = pa.getNeuronList(checkSwc=False,side='contra',thresholdNum=thresholdNum,prop_=prop_)

# In[0-1]
# dirName = '../resource/SS_2_VIS/'
dirName = '../resource/'+regionNameColor_s[0]+'_2_contra'+regionNameColor_t[0]+'_20230607/'
if not os.path.exists(dirName):
    os.mkdir(dirName)

# In[2] cluster in TH
pa.getTargetRegion(neuronList=neuronList, st_level=11,root='MO',higherLevel=True)
df = pa.getTargetProperty(neuronList=neuronList, prop_=prop_)  

# In[2-1]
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
nndf = ndf.iloc[:int(df.shape[0]/2),:] # get ipsi
nndf.set_index(pd.Index(pa.subbrUnique_),inplace=True, drop=True)
nndf.pop('Parent__')
parent_ = nndf.pop('Parent')
sub_ = list(nndf.index)
sub = []
for i in sub_[:int(len(sub_)/2)]:
    sub.append(i[:-5])

# In[2-3]
lut1 = dict(zip(parent_.unique(), sns.color_palette("tab20",len(pa.parentbrUnique))*2))
c_parent = parent_.map(lut1)

g = sns.clustermap(nndf, fmt="d", metric='euclidean', method='ward', cmap='plasma',
                   xticklabels=False, yticklabels=True, row_cluster=False, 
                   row_colors=c_parent)

species = pd.Series(data = c_parent)
lut = dict(zip(pd.Series(pa.parentbrUnique).unique(), species.unique()))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
plt.legend(handles, lut, title='Parent',
           bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
fig = g.fig
fig.savefig((dirName+'clusterHeatmap_parentLegend_st11_{:>03d}neurons.pdf').format(len(neuronList)),format='pdf')

# In[6] project region num
nnndf = copy.deepcopy(nndf)
rmLength = 1
nnndf[nnndf<np.log2(rmLength+1)] = 0 # remove < rmLength mm
brNum = nndf.shape[0]
missBrNum = (nnndf == 0).astype(int).sum(axis=0)
targetBrNum = brNum - missBrNum
data = pd.DataFrame(targetBrNum)
data.columns = ['Num']

fig1 = plt.figure()
ax1 = fig1.add_subplot(1, 1, 1)  
ax1 = sns.histplot(data=targetBrNum,bins=list(range(0,11,1)),kde=False)
ax1.set_xlabel("Number of brain regions")
ax1.set_ylabel("Number of neurons")
plt.savefig((dirName+'brNum_distribution_rm{:d}mm.pdf').format(rmLength),format='pdf')

# # In[6-1]
# sampleid = '212258'; neuronid = '041.swc'
# neuronvis = nv.neuronVis((800,600))
# neuronvis.addNeuronByID(sampleid,neuronid,color=[(1,0,1)],dendriteHide=True)
# neuronvis.addRegion('PO',[(0,1,0)])
# neuronvis.addRegion('VPM',[(0,0,1)])
# # neuronvis.addRegion('PO',[(0,1,0)])
# # neuronvis.addRegion('MD',[(0,1,0)])
# neuronvis.addRegion('PF',[(0,1,1)])
# neuronvis.render.setLineWidth(2)
# neuronvis.render.setBackgroundColor([1,1,1])
# neuronvis.render.run()
# neuronvis.render.savepng((dirName+'_{}_{}.png').format(sampleid,neuronid))
# neuronvis.render.closeWindow()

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

# In[5] topology 
regionName_2 = regionNameColor_t[0]
regionNameColor_t1 = pa.setTargetRegion(regionName_2,color = [(1, 1, 0)])
# neuronList1 = pa.getNeuronList(neuronList=neuronList,checkSwc=False,side='onlyipsi',thresholdNum=thresholdNum,prop_=prop_)
# centroidList = pa.getArborCentroid(neuronList=neuronList,regionName=regionNameColor_t[0],ipsi=True)
# somaP = np.asarray(pa.somaP_)
# centroid = np.asarray(pa.centroid)
# somaP[somaP[:,2]<5700,2] = 11400 - somaP[somaP[:,2]<5700,2]
# centroid[centroid[:,2]<5700,2] = 11400 - centroid[centroid[:,2]<5700,2]

centroidList_contra = pa.getArborCentroid(neuronList=neuronList,regionName=regionNameColor_t[0],ipsi=False)
centroid_contra = np.asarray(pa.centroid)
centroid_contra[centroid_contra[:,2]>5700,2] = 11400 - centroid_contra[centroid_contra[:,2]>5700,2]
somaP = np.asarray(pa.somaP_)
somaP[somaP[:,2]<5700,2] = 11400 - somaP[somaP[:,2]<5700,2]

centroidList = pa.getArborCentroid(neuronList=pa.nList,regionName=regionNameColor_t[0],ipsi=True)
centroid = np.asarray(pa.centroid)
centroid[centroid[:,2]<5700,2] = 11400 - centroid[centroid[:,2]<5700,2]
# In[5-1] show axon in MO
temp0 = centroid_contra[:,0]-np.min(centroid_contra[:,0])
temp1 = centroid_contra[:,1]-np.min(centroid_contra[:,1])
temp2 = centroid_contra[:,2]-np.min(centroid_contra[:,2])
colorSet = np.asarray([temp0/np.max(temp0),temp1/np.max(temp1),temp2/np.max(temp2)]).T
# re.setRegion(regionName=regionNameColor_t[0],regionColor=[0.8,0.8,0.8])
re.setRegion(regionName=regionName_2,regionColor=[0,0,0])
# pngName = re.regionName+'_right_colorCodedBy'+regionNameColor_t[0]+'_addSoma'
pngName = re.regionName+'_bi_colorCodedBy'+regionNameColor_t[0]
_ = re.getRegionMask()
ii = 0
for neuron in tqdm(pa.nList_[:]):
    # pngName = neuronList_ID[ii]
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    edges = re.tree2edges(tree,side='bilateral',mirrorSomaTo='right')
    if edges:   
        re.buildTree(edges,somaHide=True)
        if ii == 0:
            neuronvis = re.renderTree(lineWidth=2,color=colorSet[ii],somaColor=[1,1,1],
                                   backgroundColor=[1,1,1],clearRoot=False,axis_=False,neuronvis=[])
        else:
            neuronvis = re.renderTree(lineWidth=1,color=colorSet[ii],somaColor=[1,1,1],
                                   backgroundColor=[1,1,1],clearRoot=False,axis_=False,neuronvis=neuronvis)
        # neuronvis.addNeuronByID(neuron['sampleid'], neuron['name'],somaColor=colorSet[ii],axonColor=colorSet[ii],
        #                         somaHide=False,mirrorToRight=True,axonHide=True,dendriteHide=True)
        # re.render3D()
        # re.save3View(dirName, pngName)
        # neuronvis.render.closeWindow()
    ii += 1
neuronvis.addRegion(regionNameColor_s[0],[(1,1,1)])
# neuronvis.addRegion(regionNameColor_s[0]+'p',[(1,1,1)])
# neuronvis.addRegion(regionNameColor_s[0]+'s',[(1,1,1)])
# neuronvis.addRegion(regionNameColor_t[0]+'p',[(0.9,0.9,0)])
# neuronvis.addRegion(regionNameColor_t[0]+'s',[(0.5,0.5,0)])
# neuronvis.render.setClip(enable=True,clipplane=[0,0,1,-5700.0])
re.save3View(dirName,pngName,dist=15000)
re.render3D()
neuronvis.render.savepng(dirName+pngName+'_manual.png')
neuronvis.render.closeWindow()

# In[5-2] show soma in SS
pngName = regionNameColor_s[0]+'_right_soma_colorCodedBy'+regionNameColor_t[0]
neuronvis = nv.neuronVis((800,600))
neuronvis.addRegion(regionNameColor_s[0]+'p',[(0.5,0.5,0.5)])
neuronvis.addRegion(regionNameColor_s[0]+'s',[(0.5,0.5,0.5)])
# neuronvis.addRegion('RT',[(0.7,0.7,0)])
# neuronvis.addRegion('VP',[(0.8,0.8,0)])
ii = 0
for neuron in tqdm(pa.nList_[:]):
    neuronvis.addNeuronByID(neuron['sampleid'], neuron['name'],somaColor=colorSet[ii],axonColor=colorSet[ii],
                            somaHide=False,mirrorToRight=True,axonHide=True,dendriteHide=True)
    ii += 1
neuronvis.render.setBackgroundColor([1,1,1])        
neuronvis.clear(root=True,neurons=False,regions=False)
neuronvis.render.setClip(enable=True,clipplane=[0,0,1,-5700.0])
re.save3View(dirName,pngName,15000,neuronvis)
neuronvis.render.run()
neuronvis.render.savepng(dirName+pngName+'_manual.png')
neuronvis.render.closeWindow()

# In[5-2] show soma in SS
pngName = regionNameColor_s[0]+'_right_neuron_colorCodedBy'+regionNameColor_t[0]
neuronvis = nv.neuronVis((800,600))
neuronvis.addRegion(regionNameColor_s[0]+'p',[(0,0,0.9)])
neuronvis.addRegion(regionNameColor_s[0]+'s',[(0,0,0.5)])
neuronvis.addRegion(regionNameColor_t[0]+'p',[(0.9,0.9,0)])
neuronvis.addRegion(regionNameColor_t[0]+'s',[(0.5,0.5,0)])
ii = 0
for neuron in tqdm(pa.nList_[:]):
    neuronvis.addNeuronByID(neuron['sampleid'], neuron['name'],somaColor=colorSet[ii],axonColor=colorSet[ii],
                            somaHide=False,mirrorToRight=True,axonHide=False,dendriteHide=True)
    ii += 1
neuronvis.render.setBackgroundColor([1,1,1])        
# neuronvis.clear(root=True,neurons=False,regions=False)
# neuronvis.render.setClip(enable=True,clipplane=[0,0,1,-5700.0])
re.save3View(dirName,pngName,15000,neuronvis)
neuronvis.render.run()
neuronvis.render.savepng(dirName+pngName+'_manual.png')
neuronvis.render.closeWindow()

# In[5-3] soma in 3D
# somaD = pa.getSomaDepth(neuronList=pa.nList_) # Remove neuron Id: [224]
# In[5-3-1] 
# somaP_ = np.delete(somaP,[44, 388, 522, 523, 524, 688],axis=0)
# colorSet_ = np.delete(colorSet,[44, 388, 522, 523, 524, 688],axis=0)
# centroid_ = np.delete(centroid_contra,[44, 388, 522, 523, 524, 688],axis=0)
# fig = plt.figure()
# ax = fig.add_subplot(1, 1, 1,projection='3d')  
# ax.set_xlabel("Soma position: {} ($\mu$m)".format('A-P'))
# ax.set_ylabel("Soma position: {} ($\mu$m)".format('M-L'))
# ax.set_zlabel("Soma position: {} ($\mu$m)".format('D-V'))
# ii = 0
# for p in somaP_:
#     ax.scatter(p[0],p[2],p[1],c=colorSet_[ii])
#     ii += 1
# ax.grid(visible=False)
# ax.invert_zaxis()

# fig = plt.figure()
# ax = fig.add_subplot(1, 1, 1,projection='3d')  
# ax.set_xlabel("Soma position: {} ($\mu$m)".format('A-P'))
# ax.set_ylabel("Soma position: {} ($\mu$m)".format('M-L'))
# ax.set_zlabel("Soma depth ($\mu$m)")
# ii = 0
# for p in somaP_:
#     ax.scatter(p[0],p[2],somaD[ii],c=colorSet_[ii])
#     ii += 1
# ax.grid(visible=False)
# ax.invert_zaxis()

# In[5-4]
# somaP_D = np.asarray([somaP_[:,0],somaD,somaP_[:,2]]).T
somaP_D = centroid
centroid_ = centroid_contra
colorSet_ = colorSet
model_=PCA(n_components=1)
somaP_1 = model_.fit_transform(somaP_D)
centroid_1 = model_.fit_transform(centroid_)

fig = plt.figure()
ax = fig.add_subplot(1, 1, 1)  
ax.set_xlabel("PC1 of Ipsi. axon centroid")
ax.set_ylabel("PC1 of Contra. axon centroid")
for ii in range(somaP_1.shape[0]):
    ax.scatter(somaP_1[ii],centroid_1[ii],c=colorSet_[ii])
r_value, p_value = pearsonr(somaP_1.reshape(somaP_1.shape[0]), centroid_1.reshape(centroid_1.shape[0]))
ax.set_title(('r = {:.2f}, p = {:.4f}').format(r_value, p_value))
fig.savefig((dirName+'ipsi_centroid_C1_vs_contra_centroid_C1_{:d}neuronds.pdf').format(len(somaP_D)),format='pdf')