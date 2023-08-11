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
import IONData
iondata = IONData.IONData()
from tqdm import tqdm
import RenderEdges
re = RenderEdges.RenderEdges()
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
import BrainRegion as BR 
br = BR.BrainRegion()
br.praseJson()
import cv2
_,FP = iondata.getAnnotation()
annotation, _ = nrrd.read(FP)
import scipy


# def angle(vec1, vec2, deg=True):
#     # _angle = np.arctan2(np.abs(np.cross(vec1, vec2)), np.dot(vec1, vec2)) # 3D partial angele
#     ### cos_sim = vec1.dot(vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2)) # cosine similarity
#     _angle = np.arccos(vec1.dot(vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2)))
#     if deg:
#         _angle = np.rad2deg(_angle)
#     return _angle

layer = [120, 400, 570, 850, 1200] # in micron, SS results employing ../neuronVis/LayerThickness.py
layerName = ['L1','L2/3','L4','L5','L6']
regionNameColor0 = ['SSp', [(1.0,0.5,1.0)]]
# regionNameColor0 = ['SSs', [(0.7,0,0.7)]]
regionNameColor1 = ['VISp', [(0.5,1.0,0.5)]]
regionNameColor2 = ['AUDp', [(0.5,0.5,1.0)]]
thresholdNum = 0
prop_ = 'project'
layer_ = '6'

# In[-1] lay5 6
pa = copy.deepcopy(pa_0)
pa.setSourceRegion(regionNameColor0[0],color = regionNameColor0[1])
neuronList_all = pa.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=thresholdNum,prop_=prop_)
somaP, somaRegion = pa.getSomaPosition(st_level=11)
neuronList_all_56 = []
ii = 0
for regi in somaRegion:
    if layer_ in regi:
        neuronList_all_56.append(neuronList_all[ii])
    ii += 1

# In[0-0]
pa = copy.deepcopy(pa_0)
regionNameColor_s = pa.setSourceRegion(regionNameColor0[0],color = regionNameColor0[1])
regionNameColor_t = pa.setTargetRegion('RT',color = [(0, 1, 0)])
# In[0]
neuronList = pa.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=thresholdNum,prop_=prop_)
neuronList_56 = []
for n in neuronList:
    if n in neuronList_all_56:
        neuronList_56.append(n)
# In[0-1]
# dirName = '../resource/SS_2_VIS/'
dirName = '../resource/'+regionNameColor_s[0]+'_2_'+regionNameColor_t[0]+'_20230807/'
dirName = '../resource/'+regionNameColor_s[0]+'_2_'+regionNameColor_t[0]+'_20230807/L'+layer_+'/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
dirName_raw = copy.deepcopy(dirName)

with open(dirName+'neuronList.pkl','wb') as f: 
    pickle.dump([neuronList,neuronList_56,neuronList_all_56],f)
# with open(dirName+'neuronList.pkl','rb') as f: 
#     neuronList = pickle.load(f)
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
endP = pa.getEndPosition(neuronList=neuronList_56)
# somaP_all = pa.somaPosition
# In[2-1]
nrrdContext = nrrd.read('../resource/average_template_10_8bit.nrrd')
average_template = nrrdContext[0]
# nrrd.write('../resource/average_template_10_8bit_coronal.nrrd', average_template.T)

# In[1-2] load mask of brain region 
# xyz = xyzSoma
# regionNameColor = regionNameColor_s
# APList = np.asarray(range(12,24,2))/10 # in mm
# xyz = xyzEnd
regionNameColor = regionNameColor_t
APList = np.asarray(range(-30,10,2))/10 # in mm
regi = regionNameColor[0]
br1= br.getRegion(regi)
br1.annotation()
regiMask = br1.readdata.astype(np.uint8) # left mask only
print('Region(left) mask of:',regi)

# In[8-1]
xyz = []
for points in endP:
    for p in points:
        xyz.append(list(np.asarray(p.xyz)/10))
with open(dirName+'endXYZ_'+regionNameColor_t[0]+'.pkl','wb') as f:
    pickle.dump(xyz, f)
with open(dirName+'L5/endXYZ_'+regionNameColor_t[0]+'.pkl','rb') as f:
    xyz1 = pickle.load(f)
APList = [-0.34, -0.46, -0.70, -0.94, -1.22, -1.46, -1.7,-1.94,-2.18] # in mm
# fig = plt.figure(figsize=(1.5, 3), dpi=300)
ii = 1
for AP in APList:
    x = int( (-1000*AP + 5472)/10 )
    slice_ = average_template[x,:,:]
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
        fig = plt.figure()
        ax = plt.imshow(slice_,cmap='gray',vmin=0,vmax=255,zorder=0)
        plt.scatter(edgeP[:,1],edgeP[:,0],s=0.01,c=[(1,1,1)],zorder=2)
    else:
        continue
    xyz_ = []
    for p in xyz:
        if p[0]-10 < x < p[0]+10:
            # if p[2] < 570:
            p[2] = 1140 - p[2]
            xyz_.append(p)
           
    if xyz_ != []:
        # plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor_s[1],marker=',',zorder=1)
        plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=[0,1,1],marker=',',zorder=1)
    xyz_ = []
    for p in xyz1:
        if p[0]-10 < x < p[0]+10:
            # if p[2] < 570:
            p[2] = 1140 - p[2]
            xyz_.append(p)
           
    if xyz_ != []:
        # plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor_s[1],marker=',',zorder=1)
        plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=[1,1,0],marker=',',zorder=1)
    plt.box(on=False)
    plt.xticks(ticks=[])
    plt.yticks(ticks=[])
    plt.title('Bregma {:.2f} mm'.format(AP),fontsize=20)
    ii += 1
    fig.savefig(dirName+'RT_slice_AP_{:.2f}_mm_2.pdf'.format(AP))
    fig.savefig(dirName+'RT_slice_AP_{:.2f}_mm_2.png'.format(AP))

# In[3] topology
# # somaP = pa.somaPosition
# centroidList = pa.getArborCentroid()
# somaP = np.asarray(pa.somaP_)
# centroid = np.asarray(pa.centroid)
# somaP[somaP[:,2]<5700,2] = 11400 - somaP[somaP[:,2]<5700,2]
# centroid[centroid[:,2]<5700,2] = 11400 - centroid[centroid[:,2]<5700,2]

# # In[3-1] plot
# for ii in range(3):
#     for jj in range(3):
#         if ii == 0:
#             direction1 = 'A-P'
#         elif ii == 1:
#             direction1 = 'D-V'
#         elif ii == 2:
#             direction1 = 'M-L'
#         if jj == 0:
#             direction2 = 'A-P'
#         elif jj == 1:
#             direction2 = 'D-V'
#         elif jj == 2:
#             direction2 = 'M-L'
#         fig = plt.figure()
#         ax = fig.add_subplot(1, 1, 1)  
#         ax.set_xlabel("Soma position: {} ($\mu$m)".format(direction1))
#         ax.set_ylabel("Centroid in {}: {} ($\mu$m)".format(regionNameColor_t[0],direction2))
#         # ax.set_xlim([0,1250])
#         # ax.set_ylim([0,1250])
#         x = somaP[:,ii]
#         y = centroid[:,jj]
#         ax.scatter(x, y)
#         r_value, p_value = pearsonr(x, y)
#         ax.set_title(('r = {:.2f}, p = {:.4f}').format(r_value, p_value))
#         # ax.text(1000, 150, ('r = {:.2f}\np = {:.4f}').format(r_value, p_value),\
#         #         fontdict={'va':'center', 'ha':'left', 'fontsize':10}) 
#         fig.savefig((dirName+'somaP_{}_vs_centroid_{}_{:d}neuronds.pdf').format(direction1,direction2,len(somaP)),format='pdf')

# # In[4] co-projection to the higher order thalamus
# prop_='project'
# pa.getTargetRegion(neuronList=pa.nList_, st_level=9,root='TH',higherLevel=True)
# df = pa.getTargetProperty(neuronList=pa.nList_, prop_=prop_)

# # In[4-1]
# ndf=(np.log2(df/1000+1))
# # ndf = copy.deepcopy(df)
# ndf['Parent'] = pa.parentbrIpsi + pa.parentbrContra
# parentbr__ = []
# for item_ in pa.parentbrIpsi:
#     parentbr__.append(item_[-4:]+item_[-5]+item_[0:-5])
# for item_ in pa.parentbrContra:
#     parentbr__.append(item_[-6:]+item_[-7]+item_[0:-7])
# ndf['Parent__'] = parentbr__
# # nndf = ndf.sort_values(by='Parent__',ascending=False,axis = 0)
# # nndf = copy.deepcopy(ndf)
# nndf = ndf.iloc[:int(df.shape[0]/2),:] # get ipsi
# nndf.set_index(pd.Index(pa.subbrUnique_),inplace=True, drop=True)
# nndf.pop('Parent__')
# parent_ = nndf.pop('Parent')
# sub_ = list(nndf.index)
# sub = []
# for i in sub_[:int(len(sub_)/2)]:
#     sub.append(i[:-5])

# # In[4-2]
# lut1 = dict(zip(parent_.unique(), sns.color_palette("tab20",len(pa.parentbrUnique))*2))
# c_parent = parent_.map(lut1)

# g = sns.clustermap(nndf, fmt="d", metric='euclidean', method='ward', cmap='plasma',
#                    xticklabels=False, yticklabels=True, row_cluster=False, 
#                    row_colors=c_parent)

# species = pd.Series(data = c_parent)
# lut = dict(zip(pd.Series(pa.parentbrUnique).unique(), species.unique()))
# handles = [Patch(facecolor=lut[Key]) for Key in lut]
# plt.legend(handles, lut, title='Parent',
#            bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
# fig = g.fig
# fig.savefig((dirName+'clusterHeatmap_parentLegend_{:>03d}neurons.pdf').format(len(pa.nList_)),format='pdf')

# # In[5-3] soma in 3D
# # somaD = pa.getSomaDepth(neuronList=neuronList1) # Remove neuron Id: [224]
# somaP_ = np.delete(somaP,[166],axis=0)
# colorSet_ = np.delete(colorSet,[166],axis=0)
# centroid_ = np.delete(centroid,[166],axis=0)
# # fig = plt.figure()
# # ax = fig.add_subplot(1, 1, 1,projection='3d')  
# # ax.set_xlabel("Soma position: {} ($\mu$m)".format('A-P'))
# # ax.set_ylabel("Soma position: {} ($\mu$m)".format('M-L'))
# # ax.set_zlabel("Soma position: {} ($\mu$m)".format('D-V'))
# # ii = 0
# # for p in somaP_:
# #     ax.scatter(p[0],p[2],p[1],c=colorSet_[ii])
# #     ii += 1
# # ax.grid(visible=False)
# # ax.invert_zaxis()

# # fig = plt.figure()
# # ax = fig.add_subplot(1, 1, 1,projection='3d')  
# # ax.set_xlabel("Soma position: {} ($\mu$m)".format('A-P'))
# # ax.set_ylabel("Soma position: {} ($\mu$m)".format('M-L'))
# # ax.set_zlabel("Soma depth ($\mu$m)")
# # ii = 0
# # for p in somaP_:
# #     ax.scatter(p[0],p[2],somaD[ii],c=colorSet_[ii])
# #     ii += 1
# # ax.grid(visible=False)
# # ax.invert_zaxis()

# # # In[5-4]
# # somaP_D = np.asarray([somaP_[:,0],somaD,somaP_[:,2]]).T
# # model_=PCA(n_components=1)
# # somaP_1 = model_.fit_transform(somaP_D)
# # centroid_1 = model_.fit_transform(centroid_)

# # fig = plt.figure()
# # ax = fig.add_subplot(1, 1, 1)  
# # ax.set_xlabel("PC1 of soma position")
# # ax.set_ylabel("PC1 of axon centroid")
# # for ii in range(somaP_1.shape[0]):
# #     ax.scatter(somaP_1[ii],centroid_1[ii],c=colorSet_[ii])
# # r_value, p_value = pearsonr(somaP_1.reshape(somaP_1.shape[0]), centroid_1.reshape(centroid_1.shape[0]))
# # ax.set_title(('r = {:.2f}, p = {:.4f}').format(r_value, p_value))
# # fig.savefig((dirName+'somaP_Depth_C1_vs_centroid_C1_{:d}neuronds.pdf').format(len(somaP_)),format='pdf')

# In[5-2] show soma in SS
dirName = copy.deepcopy(dirName_raw)
regionName_1 = 'RT'
dirName = dirName+regionName_1+'/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
centroidList = pa.getArborCentroid(neuronList=neuronList,regionName=regionNameColor_t[0],ipsi=True)
neuronList = pa.nList_
somaP = np.asarray(pa.somaP_)
centroid = np.asarray(pa.centroid)
somaP[somaP[:,2]<5700,2] = 11400 - somaP[somaP[:,2]<5700,2]
centroid[centroid[:,2]<5700,2] = 11400 - centroid[centroid[:,2]<5700,2]
temp0 = centroid[:,0]-np.min(centroid[:,0])
temp1 = centroid[:,1]-np.min(centroid[:,1])
temp2 = centroid[:,2]-np.min(centroid[:,2])
colorSet = np.asarray([temp0/np.max(temp0),temp1/np.max(temp1),temp2/np.max(temp2)]).T

pngName = regionNameColor_s[0]+'_right_somaAxon_colorCodedByRT_{:0>3d}cells'.format(colorSet.shape[0])
neuronvis = nv.neuronVis((800,600))
neuronvis.addRegion(regionNameColor_s[0]+'p',[(0.5,0.5,0.5)])
neuronvis.addRegion(regionNameColor_s[0],[(0.5,0.5,0.5)])
ii = 0
for neuron in tqdm(neuronList[:]):
    neuronvis.addNeuronByID(neuron['sampleid'], neuron['name'],somaColor=colorSet[ii],axonColor=colorSet[ii],
                            somaHide=False,mirrorToRight=True,axonHide=False,dendriteHide=True)
    ii += 1
neuronvis.render.setBackgroundColor([1,1,1])        
# neuronvis.clear(root=True,neurons=False,regions=False)
neuronvis.render.setClip(enable=True,clipplane=[0,0,1,-5700.0])
re.save3View(dirName,pngName,15000,neuronvis)
neuronvis.render.run()
neuronvis.render.savepng(dirName+pngName+'_manual.png')
neuronvis.render.closeWindow()

# In[5-1] show axon in RT
pngName = regionNameColor_s[0]+'_right_colorCodedByRT_{:0>3d}cells'.format(colorSet.shape[0])
re.setRegion(regionName=regionName_1,regionColor=[0.8,0.8,0.8])
re.getRegionMask()
ii = 0
for neuron in tqdm(neuronList[:]):
    # pngName = neuronList_ID[ii]
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    edges = re.tree2edges(tree,side='right',mirrorSomaTo='right')
    if edges:   
        re.buildTree(edges,somaHide=True)
        if ii == 0:
            neuronvis = re.renderTree(lineWidth=2,color=colorSet[ii],somaColor=[1,1,1],
                                   backgroundColor=[1,1,1],clearRoot=True,axis_=False,neuronvis=[])
        else:
            neuronvis = re.renderTree(lineWidth=1,color=colorSet[ii],somaColor=[1,1,1],
                                   backgroundColor=[1,1,1],clearRoot=True,axis_=False,neuronvis=neuronvis)
        # re.render3D()
        # re.save3View(dirName, pngName)
        # neuronvis.render.closeWindow()
    ii += 1
neuronvis.render.setClip(enable=True,clipplane=[0,0,1,-5700.0])
re.save3View(dirName,pngName)
re.render3D()
neuronvis.render.savepng(dirName+pngName+'_manual.png')
neuronvis.render.closeWindow()

# In[5-5]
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

# In[5] topology (regionName_1) VP/PO/VAL vs RT  LD/LP/LGv/LGd  LP/PIL/SGN/MG
for regionName_1 in ['VAL']:
    dirName = copy.deepcopy(dirName_raw)
    dirName = dirName+regionName_1+'/'
    if not os.path.exists(dirName):
        os.mkdir(dirName)
        
    regionNameColor_t1 = pa.setTargetRegion(regionName_1,color = [(1, 1, 0)])
    neuronList1 = pa.getNeuronList(neuronList=neuronList,checkSwc=False,side='onlyipsi',thresholdNum=thresholdNum,prop_=prop_)
    colorSet1 = [];     centroid1 = []
    ii = 0
    for n in neuronList:
        if n in neuronList1:
            colorSet1.append(colorSet[ii])
            centroid1.append(centroid[ii])
        ii += 1
    
    # # In[5-1] show axon in VP/PO
    re.setRegion(regionName=regionName_1,regionColor=[0.8,0.8,0.8])
    pngName = re.regionName+'_right_colorCodedByRT_{:0>3d}cells'.format(colorSet.shape[0])
    re.getRegionMask()
    ii = 0
    for neuron in tqdm(neuronList1[:]):
        # pngName = neuronList_ID[ii]
        tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
        edges = re.tree2edges(tree,side='right',mirrorSomaTo='right')
        if edges:   
            re.buildTree(edges,somaHide=True)
            if ii == 0:
                neuronvis = re.renderTree(lineWidth=2,color=colorSet1[ii],somaColor=[1,1,1],
                                       backgroundColor=[1,1,1],clearRoot=True,axis_=False,neuronvis=[])
            else:
                neuronvis = re.renderTree(lineWidth=1,color=colorSet1[ii],somaColor=[1,1,1],
                                       backgroundColor=[1,1,1],clearRoot=True,axis_=False,neuronvis=neuronvis)
            # re.render3D()
            # re.save3View(dirName, pngName)
            # neuronvis.render.closeWindow()
        ii += 1
    neuronvis.render.setClip(enable=True,clipplane=[0,0,1,-5700.0])
    re.save3View(dirName,pngName)
    re.render3D()
    neuronvis.render.savepng(dirName+pngName+'_manual.png')
    neuronvis.render.closeWindow()

# In[6] axon in RT, from SS&VIS&AUD
dirName = '../resource/'+regionNameColor0[0]+'_and_'+regionNameColor1[0]+'_and_'+regionNameColor2[0]+'_2_'+regionNameColor_t[0]+'_20230716/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
dirName_raw = copy.deepcopy(dirName)

with open('../resource/SS_2_RT_20230715/neuronList.pkl','rb') as f: 
    neuronList_SS = pickle.load(f)
with open('../resource/VIS_2_RT_20230715/neuronList.pkl','rb') as f: 
    neuronList_VIS = pickle.load(f)
with open('../resource/AUD_2_RT_20230715/neuronList.pkl','rb') as f: 
    neuronList_AUD = pickle.load(f)


# In[5-1] show axon in RT
regionName_1 = 'RT'
pngName = 'right_axonInRT'
re.setRegion(regionName=regionName_1,regionColor=[0.8,0.8,0.8])
re.getRegionMask()
ii = 0
for neuron in tqdm(neuronList_SS[:]):
    # pngName = neuronList_ID[ii]
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    edges = re.tree2edges(tree,side='right',mirrorSomaTo='right')
    if edges:   
        re.buildTree(edges,somaHide=True)
        if ii == 0:
            neuronvis = re.renderTree(lineWidth=2,color=regionNameColor0[1],somaColor=[1,1,1],
                                   backgroundColor=[1,1,1],clearRoot=True,axis_=False,neuronvis=[])
        else:
            neuronvis = re.renderTree(lineWidth=1,color=regionNameColor0[1],somaColor=[1,1,1],
                                   backgroundColor=[1,1,1],clearRoot=True,axis_=False,neuronvis=neuronvis)
        # re.render3D()
        # re.save3View(dirName, pngName)
        # neuronvis.render.closeWindow()
    ii += 1
for neuron in tqdm(neuronList_VIS[:]):
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    edges = re.tree2edges(tree,side='right',mirrorSomaTo='right')
    if edges:   
        re.buildTree(edges,somaHide=True)
        neuronvis = re.renderTree(lineWidth=1,color=regionNameColor1[1],somaColor=[1,1,1],
                               backgroundColor=[1,1,1],clearRoot=True,axis_=False,neuronvis=neuronvis)
for neuron in tqdm(neuronList_AUD[:]):
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
    edges = re.tree2edges(tree,side='right',mirrorSomaTo='right')
    if edges:   
        re.buildTree(edges,somaHide=True)
        neuronvis = re.renderTree(lineWidth=1,color=regionNameColor2[1],somaColor=[1,1,1],
                               backgroundColor=[1,1,1],clearRoot=True,axis_=False,neuronvis=neuronvis)
    
neuronvis.render.setClip(enable=True,clipplane=[0,0,1,-5700.0])
re.save3View(dirName,pngName)
re.render3D()
neuronvis.render.savepng(dirName+pngName+'_manual.png')
neuronvis.render.closeWindow()

# In[6] SS vs VIS vs AUD
dirName = '../resource/SS_VIS_AUD_2_RT_20230717_0729/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
with open('../resource/SS_VIS_AUD_2_RT_20230717/SSp_2_RT_20230717/neuronList.pkl','rb') as f: 
    [neuronList,neuronList_56_SSp,neuronList_all_56_SSp] = pickle.load(f)
with open('../resource/SS_VIS_AUD_2_RT_20230717/SSs_2_RT_20230717/neuronList.pkl','rb') as f: 
    [neuronList,neuronList_56_SSs,neuronList_all_56_SSs] = pickle.load(f)
    
with open('../resource/SS_VIS_AUD_2_RT_20230717/VIS_2_RT_20230717/neuronList.pkl','rb') as f: 
    [neuronList,neuronList_56_VIS,neuronList_all_56_VIS] = pickle.load(f)
with open('../resource/SS_VIS_AUD_2_RT_20230717/VISp_2_RT_20230717/neuronList.pkl','rb') as f: 
    [neuronList,neuronList_56_VISp,neuronList_all_56_VISp] = pickle.load(f)
    
with open('../resource/SS_VIS_AUD_2_RT_20230717/AUD_2_RT_20230717/neuronList.pkl','rb') as f: 
    [neuronList,neuronList_56_AUD,neuronList_all_56_AUD] = pickle.load(f)
with open('../resource/SS_VIS_AUD_2_RT_20230717/AUDp_2_RT_20230717/neuronList.pkl','rb') as f: 
    [neuronList,neuronList_56_AUDp,neuronList_all_56_AUDp] = pickle.load(f)

num_SSp = len(neuronList_56_SSp)
num_all_SSp = len(neuronList_all_56_SSp)
num_SSs = len(neuronList_56_SSs)
num_all_SSs = len(neuronList_all_56_SSs)

num_VISp = len(neuronList_56_VISp)
num_all_VISp = len(neuronList_all_56_VISp)
num_HVIS = len(neuronList_56_VIS) - num_VISp
num_all_HVIS = len(neuronList_all_56_VIS) - num_all_VISp

num_AUDp = len(neuronList_56_AUDp)
num_all_AUDp = len(neuronList_all_56_AUDp)
num_HAUD = len(neuronList_56_AUD) - num_AUDp
num_all_HAUD = len(neuronList_all_56_AUD) - num_all_AUDp

_,p0 = scipy.stats.fisher_exact([ [num_SSp,num_all_SSp-num_SSp], [num_SSs,num_all_SSs-num_SSs] ])
_,p1 = scipy.stats.fisher_exact([ [num_VISp,num_all_VISp-num_VISp], [num_HVIS,num_all_HVIS-num_HVIS] ])
_,p2 = scipy.stats.fisher_exact([ [num_AUDp,num_all_AUDp-num_AUDp], [num_HAUD,num_all_HAUD-num_HAUD] ])

# In[6-1] bar plot
name_ = ['SSp','SSs','VISp','HVIS','AUDp','HAUD']
pecentage_ = [num_SSp/num_all_SSp,num_SSs/num_all_SSs,num_VISp/num_all_VISp,
              num_HVIS/num_all_HVIS,num_AUDp/num_all_AUDp,num_HAUD/num_all_HAUD,]
fig1 = plt.figure(figsize=(8,6))
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.7
xtick=np.asarray(range(len(pecentage_)))
ax1.bar(x=xtick[:2],height=np.asanyarray(pecentage_[:2])*100,width=bar_width,label='',color=regionNameColor0[1])
ax1.bar(x=xtick[2:4]+0.5,height=np.asanyarray(pecentage_[2:4])*100,width=bar_width,label='',color=regionNameColor1[1])
ax1.bar(x=xtick[4:6]+0.5*2,height=np.asanyarray(pecentage_[4:6])*100,width=bar_width,label='',color=regionNameColor2[1])
xtick_ = []
xtick_.extend(list(xtick[:2]))
xtick_.extend(list(xtick[2:4]+0.5))
xtick_.extend(list(xtick[4:6]+0.5*2))
plt.xticks(xtick_, name_)
plt.ylabel('Percentage of L56 neurons (%)')
plt.title('p = {:.3f} {:.3f} {:.3f} (Fisher exact test)'.format(p0,p1,p2))
# plt.legend()
plt.savefig(dirName+'barGraph_percentage_of_L56_neurons_2_RT_FisherTest.pdf',format='pdf')


