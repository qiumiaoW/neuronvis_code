# -*- coding: utf-8 -*-
"""
Created on Tue Sep  5 14:12:08 2023

@author: pc
"""
import sys,os,inspect,copy
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")
import ProjectionAna as PA
pa_0 = PA.ProjectionAna()
from tqdm import tqdm
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats import multicomp
from scipy import stats
import nrrd
import cv2
import BrainRegion as BR 
br = BR.BrainRegion()
br.praseJson()
import Flatmap
import NeuronListID as NLID
nlID = NLID.NeuronListID()
import Visual as nv
import scipy
import RenderEdges
re = RenderEdges.RenderEdges()
from sklearn.decomposition import PCA
from scipy.stats.stats import pearsonr
import IONData
iondata = IONData.IONData()
import pickle


# In[0]
dirName = '../resource/PFC_subRegion_2_RT_20210115/'
# dirName = '../resource/SS_VIS_AUD_2_RT_20210115/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
# In[1]
prop_ = 'terminal'
thresholdNum = 5
regionNameList = ['AI','ORB','MOs','FRP','ACA','PL','ILA']
# regionNameList = ['SS','VIS','AUD']
nL_all = [];    nL_2TH_all = [];    nL_2RT_all = [];    nL_not2RT_all = []
for regi in tqdm(regionNameList):
    pa = copy.deepcopy(pa_0)
    regionNameColor_s = pa.setSourceRegion(regi,color = [(1, 0, 1)])
    nL_ = pa.getNeuronList(thresholdNum=thresholdNum,prop_=prop_,exclude='0')
    regionNameColor_t = pa.setTargetRegion('TH',color = [(0, 1, 0)])
    nL_2TH = pa.getNeuronList(thresholdNum=thresholdNum,prop_=prop_,exclude='0')
    regionNameColor_t = pa.setTargetRegion('RT',color = [(0, 1, 0)])
    nL_2RT = pa.getNeuronList(thresholdNum=thresholdNum,prop_=prop_,exclude='0')
    nL_not2RT = nlID.listAddInfo(nlID.ID2List( set(nlID.list2ID(nL_2TH)).difference(set(nlID.list2ID(nL_2RT))) ))
    nL_all.append(nL_)
    nL_2TH_all.append(nL_2TH)
    nL_2RT_all.append(nL_2RT)
    nL_not2RT_all.append(nL_not2RT)
with open(dirName+'neuronList.pkl','wb') as f: 
    pickle.dump([nL_all,nL_2TH_all,nL_2RT_all,nL_not2RT_all],f)
# In[2]
def regionPick(nL_,layer_='p',position_=2):
    lab_ = [];  nL_True = [];  nL_False = []
    for n in nL_:
        if layer_.isdigit():
            if layer_ in n['region']:
                lab_.append(True)
                nL_True.append(n)
            else:
                lab_.append(False)
                nL_False.append(n)
        else:
            if n['region'][position_] == layer_ and \
                (n['region'][position_+1].isdigit() or n['region'][position_+1]=='-'):
                lab_.append(True)
                nL_True.append(n)
            else:
                lab_.append(False)
                nL_False.append(n)
    return lab_, nL_True, nL_False

# _, _, neuronList_SS2TH_ = regionPick(neuronList_SS2TH,layer_='p',position_=len(regionNameColor0[0])) # for h

# In[2-1]
with open(dirName+'neuronList.pkl','rb') as f: 
    nL_all,nL_2TH_all,nL_2RT_all,nL_not2RT_all = pickle.load(f)
    
rate_withRT_5 = [];     rate_noRT_5 = [];     rate_withRT_6 = [];     rate_noRT_6 = []
xLabel_5 = [];      xLabel_6 = [];      p_all = []
for ii in range(len(regionNameList)):
    layer_ = '5'
    # _, nL_5, _ = regionPick(nL_all[ii],layer_=layer_,position_=len(regionNameColor_s[0])) # for 5, 6, p
    _, nL_2RT_5, _ = regionPick(nL_2RT_all[ii],layer_=layer_,position_=len(regionNameColor_s[0])) # for 5, 6, p
    _, nL_not2RT_5, _ = regionPick(nL_not2RT_all[ii],layer_=layer_,position_=len(regionNameColor_s[0])) # for 5, 6, p
    
    layer_ = '6'
    # _, nL_6, _ = regionPick(nL_all[ii],layer_=layer_,position_=len(regionNameColor_s[0])) # for 5, 6, p
    _, nL_2RT_6, _ = regionPick(nL_2RT_all[ii],layer_=layer_,position_=len(regionNameColor_s[0])) # for 5, 6, p
    _, nL_not2RT_6, _ = regionPick(nL_not2RT_all[ii],layer_=layer_,position_=len(regionNameColor_s[0])) # for 5, 6, p
    
    rate_withRT_5.append(len(nL_2RT_5)/(len(nL_2RT_5)+len(nL_not2RT_5)))
    rate_noRT_5.append(len(nL_not2RT_5)/(len(nL_2RT_5)+len(nL_not2RT_5)))
    rate_withRT_6.append(len(nL_2RT_6)/(len(nL_2RT_6)+len(nL_not2RT_6)))
    rate_noRT_6.append(len(nL_not2RT_6)/(len(nL_2RT_6)+len(nL_not2RT_6)))
    xLabel_5.append('{}\n{} cells'.format(regionNameList[ii],len(nL_2RT_5)+len(nL_not2RT_5)))
    xLabel_6.append('{}\n{} cells'.format(regionNameList[ii],len(nL_2RT_6)+len(nL_not2RT_6)))
    _,p_ = scipy.stats.fisher_exact([ [len(nL_2RT_5),len(nL_not2RT_5)], [len(nL_2RT_6),len(nL_not2RT_6)] ])
    p_all.append(p_)

# In[2-2]
figsize = (4, 2)
fig1 = plt.figure(figsize=figsize)
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.4
xtick=np.asarray(range(len(xLabel_5)))
ax1.bar(x=xtick,width=bar_width,height=np.asanyarray(rate_withRT_5)*100,label='With RT collateral',color='cornflowerblue')
ax1.bar(x=xtick,width=bar_width,height=np.asanyarray(rate_noRT_5)*100,label='No RT collateral',color='darkorange',bottom=np.asanyarray(rate_withRT_5)*100)
# ax1.invert_yaxis()
plt.xticks(xtick, xLabel_5,rotation=45)
plt.ylim(0,110)
plt.ylabel('%')
plt.legend()
plt.title('Layer 5')
plt.savefig(dirName+'barGraph_RTvsNoRT_percentage_5.pdf',format='pdf')

figsize = (4, 2)
fig1 = plt.figure(figsize=figsize)
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.4
xtick=np.asarray(range(len(xLabel_6)))
ax1.bar(x=xtick,width=bar_width,height=np.asanyarray(rate_withRT_6)*100,label='With RT collateral',color='cornflowerblue')
ax1.bar(x=xtick,width=bar_width,height=np.asanyarray(rate_noRT_6)*100,label='No RT collateral',color='darkorange',bottom=np.asanyarray(rate_withRT_6)*100)
# ax1.invert_yaxis()
plt.xticks(xtick, xLabel_6,rotation=45)
plt.ylim(0,110)
plt.ylabel('%')
plt.legend()
plt.title('Layer 6')
plt.savefig(dirName+'barGraph_RTvsNoRT_percentage_6.pdf',format='pdf')

# In[2-3]
figsize = (5, 2)
fig1 = plt.figure(figsize=figsize)
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.4
xtick=np.asarray(range(len(regionNameList)))
ax1.bar(x=xtick,width=bar_width,height=np.asanyarray(rate_withRT_5)*100,label='L5 cells with RT collateral',color='cornflowerblue')
ax1.bar(x=xtick,width=bar_width,height=np.asanyarray(rate_noRT_5)*100,label='L5 cells, no RT collateral',color='darkorange',bottom=np.asanyarray(rate_withRT_5)*100)
ax1.bar(x=xtick+bar_width,width=bar_width,height=np.asanyarray(rate_withRT_6)*100,label='L6 cells with RT collateral',color='blue')
ax1.bar(x=xtick+bar_width,width=bar_width,height=np.asanyarray(rate_noRT_6)*100,label='L6 cells, no RT collateral',color='orangered',bottom=np.asanyarray(rate_withRT_6)*100)
# ax1.invert_yaxis()
plt.xticks(xtick+bar_width/2, regionNameList,rotation=0)
plt.ylim(0,110)
plt.ylabel('%')
plt.legend()
# plt.title('p = {:.3f} \n(Fisher exact test)'.format(', '.join(map(float, np.asarray(p_all)))))
plt.savefig(dirName+'barGraph_RTvsNoRT_percentage_5vs6.pdf',format='pdf')
pd.DataFrame(p_all).to_csv(dirName+'barGraph_RTvsNoRT_percentage_5vs6_pValue.csv',sep=',',index=True,header=True)

# In[3]
with open('../resource/PFC_subRegion_2_RT_20210115/neuronList.pkl','rb') as f: 
    nL_all,nL_2TH_all,nL_2RT_all,nL_not2RT_all = pickle.load(f)
nL_2RT_all_PFC = [];    nL_not2RT_all_PFC = []
for ii in range(len(nL_all)):
    nL_2RT_all_PFC.extend(nL_2RT_all[ii])
    nL_not2RT_all_PFC.extend(nL_not2RT_all[ii])
    
with open('../resource/SS_VIS_AUD_2_RT_20210115/neuronList.pkl','rb') as f: 
    nL_all,nL_2TH_all,nL_2RT_all,nL_not2RT_all = pickle.load(f)
nL_2RT_all_Sensory = [];    nL_not2RT_all_Sensory = []
for ii in range(len(nL_all)):
    nL_2RT_all_Sensory.extend(nL_2RT_all[ii])
    nL_not2RT_all_Sensory.extend(nL_not2RT_all[ii])
    
nL_2RT_all = [];    nL_2RT_all.append(nL_2RT_all_PFC);      nL_2RT_all.append(nL_2RT_all_Sensory)
nL_not2RT_all = [];    nL_not2RT_all.append(nL_not2RT_all_PFC);      nL_not2RT_all.append(nL_not2RT_all_Sensory)

dirName = '../resource/PFC_vs_Sensory_2_RT_20210115/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
regionNameList = ['Frontal cortex','Sensory cortex']

rate_withRT_5 = [];     rate_noRT_5 = [];     rate_withRT_6 = [];     rate_noRT_6 = []
xLabel_5 = [];      xLabel_6 = [];      p_all = []
for ii in range(len(regionNameList)):
    layer_ = '5'
    _, nL_2RT_5, _ = regionPick(nL_2RT_all[ii],layer_=layer_,position_=len(regionNameColor_s[0])) # for 5, 6, p
    _, nL_not2RT_5, _ = regionPick(nL_not2RT_all[ii],layer_=layer_,position_=len(regionNameColor_s[0])) # for 5, 6, p
    
    layer_ = '6'
    _, nL_2RT_6, _ = regionPick(nL_2RT_all[ii],layer_=layer_,position_=len(regionNameColor_s[0])) # for 5, 6, p
    _, nL_not2RT_6, _ = regionPick(nL_not2RT_all[ii],layer_=layer_,position_=len(regionNameColor_s[0])) # for 5, 6, p
    
    rate_withRT_5.append(len(nL_2RT_5)/(len(nL_2RT_5)+len(nL_not2RT_5)))
    rate_noRT_5.append(len(nL_not2RT_5)/(len(nL_2RT_5)+len(nL_not2RT_5)))
    rate_withRT_6.append(len(nL_2RT_6)/(len(nL_2RT_6)+len(nL_not2RT_6)))
    rate_noRT_6.append(len(nL_not2RT_6)/(len(nL_2RT_6)+len(nL_not2RT_6)))
    xLabel_5.append('{}\n{} cells'.format(regionNameList[ii],len(nL_2RT_5)+len(nL_not2RT_5)))
    xLabel_6.append('{}\n{} cells'.format(regionNameList[ii],len(nL_2RT_6)+len(nL_not2RT_6)))
    _,p_ = scipy.stats.fisher_exact([ [len(nL_2RT_5),len(nL_not2RT_5)], [len(nL_2RT_6),len(nL_not2RT_6)] ])
    p_all.append(p_)
    if ii == 0:
        n1 = len(nL_2RT_5);     n2 = len(nL_not2RT_5)
        n3 = len(nL_2RT_6);     n4 = len(nL_not2RT_6)
    else:
        _,p_5 = scipy.stats.fisher_exact([[n1,n2], [len(nL_2RT_5),len(nL_not2RT_5)]])
        _,p_6 = scipy.stats.fisher_exact([[n3,n4], [len(nL_2RT_6),len(nL_not2RT_6)]])

# In[3-2]
figsize = (1.5, 2)
fig1 = plt.figure(figsize=figsize)
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.4
xtick=np.asarray(range(len(xLabel_5)))
ax1.bar(x=xtick,width=bar_width,height=np.asanyarray(rate_withRT_5)*100,label='With RT collateral',color='cornflowerblue')
ax1.bar(x=xtick,width=bar_width,height=np.asanyarray(rate_noRT_5)*100,label='No RT collateral',color='darkorange',bottom=np.asanyarray(rate_withRT_5)*100)
# ax1.invert_yaxis()
plt.xticks(xtick, xLabel_5,rotation=45)
plt.ylim(0,110)
plt.ylabel('%')
plt.legend()
plt.title('Layer 5\np = {:.3f} \n(Fisher exact test)'.format(p_5))
plt.savefig(dirName+'barGraph_RTvsNoRT_percentage_5.pdf',format='pdf')

figsize = (1.5, 2)
fig1 = plt.figure(figsize=figsize)
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.4
xtick=np.asarray(range(len(xLabel_6)))
ax1.bar(x=xtick,width=bar_width,height=np.asanyarray(rate_withRT_6)*100,label='With RT collateral',color='blue')
ax1.bar(x=xtick,width=bar_width,height=np.asanyarray(rate_noRT_6)*100,label='No RT collateral',color='orangered',bottom=np.asanyarray(rate_withRT_6)*100)
# ax1.invert_yaxis()
plt.xticks(xtick, xLabel_6,rotation=45)
plt.ylim(0,110)
plt.ylabel('%')
plt.legend()
plt.title('Layer 6\np = {:.3f} \n(Fisher exact test)'.format(p_6))
plt.savefig(dirName+'barGraph_RTvsNoRT_percentage_6_1.pdf',format='pdf')

# In[5-2] show soma in SS
centroidList = pa.getArborCentroid(neuronList=nL_2RT,regionName=regionNameColor_t[0],ipsi=True)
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
# neuronvis.addRegion(regionNameColor_s[0]+'p',[(0.5,0.5,0.5)])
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
re.setRegion(regionName='RT',regionColor=[0.8,0.8,0.8])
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

