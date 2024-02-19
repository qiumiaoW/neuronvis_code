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


# In[0-0]
pa = copy.deepcopy(pa_0)
prop_ = 'terminal'
thresholdNum = 5
regionNameColor_s = pa.setSourceRegion('ORB',color = [(1, 0, 1)])
nL_ = pa.getNeuronList(thresholdNum=thresholdNum,prop_=prop_,exclude='0')
regionNameColor_t = pa.setTargetRegion('TH',color = [(0, 1, 0)])
nL_2TH = pa.getNeuronList(thresholdNum=thresholdNum,prop_=prop_,exclude='0')
regionNameColor_t = pa.setTargetRegion('RT',color = [(0, 1, 0)])
nL_2RT = pa.getNeuronList(thresholdNum=thresholdNum,prop_=prop_,exclude='0')
nL_not2RT = nlID.listAddInfo(nlID.ID2List( set(nlID.list2ID(nL_2TH)).difference(set(nlID.list2ID(nL_2RT))) ))
# In[0-1]
dirName = '../resource/'+regionNameColor_s[0]+'2'+regionNameColor_t[0]+'_20240111/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
# In[1]
regionNameColor_t = pa.setTargetRegion('MD',color = [(0, 1, 0)])
nL_2RT_2MD = pa.getNeuronList(neuronList=nL_2RT,thresholdNum=thresholdNum,prop_=prop_,exclude='0')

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

layer_ = '5'
_, nL_5, _ = regionPick(nL_,layer_=layer_,position_=len(regionNameColor_s[0])) # for 5, 6, p
_, nL_2RT_5, _ = regionPick(nL_2RT,layer_=layer_,position_=len(regionNameColor_s[0])) # for 5, 6, p
_, nL_not2RT_5, _ = regionPick(nL_not2RT,layer_=layer_,position_=len(regionNameColor_s[0])) # for 5, 6, p

layer_ = '6'
_, nL_6, _ = regionPick(nL_,layer_=layer_,position_=len(regionNameColor_s[0])) # for 5, 6, p
_, nL_2RT_6, _ = regionPick(nL_2RT,layer_=layer_,position_=len(regionNameColor_s[0])) # for 5, 6, p
_, nL_not2RT_6, _ = regionPick(nL_not2RT,layer_=layer_,position_=len(regionNameColor_s[0])) # for 5, 6, p

# layer_ = 'p'
# _, nL_SS_5, _ = regionPick(neuronList_SS,layer_=layer_,position_=len(regionNameColor0[0])) # for 5, 6, p
# _, nL_SS2RT_5, _ = regionPick(neuronList_SS2RT,layer_=layer_,position_=len(regionNameColor0[0])) # for 5, 6, p
# _, nL_SS2TH_5, _ = regionPick(neuronList_SS2TH,layer_=layer_,position_=len(regionNameColor0[0])) # for 5, 6, p
# _, nL_VIS_5, _ = regionPick(neuronList_VIS,layer_=layer_,position_=len(regionNameColor1[0])) # for 5, 6, p
# _, nL_VIS2RT_5, _ = regionPick(neuronList_VIS2RT,layer_=layer_,position_=len(regionNameColor1[0])) # for 5, 6, p
# _, nL_VIS2TH_5, _ = regionPick(neuronList_VIS2TH,layer_=layer_,position_=len(regionNameColor1[0])) # for 5, 6, p
# _, nL_AUD_5, _ = regionPick(neuronList_AUD,layer_=layer_,position_=len(regionNameColor2[0])) # for 5, 6, p
# _, nL_AUD2RT_5, _ = regionPick(neuronList_AUD2RT,layer_=layer_,position_=len(regionNameColor2[0])) # for 5, 6, p
# _, nL_AUD2TH_5, _ = regionPick(neuronList_AUD2TH,layer_=layer_,position_=len(regionNameColor2[0])) # for 5, 6, p

# layer_ = 'h'
# _, _, nL_SS_6 = regionPick(neuronList_SS,layer_='p',position_=len(regionNameColor0[0])) # for 5, 6, p
# _, _, nL_SS2RT_6 = regionPick(neuronList_SS2RT,layer_='p',position_=len(regionNameColor0[0])) # for 5, 6, p
# _, _, nL_SS2TH_6 = regionPick(neuronList_SS2TH,layer_='p',position_=len(regionNameColor0[0])) # for 5, 6, p
# _, _, nL_VIS_6 = regionPick(neuronList_VIS,layer_='p',position_=len(regionNameColor1[0])) # for 5, 6, p
# _, _ , nL_VIS2RT_6= regionPick(neuronList_VIS2RT,layer_='p',position_=len(regionNameColor1[0])) # for 5, 6, p
# _, _, nL_VIS2TH_6 = regionPick(neuronList_VIS2TH,layer_='p',position_=len(regionNameColor1[0])) # for 5, 6, p
# _, _, nL_AUD_6 = regionPick(neuronList_AUD,layer_='p',position_=len(regionNameColor2[0])) # for 5, 6, p
# _, _, nL_AUD2RT_6 = regionPick(neuronList_AUD2RT,layer_='p',position_=len(regionNameColor2[0])) # for 5, 6, p
# _, _, nL_AUD2TH_6 = regionPick(neuronList_AUD2TH,layer_='p',position_=len(regionNameColor2[0])) # for 5, 6, p

# In[2-1]
rate_5_ = [len(nL_2RT_5)/len(nL_5)]
rate_6_ = [len(nL_2RT_6)/len(nL_6)]
_,p_ = scipy.stats.fisher_exact([ [len(nL_2RT_5),len(nL_5)-len(nL_2RT_5)], [len(nL_2RT_6),len(nL_6)-len(nL_2RT_6)] ])

# In[2-2]
figsize = (1, 2)
xLabel = ['ORB']
fig1 = plt.figure(figsize=figsize)
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.4
xtick=np.asarray(range(len(xLabel)))
ax1.bar(x=xtick,width=bar_width,height=np.asanyarray(rate_5_)*100,label='Layer 5',color='orange')
ax1.bar(x=xtick+bar_width,width=bar_width,height=np.asanyarray(rate_6_)*100,label='Layer 6',color='orangered')
# ax1.invert_yaxis()
plt.xticks(xtick+bar_width/2, xLabel)
plt.ylim(0,35)
plt.ylabel('Percentage of neurons\nprojecting to RT (%)')
plt.legend()
plt.title('p = {:.3f} \n(Fisher exact test)'.format(p_))

plt.savefig(dirName+'barGraph_RT_percentage_5vs6.pdf',format='pdf')

# In[2-3]
# dateF_ = pd.DataFrame()
# dateF_['ORB'] = [len(nL_2RT_5)*100/(len(nL_2RT_5)+len(nL_2RT_6)), len(nL_2RT_6)*100/(len(nL_2RT_5)+len(nL_2RT_6))]
# dateF_ = dateF_.set_index(pd.Index(['Layer 5','Layer 6']))
# _,p_ = scipy.stats.fisher_exact([ [len(nL_2RT_5),len(nL_2RT_6)], [len(nL_2RT_6),len(nL_2RT_5)] ])

# # dateF_.T.plot.bar(stacked=True, color=("orange", "orangered"))

# figsize = (1, 2)
# xLabel = ['ORB']
# fig1 = plt.figure(figsize=figsize)
# ax1 = fig1.add_subplot(1, 1, 1)  
# bar_width = 0.4
# xtick=np.asarray(range(len(xLabel)))
# ax1.bar(x=xtick,width=bar_width,height=dateF_.T['Layer 5'],label='Layer 5',color='orange')
# ax1.bar(x=xtick,width=bar_width,height=dateF_.T['Layer 6'],label='Layer 6',color='orangered',bottom=dateF_.T['Layer 5'])
# # ax1.invert_yaxis()
# plt.xticks(xtick, xLabel)
# plt.xlim(-0.5,0.5)
# plt.ylim(0,110)
# plt.ylabel('Percentage of neurons\nprojecting to RT (%)')
# plt.legend()
# plt.title('p = {:.3f} \n(Fisher exact test)'.format(p_))

# plt.savefig(dirName+'barGraph_RT_percentage_5vs6_rate.pdf',format='pdf')

# In[2-4]
rate_withRT = [ len(nL_2RT_5)/(len(nL_2RT_5)+len(nL_not2RT_5)), len(nL_2RT_6)/(len(nL_2RT_6)+len(nL_not2RT_6)) ]
rate_noRT = [ len(nL_not2RT_5)/(len(nL_2RT_5)+len(nL_not2RT_5)), len(nL_not2RT_6)/(len(nL_2RT_6)+len(nL_not2RT_6)) ]
_,p_ = scipy.stats.fisher_exact([ [len(nL_2RT_5),len(nL_not2RT_5)], [len(nL_2RT_6),len(nL_not2RT_6)] ])

figsize = (1.5, 2)
xLabel = ['Layer 5\n{} cells'.format(len(nL_2RT_5)+len(nL_not2RT_5)), 'Layer 6\n{} cells'.format(len(nL_2RT_6)+len(nL_not2RT_6))]
fig1 = plt.figure(figsize=figsize)
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.4
xtick=np.asarray(range(len(xLabel)))
ax1.bar(x=xtick,width=bar_width,height=np.asanyarray(rate_withRT)*100,label='With RT collateral',color='orange')
ax1.bar(x=xtick,width=bar_width,height=np.asanyarray(rate_noRT)*100,label='No RT collateral',color='orangered',bottom=np.asanyarray(rate_withRT)*100)
# ax1.invert_yaxis()
plt.xticks(xtick, xLabel)
plt.ylim(0,110)
plt.ylabel('%')
plt.legend()
plt.title('{}\np = {:.3f} \n(Fisher exact test)'.format(regionNameColor_s[0],p_))

plt.savefig(dirName+'barGraph_RTvsNoRT_percentage_5vs6.pdf',format='pdf')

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

