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
import GeometryAdapter
import BrainRegion as BR 
pa_0 = PA.ProjectionAna()
import tensorflow as tf
import pickle
from tqdm import tqdm
# sys.setrecursionlimit(100000)
import math
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats import multicomp


layer = [120, 400, 570, 850, 1200] # in micron, SS results employing ../neuronVis/LayerThickness.py
layerName = ['L1','L2/3','L4','L5','L6']

# In[0-0]
pa = copy.deepcopy(pa_0)
regionNameColor = ['SSp',[1,0,1]]
targetRegion = ['MOs',[0.5, 0.5, 0.5]]
# In[0]
# dirName = '../resource/SSp_subRegion_2_MOp_20230707/'
dirName = '../resource/'+regionNameColor[0]+'_subRegion_2_'+targetRegion[0]+'_20230718/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
    
# In[0-1] get sub region name
br = BR.BrainRegion()
br.praseJson()
subbr = br.getRegion(regionNameColor[0]).children
subbrList = []
for child in subbr:
    if not ('1' in child.name or '2' in child.name or '4' in child.name or '5' in child.name or '6' in child.name):
        subbrList.append(child.name)
# In[0-2]
regionNameColor_t = pa.setTargetRegion(targetRegion[0],color = targetRegion[1])
endP_all = []; somaP_all = []; neuronList_all = []
propIpsi_all = [];    propContra_all = []
propIpsi_mean = [];    propContra_mean = []
for regionName in tqdm(subbrList):
    regionNameColor_s = pa.setSourceRegion(regionName, color = [1, 0, 1])

   # # In[0-3]
    neuronList = pa.getNeuronList(checkSwc=False,side='bilateral',prop_='project',thresholdNum=0)
    neuronList_all.append(neuronList)

    ## In[1] 
    endP = pa.getEndPosition() #_____________________
    endP_all.append(endP) #_____________________
    somaP,_ = pa.getSomaPosition() #_____________________
    somaP_all.append(somaP) #_____________________
        
    propIpsi_all.append(pa.propIpsi)
    propContra_all.append(pa.propContra)
    propIpsi_mean.append(np.mean(np.asarray(pa.propIpsi)))
    propContra_mean.append(np.mean(np.asarray(pa.propContra)))
with open((dirName+'prop.pkl'), 'wb') as f:
    pickle.dump([propIpsi_all,propContra_all], f)
# In[2] end vis
neuronvis = nv.neuronVis((800,600))
# neuronvis.addRegion(regionNameColor_s[0],regionNameColor_s[1])
neuronvis.addRegion(regionNameColor_t[0],regionNameColor_t[1])
ga = GeometryAdapter.GeometryAdapter()
ga.geometry.drawModel='points'
c_set = [[0.7, 0.7, 0], [1, 0, 1], [0, 0.7, 0], [1, 0, 0], [0, 0 ,0], [0, 1, 1], [0, 0, 0.7]]
c_setName = ['y','m','g','r','k','c','b']
ii = 0; jj = 0; neuronNum = []
X = []; Y = []
for endP in endP_all:
    # neuronvis.addRegion(subbrList[jj],c_set[jj])
    neuronNum.append(len(endP))
    for points in endP:
        for p in points:        
            # if points.xyz[2] < 5700:
            #     points.xyz[2] = 11400 - points.xyz[2] # mirror to right
            ga.geometry.addPoint(p.xyz,color = c_set[jj])
            if ii > 0:
                ga.geometry.addIndex(ii-1)
                ga.geometry.addIndex(ii)
            ii += 1
            if 1:#p.xyz[2] > 5700:
                X.append(p.xyz)
                Y.append(c_set[jj])
    jj += 1
neuronvis.render.addGeometry(ga.geometry)
neuronvis.render.setPointSize(5)
neuronvis.render.setBackgroundColor([1,1,1])
# neuronvis.clear(root=True,neurons=False,regions=False)
neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
neuronvis.render.savepng(dirName+'EndFrom_SSp_subRegionAll_dorsal.png')
neuronvis.render.setLookAt(eye=(0,0,20000),center=(0,0,0),up=(-1,0,0)) # right
neuronvis.render.savepng(dirName+'EndFrom_SSp_subRegionAll_right.png')
neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
neuronvis.render.savepng(dirName+'EndFrom_SSp_subRegionAll_posterior.png')
# neuronvis.render.setLookAt(eye=(0,-20000,20000),center=(0,0,0),up=(-1,-1,0))
neuronvis.render.run()  
neuronvis.render.savepng(dirName+'EndFrom_SSp_subRegionAll_.png')
neuronvis.render.closeWindow()

# In[2_1] soma vis
neuronvis = nv.neuronVis((800,600))
neuronvis.addRegion(regionNameColor[0],regionNameColor_t[1])
# neuronvis.addRegion(regionNameColor_t[0],regionNameColor_t[1])
ga = GeometryAdapter.GeometryAdapter()
ga.geometry.drawModel='points'
c_set = [[0.7, 0.7, 0], [1, 0, 1], [0, 0.7, 0], [1, 0, 0], [0, 0 ,0], [0, 1, 1], [0, 0, 0.7]]
c_setName = ['y','m','g','r','k','c','b']
ii = 0; jj = 0; neuronNum = []
for endP in somaP_all:
    # neuronvis.addRegion(subbrList[jj],c_set[jj])
    neuronNum.append(len(endP))
    for points in endP:
        # for p in points:        
            if points.xyz[2] < 5700:
                points.xyz[2] = 11400 - points.xyz[2] # mirror to right
            ga.geometry.addPoint(points.xyz,color = c_set[jj])
            if ii > 0:
                ga.geometry.addIndex(ii-1)
                ga.geometry.addIndex(ii)
            ii += 1
    jj += 1
neuronvis.render.addGeometry(ga.geometry)
neuronvis.render.setPointSize(5)
neuronvis.render.setBackgroundColor([1,1,1])
# neuronvis.clear(root=True,neurons=False,regions=False)
neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
neuronvis.render.savepng(dirName+'SomaFrom_SSp_subRegionAll_dorsal.png')
neuronvis.render.setLookAt(eye=(0,0,20000),center=(0,0,0),up=(-1,0,0)) # right
neuronvis.render.savepng(dirName+'SomaFrom_SSp_subRegionAll_right.png')
neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
neuronvis.render.savepng(dirName+'SomaFrom_SSp_subRegionAll_posterior.png')
# neuronvis.render.setLookAt(eye=(0,-20000,20000),center=(0,0,0),up=(-1,-1,0))
neuronvis.render.run()  
neuronvis.render.savepng(dirName+'SomaFrom_SSp_subRegionAll_.png')
neuronvis.render.closeWindow()

# In[2_2] neuron vis
neuronvis = nv.neuronVis((800,600))
neuronvis.addRegion('VISC',regionNameColor_t[1]) # Visceral area
neuronvis.addRegion('AI',regionNameColor_t[1]) # Agranular insular area
neuronvis.addRegion('ECT',regionNameColor_t[1]) # Ectorhinal area
neuronvis.addRegion('PERI',regionNameColor_t[1]) # Perirhinal area
neuronvis.addRegion('SSs',regionNameColor_t[1])
neuronvis.addRegion(regionNameColor[0],regionNameColor_t[1])
neuronvis.addRegion(regionNameColor_t[0],regionNameColor_t[1])
c_set = [[0.7, 0.7, 0], [1, 0, 1], [0, 0.7, 0], [1, 0, 0], [0, 0 ,0], [0, 1, 1], [0, 0, 0.7]]
c_setName = ['y','m','g','r','k','c','b']
ii = 0; jj = 0; neuronID_ex = []
for nList in neuronList_all:
    # neuronvis.addRegion(subbrList[jj],c_set[jj])
    neuron = nList[2]
    neuronID_ex.append(neuron['sampleid']+neuron['name'][:-4])
    neuronvis.addNeuronByID(neuron['sampleid'], neuron['name'],color=c_set[jj],somaColor=np.asanyarray(c_set[jj])/2,dendriteHide=True,mirrorToRight=True)
    jj += 1
neuronvis.render.setBackgroundColor([1,1,1])
neuronvis.render.setLineWidth(2)
# neuronvis.clear(root=True,neurons=False,regions=False)
neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
neuronvis.render.savepng(dirName+'exampleNeuron_dorsal.png')
neuronvis.render.setLookAt(eye=(0,0,20000),center=(0,0,0),up=(-1,0,0)) # right
neuronvis.render.savepng(dirName+'exampleNeuron_right.png')
neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
neuronvis.render.savepng(dirName+'exampleNeuron_posterior.png')
# neuronvis.render.setLookAt(eye=(0,-20000,20000),center=(0,0,0),up=(-1,-1,0))
neuronvis.render.run()  
neuronvis.render.savepng(dirName+'exampleNeuron_manual.png')
neuronvis.render.closeWindow()

# In[3] save color set
df = pd.DataFrame()
df['Region name'] = subbrList
df['Number of neurons'] = neuronNum
df['Color name'] = c_setName
df['RGB value'] = c_set
df['example ID'] = neuronID_ex
df.to_csv(dirName+'subRegionName_neuronNum_colorSet.csv')
# with open((dirName+'endP_somaP.pkl'), 'w') as f:
#     pickle.dump((endP_all,somaP_all), f) 

# In[4] machine learning
x = tf.keras.Input(shape=(3,))
y = tf.keras.layers.BatchNormalization()(x)
y = tf.keras.layers.Dense(128,activation='relu')(y)
y = tf.keras.layers.BatchNormalization()(y)
y = tf.keras.layers.Dense(256,activation='relu')(y)
y = tf.keras.layers.BatchNormalization()(y)
y = tf.keras.layers.Dense(512,activation='relu')(y)
y = tf.keras.layers.BatchNormalization()(y)
y = tf.keras.layers.Dense(1024,activation='relu')(y)
y = tf.keras.layers.BatchNormalization()(y)
y = tf.keras.layers.Dense(3,activation='sigmoid')(y)
model = tf.keras.Model(x,y)

model.compile(optimizer="rmsprop",loss="MSE")
epochs = 100
X_ = (np.asarray(X)/10) # in 10 micron
Y_ = np.asarray(Y)
model.fit(X_,Y_,epochs=epochs,batch_size=512,validation_split=0.0,shuffle=True)

# In[4_1] predict
# br = BR.BrainRegion()
# br.praseJson()
br1 = br.getRegion(regionNameColor_t[0])
br1.annotation()
mask = br1.readdata.astype(np.uint8)
X__ = []
for ii in range(np.shape(mask)[0]):
    for jj in range(np.shape(mask)[1]):
        for kk in range(np.shape(mask)[2]):
            if mask[ii,jj,kk]:
                X__.append([ii,jj,kk])
                X__.append([ii,jj,2*np.shape(mask)[2]-kk]) # mirror to right

Y__ = model.predict(np.asanyarray(X__))

# In[4_2] show result
neuronvis = nv.neuronVis((800,600))
ga = GeometryAdapter.GeometryAdapter()
ga.geometry.drawModel='points'
ii = 0
for jj in range(0,len(X__),21):
    p = np.asarray(X__[jj])*10
    ga.geometry.addPoint(p,color = Y__[jj].tolist())
    if ii > 0:
        ga.geometry.addIndex(ii-1)
        ga.geometry.addIndex(ii)
    ii += 1
neuronvis.render.addGeometry(ga.geometry)
neuronvis.render.setPointSize(5)
neuronvis.render.setBackgroundColor([1,1,1])
neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
neuronvis.render.savepng(dirName+'EndFittingFrom_SSp_subRegionAll_dorsal.png')
neuronvis.render.setLookAt(eye=(0,0,20000),center=(0,0,0),up=(-1,0,0)) # right
neuronvis.render.savepng(dirName+'EndFittingFrom_SSp_subRegionAll_right.png')
neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
neuronvis.render.savepng(dirName+'EndFittingFrom_SSp_subRegionAll_posterior.png')
# neuronvis.render.setLookAt(eye=(0,-20000,20000),center=(0,0,0),up=(-1,-1,0))
neuronvis.render.run()  
neuronvis.render.savepng(dirName+'EndFittingFrom_SSp_subRegionAll_.png')
neuronvis.render.closeWindow()

# In[5] compare projecting strength of MOp with MOs
dirName = '../resource/SSp_subRegion_2_MOpVsMOs_20230718/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
with open(('../resource/SSp_subRegion_2_MOpVsMOs_20230718/SSp_subRegion_2_MOp_20230718/prop.pkl'), 'rb') as f:
    [ipsi_MOp,contra_MOp] = pickle.load(f)
with open(('../resource/SSp_subRegion_2_MOpVsMOs_20230718/SSp_subRegion_2_MOs_20230718/prop.pkl'), 'rb') as f:
    [ipsi_MOs,contra_MOs] = pickle.load(f)
# In[5-1]
regionNum = len(subbrList)
ipsi_MOp_mean = []; contra_MOp_mean = []
ipsi_MOs_mean = []; contra_MOs_mean = []
ipsi_MOp_sem = []; contra_MOp_sem = []
ipsi_MOs_sem = []; contra_MOs_sem = []
for ii in range(regionNum):
    ipsi_MOp_mean.append(np.asarray(ipsi_MOp[ii]).mean())
    contra_MOp_mean.append(np.asarray(contra_MOp[ii]).mean())
    ipsi_MOs_mean.append(np.asarray(ipsi_MOs[ii]).mean())
    contra_MOs_mean.append(np.asarray(contra_MOs[ii]).mean())
    
    ipsi_MOp_sem.append(np.asarray(ipsi_MOp[ii]).std()/math.sqrt(len(ipsi_MOp[0])) )
    contra_MOp_sem.append(np.asarray(contra_MOp[ii]).std()/math.sqrt(len(contra_MOp[0])) )
    ipsi_MOs_sem.append(np.asarray(ipsi_MOs[ii]).std()/math.sqrt(len(ipsi_MOs[0])) )
    contra_MOs_sem.append(np.asarray(contra_MOs[ii]).std()/math.sqrt(len(contra_MOs[0])) )

# In[5-2]
fig1 = plt.figure()
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.3
xtick=np.asarray(range(regionNum))
ax1.bar(x=xtick-bar_width/2,height=np.asanyarray(ipsi_MOp_mean)/1000,width=bar_width,label='MOp-ipsi',color=[0.5,0,0.5])
ax1.bar(x=xtick+bar_width/2,height=np.asanyarray(ipsi_MOs_mean)/1000,width=bar_width,label='MOs-ipsi',color=[0,0.5,0])
plt.xticks(xtick, subbrList)
plt.ylabel('Mean axon length (mm)')
plt.legend()
plt.errorbar(x=xtick-bar_width/2,y=np.asanyarray(ipsi_MOp_mean)/1000,yerr=np.asanyarray(ipsi_MOp_sem)/1000,
             fmt='+',ms=0,ecolor=[0.5,0,0.5],color=[0.5,0,0.5],elinewidth=1,capsize=2,capthick=1)
plt.errorbar(x=xtick+bar_width/2,y=np.asanyarray(ipsi_MOs_mean)/1000,yerr=np.asanyarray(ipsi_MOs_sem)/1000,
             fmt='+',ms=0,ecolor=[0,0.5,0],color=[0,0.5,0],elinewidth=1,capsize=2,capthick=1)
plt.savefig(dirName+'barGraph_ipsi_axonLength_in_MOp_vs_MOs.pdf',format='pdf')
# In[5-2]
fig1 = plt.figure()
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.3
xtick=np.asarray(range(regionNum))
ax1.bar(x=xtick-bar_width/2,height=np.asanyarray(contra_MOp_mean)/1000,width=bar_width,label='MOp-contra',color=[0.5,0,0.5])
ax1.bar(x=xtick+bar_width/2,height=np.asanyarray(contra_MOs_mean)/1000,width=bar_width,label='MOs-contra',color=[0,0.5,0])
plt.xticks(xtick, subbrList)
plt.ylabel('Mean axon length (mm)')
plt.ylim([0,3.5])
plt.legend()
plt.errorbar(x=xtick-bar_width/2,y=np.asanyarray(contra_MOp_mean)/1000,yerr=np.asanyarray(contra_MOp_sem)/1000,
             fmt='+',ms=0,ecolor=[0.5,0,0.5],color=[0.5,0,0.5],elinewidth=1,capsize=2,capthick=1)
plt.errorbar(x=xtick+bar_width/2,y=np.asanyarray(contra_MOs_mean)/1000,yerr=np.asanyarray(contra_MOs_sem)/1000,
             fmt='+',ms=0,ecolor=[0,0.5,0],color=[0,0.5,0],elinewidth=1,capsize=2,capthick=1)
plt.savefig(dirName+'barGraph_contra_axonLength_in_MOp_vs_MOs.pdf',format='pdf')

# # In[5-3]  2 way anova
# data0 = pd.DataFrame()
# Length_ipsi_MOp = [];       Region2p = []
# Length_ipsi_MOs = [];       Region2s = []
# for ii in range(regionNum):
#     Length_ipsi_MOp.extend(ipsi_MOp[ii])
#     Region2p.extend([subbrList[ii]]*len(ipsi_MOp[ii]))
    
#     Length_ipsi_MOs.extend(ipsi_MOs[ii])
#     Region2s.extend([subbrList[ii]]*len(ipsi_MOs[ii]))

# Length_ipsi_MOp.extend(Length_ipsi_MOs)
# Region2p.extend(Region2s)
# data0['Length'] = Length_ipsi_MOp
# data0['Source'] = Region2p
# data0['Target'] = ['MOp']*(len(Region2p)-len(Region2s)) + ['MOs']*len(Region2s)

# model = ols('Length~Source+Target+Source:Target',data=data0).fit()
# anova_results = sm.stats.anova_lm(model)
# print(anova_results)

# mc = multicomp.MultiComparison(data0['Length'],data0['Source'])
# tukeyhsd_results = mc.tukeyhsd()
# print(tukeyhsd_results)
# mc = multicomp.MultiComparison(data0['Length'],data0['Target'])
# tukeyhsd_results = mc.tukeyhsd()
# print(tukeyhsd_results)

# res2 = multicomp.pairwise_tukeyhsd(data0['Length'],data0['Source'])
# print(res2)

# # xvals = np.arange(21)
# # fig1 = plt.figure()
# # plt.plot(xvals, res2.meandiffs, 'o')
# # errors = np.ravel(np.diff(res2.confint)/2)
# # plt.errorbar(xvals, res2.meandiffs, yerr=errors, ls='dotted')
# # pair_labels = mc.groupsunique[np.column_stack(res2._multicomp.pairindices)]
# # # plt.xticks(xvals, pair_labels.all())

# In[3-2] one way ANOVA
# MOp_ = ipsi_MOp;    MOs_ = ipsi_MOs;    name__ = 'ipsi'
MOp_ = contra_MOp;    MOs_ = contra_MOs;    name__ = 'contra'
p_anova = [];       p_tukeyhsd = []
ii = 0
for regi_ in subbrList:
    data0 = pd.DataFrame()
    data0['Length'] = MOp_[ii]
    data0['Target'] = 'MOp'
    data1 = pd.DataFrame()
    data1['Length'] = MOs_[ii]
    data1['Target'] = 'MOs'
    data = pd.concat([data0,data1],axis=0)
    model = ols('Length ~ Target', data=data).fit()
    anova_results = sm.stats.anova_lm(model, typ=2)
    mc = multicomp.MultiComparison(data['Length'],data['Target'])
    tukeyhsd_results = mc.tukeyhsd()
    # print(anova_results)
    # print(tukeyhsd_results)
    p_anova.append(anova_results.iloc[0,-1])
    p_tukeyhsd.append(tukeyhsd_results.pvalues[0])
    ii += 1

res = pd.DataFrame()
res['p_ANOVA'] = p_anova
res['p_tukeyhsd'] = p_tukeyhsd
# res = res.set_index(pd.Index(pa.subbrUnique_))
res = res.set_index(pd.Index(subbrList))

res.to_csv(dirName+'barGraph_axonLength_in_{}_MOp_vs_MOs_pValue.csv'.format(name__),sep=',',index=True,header=True)









