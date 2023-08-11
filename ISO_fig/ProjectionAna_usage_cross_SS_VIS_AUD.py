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
from tqdm import tqdm
import NeuronListID as NLID
nlID = NLID.NeuronListID()
import scipy

layer = [120, 400, 570, 850, 1200] # in micron, SS results employing ../neuronVis/LayerThickness.py
layerName = ['L1','L2/3','L4','L5','L6']
layer_ = ['1','2/3','4','5','6a','6b']
regionNameColor0 = ['SS', [1.0,0.5,1.0]]
regionNameColor1 = ['VIS', [0.5,1.0,0.5]]
regionNameColor2 = ['AUD', [0.5,0.5,1.0]]
thresholdNum = 0
prop_ = 'project'

# In[0-0]
pa = copy.deepcopy(pa_0)
regionNameColor_s = pa.setSourceRegion(regionNameColor0[0],regionNameColor0[1])
neuronList_0 = pa.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=thresholdNum,prop_=prop_)
regionNameColor_t = pa.setTargetRegion(regionNameColor1[0],regionNameColor1[1])
neuronList_0_1 = pa.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=thresholdNum,prop_=prop_)
regionNameColor_t = pa.setTargetRegion(regionNameColor2[0],regionNameColor2[1])
neuronList_0_2 = pa.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=thresholdNum,prop_=prop_)
neuronList_0_1_2 = pa.getNeuronList(neuronList=neuronList_0_1,checkSwc=False,side='bilateral',thresholdNum=thresholdNum,prop_=prop_)
# # In[0-1]
pa = copy.deepcopy(pa_0)
regionNameColor_s = pa.setSourceRegion(regionNameColor1[0],regionNameColor1[1])
neuronList_1 = pa.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=thresholdNum,prop_=prop_)
regionNameColor_t = pa.setTargetRegion(regionNameColor0[0],regionNameColor0[1])
neuronList_1_0 = pa.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=thresholdNum,prop_=prop_)
regionNameColor_t = pa.setTargetRegion(regionNameColor2[0],regionNameColor2[1])
neuronList_1_2 = pa.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=thresholdNum,prop_=prop_)
neuronList_1_0_2 = pa.getNeuronList(neuronList=neuronList_1_0,checkSwc=False,side='bilateral',thresholdNum=thresholdNum,prop_=prop_)
# # In[0-2]
pa = copy.deepcopy(pa_0)
regionNameColor_s = pa.setSourceRegion(regionNameColor2[0],regionNameColor2[1])
neuronList_2 = pa.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=thresholdNum,prop_=prop_)
regionNameColor_t = pa.setTargetRegion(regionNameColor0[0],regionNameColor0[1])
neuronList_2_0 = pa.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=thresholdNum,prop_=prop_)
regionNameColor_t = pa.setTargetRegion(regionNameColor1[0],regionNameColor1[1])
neuronList_2_1 = pa.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=thresholdNum,prop_=prop_)
neuronList_2_0_1 = pa.getNeuronList(neuronList=neuronList_2_0,checkSwc=False,side='bilateral',thresholdNum=thresholdNum,prop_=prop_)

# In[1-0]
dirName = '../resource/cross_SS_VIS_AUD_20230724/'
if not os.path.exists(dirName):
    os.mkdir(dirName)

dirName = dirName+'SS_VIS_AUD/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
    
# In[1-1-1] Fisher exact test
_,p0 = scipy.stats.fisher_exact([ [len(neuronList_0_1),len(neuronList_0)-len(neuronList_0_1)], [len(neuronList_0_2),len(neuronList_0)-len(neuronList_0_2)] ])
_,p1 = scipy.stats.fisher_exact([ [len(neuronList_1_0),len(neuronList_1)-len(neuronList_1_0)], [len(neuronList_1_2),len(neuronList_1)-len(neuronList_1_2)] ])
_,p2 = scipy.stats.fisher_exact([ [len(neuronList_2_0),len(neuronList_2)-len(neuronList_2_0)], [len(neuronList_2_1),len(neuronList_2)-len(neuronList_2_1)] ])

# In[1-1] bar plot
name_ = ['SStoVIS','SStoAUD','SStoVISandAUD','VIStoSS','VIStoAUD','VIStoSSandAUD','AUDtoSS','AUDtoVIS','AUDtoSSandVIS']
pecentage_ = [len(neuronList_0_1)/len(neuronList_0),len(neuronList_0_2)/len(neuronList_0),len(neuronList_0_1_2)/len(neuronList_0),
              len(neuronList_1_0)/len(neuronList_1),len(neuronList_1_2)/len(neuronList_1),len(neuronList_1_0_2)/len(neuronList_1),
              len(neuronList_2_0)/len(neuronList_2),len(neuronList_2_1)/len(neuronList_2),len(neuronList_2_0_1)/len(neuronList_2),]
fig1 = plt.figure(figsize=(12,6))
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.7
xtick=np.asarray(range(len(pecentage_)))
ax1.bar(x=xtick[:3],height=np.asanyarray(pecentage_[:3])*100,width=bar_width,label='',color=regionNameColor0[1])
ax1.bar(x=xtick[3:6],height=np.asanyarray(pecentage_[3:6])*100,width=bar_width,label='',color=regionNameColor1[1])
ax1.bar(x=xtick[6:9],height=np.asanyarray(pecentage_[6:9])*100,width=bar_width,label='',color=regionNameColor2[1])
plt.xticks(xtick, name_)
plt.ylabel('Percentage of neurons (%)')
plt.title('p = {:.3f} {:.3f} {:.3f} (Fisher exact test)'.format(p0,p1,p2))
# plt.legend()
plt.savefig(dirName+'barGraph_projection_percentage.pdf',format='pdf')

# In[1-2] soma depth    
somaD = []
pa = copy.deepcopy(pa_0)
for nL_ in [neuronList_0_1, neuronList_0_2, neuronList_0_1_2, neuronList_1_0, neuronList_1_2, 
            neuronList_1_0_2, neuronList_2_0, neuronList_2_1, neuronList_2_0_1]:
    somaD.append(pa.getSomaDepth(neuronList=nL_))
# In[1-2-0] hist plot
jj = 0
for d in somaD:
    data = pd.DataFrame(d, columns=['Depth'])
    fig = plt.figure(figsize=(2,6))
    ax1 = fig.add_subplot(1, 1, 1)  
    ax1 = sns.kdeplot(data=data,y='Depth',color='k',bw_adjust=.5)
    ax1.set_ylabel("Depth ($\mu$m)")  
    ax1.set_ylim([0,1250])
    ax1.invert_yaxis()    
    # ax1.set_title('Somas in '+regionNameColor[0])
    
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
    
    fig.savefig((dirName+name_[jj]+'_{:0>3d}_somaLayerDistribution.pdf').format(len(d)),format='pdf')
    fig.savefig((dirName+name_[jj]+'_{:0>3d}_somaLayerDistribution.png').format(len(d)))
    jj += 1
# In[1-3] axon length
pa = copy.deepcopy(pa_0)
regionName0_sub,regionName0 = pa.getTargetRegion(neuronList=neuronList_0, st_level=11,root=regionNameColor0[0],higherLevel=True)
regionName1_sub,regionName1 = pa.getTargetRegion(neuronList=neuronList_1, st_level=11,root=regionNameColor1[0],higherLevel=True)
regionName2_sub,regionName2 = pa.getTargetRegion(neuronList=neuronList_2, st_level=11,root=regionNameColor2[0],higherLevel=True)

def getArborLengthEachLayer(neuronList,regionName_sub):
    ipsi1 = 0;      ipsi2 = 0;     ipsi4 = 0;     ipsi5 = 0;     ipsi6 = 0;
    for rn in tqdm(regionName_sub):
        ipsi,_ = pa.getArborLength(neuronList=neuronList,regionName=rn)
        if '1' in rn:
            ipsi1 = ipsi1 + np.asarray(ipsi)
        elif '2' in rn:
            ipsi2 = ipsi2 + np.asarray(ipsi)
        elif '4' in rn:
            ipsi4 = ipsi4 + np.asarray(ipsi)
        elif '5' in rn:
            ipsi5 = ipsi5 + np.asarray(ipsi)
        elif '6' in rn:
            ipsi6 = ipsi6 + np.asarray(ipsi)
            
    return [ipsi1, ipsi2, ipsi4, ipsi5, ipsi6]

# In[1-3-1] axon length
axonLength_0_1 = getArborLengthEachLayer(neuronList_0_1,regionName1_sub)
print('________________________________1/9')
axonLength_0_2 = getArborLengthEachLayer(neuronList_0_2,regionName2_sub)
print('________________________________2/9')
axonLength_0_1_2 = getArborLengthEachLayer(neuronList_0_1_2,regionName1_sub+regionName2_sub)
print('________________________________3/9')

axonLength_1_0 = getArborLengthEachLayer(neuronList_1_0,regionName0_sub)
print('________________________________4/9')
axonLength_1_2 = getArborLengthEachLayer(neuronList_1_2,regionName2_sub)
print('________________________________5/9')
axonLength_1_0_2 = getArborLengthEachLayer(neuronList_1_0_2,regionName0_sub+regionName2_sub)
print('________________________________6/9')

axonLength_2_0 = getArborLengthEachLayer(neuronList_2_0,regionName0_sub)
print('________________________________7/9')
axonLength_2_1 = getArborLengthEachLayer(neuronList_2_1,regionName1_sub)
print('________________________________8/9')
axonLength_2_0_1 = getArborLengthEachLayer(neuronList_2_0_1,regionName0_sub+regionName1_sub)
print('________________________________9/9')

# In[1-3-2] hist plot
jj = 0
for aL_ in [axonLength_0_1, axonLength_0_2, axonLength_0_1_2, axonLength_1_0, axonLength_1_2, 
            axonLength_1_0_2, axonLength_2_0, axonLength_2_1, axonLength_2_0_1]:
    aL_layer = np.asarray(aL_).mean(axis=1)
    fig1 = plt.figure(figsize=(2,6))
    ax1 = fig1.add_subplot(1, 1, 1)  
    bar_width = 0.7
    ytick=np.asarray(range(len(aL_layer)))
    ax1.barh(y=ytick,width=np.asanyarray(aL_layer)/1000,height=bar_width,label=name_[jj],color=[0,0,0])
    plt.yticks(ytick, layerName)
    ax1.invert_yaxis()  
    plt.legend()
    plt.xlabel('Mean axon length (mm)')   
    fig1.savefig((dirName+name_[jj]+'_{:0>3d}_axonLayerDistribution_bar.pdf').format(len(d)),format='pdf')
    
    data = pd.DataFrame(np.asanyarray(aL_layer)/1000, columns=['Mean axon length'])
    data.set_index(pd.Index(layerName))
    fig1 = plt.figure(figsize=(2,6))
    sns.heatmap(data=data,vmax=2.5,center=0,cmap='Spectral',yticklabels=layerName,
                linewidths=1,annot=True,annot_kws={'size':12, 'color':'m'})
    fig1.savefig((dirName+name_[jj]+'_{:0>3d}_axonLayerDistribution_heatmap.pdf').format(len(d)),format='pdf')
    jj += 1



# In[2] to primary and higher areas
dirName = '../resource/cross_SS_VIS_AUD_20230724/'
if not os.path.exists(dirName):
    os.mkdir(dirName)

dirName = dirName+'to_primary_higher_areas/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
    
# In[2-1] to primary and higher areas
pa = copy.deepcopy(pa_0)
def getNeuronList_primary_higher(regionNameColor0,regionNameColor1,neuronList_0_1): # 0 to 1
    regionNameColor_s = pa.setSourceRegion(regionNameColor0[0],regionNameColor0[1])
    regionNameColor_t = pa.setTargetRegion(regionNameColor1[0]+'p',regionNameColor1[1])
    neuronList_0_1_p = pa.getNeuronList(neuronList=neuronList_0_1,checkSwc=False,side='bilateral',thresholdNum=thresholdNum,prop_=prop_)
    neuronList_0_1_pOnly = [];      neuronList_0_1_ph = []
    for n in tqdm(neuronList_0_1_p):
        _,regionName_parent = pa.getTargetRegion(neuronList=[n], st_level=11,root=regionNameColor1[0],higherLevel=True)
        if len(regionName_parent) == 1 and regionNameColor1[0]+'p' in regionName_parent:
            neuronList_0_1_pOnly.append(n)
        else:
            neuronList_0_1_ph.append(n)
    neuronList_0_1_h = nlID.listAddRegion(nlID.ID2List( set(nlID.list2ID(neuronList_0_1)).difference(nlID.list2ID(neuronList_0_1_pOnly)) ))
    return neuronList_0_1_p, neuronList_0_1_h, neuronList_0_1_ph

neuronList_0_1_p, neuronList_0_1_h, neuronList_0_1_ph = getNeuronList_primary_higher(regionNameColor0,regionNameColor1,neuronList_0_1)
neuronList_0_2_p, neuronList_0_2_h, neuronList_0_2_ph = getNeuronList_primary_higher(regionNameColor0,regionNameColor2,neuronList_0_2)

neuronList_1_0_p, neuronList_1_0_h, neuronList_1_0_ph = getNeuronList_primary_higher(regionNameColor1,regionNameColor0,neuronList_1_0)
neuronList_1_2_p, neuronList_1_2_h, neuronList_1_2_ph = getNeuronList_primary_higher(regionNameColor1,regionNameColor2,neuronList_1_2)

neuronList_2_0_p, neuronList_2_0_h, neuronList_2_0_ph = getNeuronList_primary_higher(regionNameColor2,regionNameColor0,neuronList_2_0)
neuronList_2_1_p, neuronList_2_1_h, neuronList_2_1_ph = getNeuronList_primary_higher(regionNameColor2,regionNameColor1,neuronList_2_1)

# In[2-1-0] bar plot
def barPlot(name_,regionNameColor0,neuronList_0_1_p, neuronList_0_1_h, neuronList_0_1_ph,neuronList_0_2_p, neuronList_0_2_h, neuronList_0_2_ph,neuronList_0_1,neuronList_0_2):
    if len(name_) == 4:
        pecentage_ = [len(neuronList_0_1_p)/len(neuronList_0_1),len(neuronList_0_1_h)/len(neuronList_0_1),
                      len(neuronList_0_2_p)/len(neuronList_0_2),len(neuronList_0_2_h)/len(neuronList_0_2)]
        with_ = 'withOut'
        _,p0_1 = scipy.stats.fisher_exact([[len(neuronList_0_1_p),len(neuronList_0_1)-len(neuronList_0_1_p)],[len(neuronList_0_1_h),len(neuronList_0_1)-len(neuronList_0_1_h)]])
        _,p0_2 = scipy.stats.fisher_exact([[len(neuronList_0_2_p),len(neuronList_0_2)-len(neuronList_0_2_p)],[len(neuronList_0_2_h),len(neuronList_0_2)-len(neuronList_0_2_h)]])
    elif len(name_) == 6:
        pecentage_ = [len(neuronList_0_1_p)/len(neuronList_0_1),len(neuronList_0_1_h)/len(neuronList_0_1),len(neuronList_0_1_ph)/len(neuronList_0_1),
                      len(neuronList_0_2_p)/len(neuronList_0_2),len(neuronList_0_2_h)/len(neuronList_0_2),len(neuronList_0_2_ph)/len(neuronList_0_2)]
        with_ = 'with'
    # pecentage_ = [len(neuronList_0_1_p)/len(neuronList_0),len(neuronList_0_1_h)/len(neuronList_0),len(neuronList_0_1_ph)/len(neuronList_0),
    #               len(neuronList_0_2_p)/len(neuronList_0),len(neuronList_0_2_h)/len(neuronList_0),len(neuronList_0_2_ph)/len(neuronList_0)]
    fig1 = plt.figure(figsize=(8,6))
    ax1 = fig1.add_subplot(1, 1, 1)  
    bar_width = 0.7
    xtick=np.asarray(range(len(pecentage_)))
    ax1.bar(x=xtick,height=np.asanyarray(pecentage_)*100,width=bar_width,label='',color=regionNameColor0[1])
    plt.xticks(xtick, name_)
    plt.ylabel('Percentage of neurons (%)')
    if len(name_) == 4:
        plt.title('p = {:.3f}  p = {:.3f} (Fisher exact test)'.format(p0_1,p0_2))
    # plt.legend()
    if len(neuronList_0_1) == len(neuronList_0_2):
        plt.ylim(0,65)
        plt.savefig(dirName+'barGraph_projection_percentage_devideAll{}_{}_ph.pdf'.format(regionNameColor0[0],with_),format='pdf')
    else:
        plt.ylim(0,105)
        plt.savefig(dirName+'barGraph_projection_percentage_devide{}to_{}_ph.pdf'.format(regionNameColor0[0],with_),format='pdf')

# name_ = ['SStoVISp','SStoHVIS','SStoVISpandHVIS','SStoAUDp','SStoHAUD','SStoAUDpandHAUD']
name_ = ['SStoVISp','SStoHVIS','SStoAUDp','SStoHAUD']
barPlot(name_,regionNameColor0,neuronList_0_1_p, neuronList_0_1_h, neuronList_0_1_ph,neuronList_0_2_p, neuronList_0_2_h, neuronList_0_2_ph,neuronList_0_1,neuronList_0_2)
barPlot(name_,regionNameColor0,neuronList_0_1_p, neuronList_0_1_h, neuronList_0_1_ph,neuronList_0_2_p, neuronList_0_2_h, neuronList_0_2_ph,neuronList_0,neuronList_0)

# name_ = ['VIStoSSp','VIStoSSs','VIStoSSpandSSs','VIStoAUDp','VIStoHAUD','VIStoAUDpandHAUD']
name_ = ['VIStoSSp','VIStoSSs','VIStoAUDp','VIStoHAUD']
barPlot(name_,regionNameColor1,neuronList_1_0_p, neuronList_1_0_h, neuronList_1_0_ph,neuronList_1_2_p, neuronList_1_2_h, neuronList_1_2_ph,neuronList_1_0,neuronList_1_2)
barPlot(name_,regionNameColor1,neuronList_1_0_p, neuronList_1_0_h, neuronList_1_0_ph,neuronList_1_2_p, neuronList_1_2_h, neuronList_1_2_ph,neuronList_1,neuronList_1)

# name_ = ['AUDtoSSp','AUDtoSSs','AUDtoSSpandSSs','AUDtoVISp','AUDtoHVIS','AUDtoVISpandHVIS']
name_ = ['AUDtoSSp','AUDtoSSs','AUDtoVISp','AUDtoHVIS']
barPlot(name_,regionNameColor2,neuronList_2_0_p, neuronList_2_0_h, neuronList_2_0_ph,neuronList_2_1_p, neuronList_2_1_h, neuronList_2_1_ph,neuronList_2_0,neuronList_2_1)
barPlot(name_,regionNameColor2,neuronList_2_0_p, neuronList_2_0_h, neuronList_2_0_ph,neuronList_2_1_p, neuronList_2_1_h, neuronList_2_1_ph,neuronList_2,neuronList_2)



# In[3] from primary and higher areas
dirName = '../resource/cross_SS_VIS_AUD_20230804/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
dirName = dirName+'from_primary_higher_areas/'
if not os.path.exists(dirName):
    os.mkdir(dirName)

# In[3-1]
def getNeuronList_from_primary_higher(regionNameColor0,regionNameColor1,neuronList_0_1):
    pa = copy.deepcopy(pa_0)
    regionNameColor_s = pa.setSourceRegion(regionNameColor0[0]+'p',regionNameColor0[1])
    if regionNameColor1:
        regionNameColor_t = pa.setTargetRegion(regionNameColor1[0],regionNameColor1[1])
    neuronList_0p_1 = pa.getNeuronList(neuronList=neuronList_0_1,checkSwc=False,side='bilateral',thresholdNum=thresholdNum,prop_=prop_)
    neuronList_0s_1 = nlID.listAddRegion(nlID.ID2List( set(nlID.list2ID(neuronList_0_1)).difference(nlID.list2ID(neuronList_0p_1)) ))
    return neuronList_0p_1, neuronList_0s_1

neuronList_0p_1, neuronList_0s_1 = getNeuronList_from_primary_higher(regionNameColor0,regionNameColor1,neuronList_0_1)
neuronList_0p_2, neuronList_0s_2 = getNeuronList_from_primary_higher(regionNameColor0,regionNameColor2,neuronList_0_2)

neuronList_1p_0, neuronList_1s_0 = getNeuronList_from_primary_higher(regionNameColor1,regionNameColor0,neuronList_1_0)
neuronList_1p_2, neuronList_1s_2 = getNeuronList_from_primary_higher(regionNameColor1,regionNameColor2,neuronList_1_2)

neuronList_2p_0, neuronList_2s_0 = getNeuronList_from_primary_higher(regionNameColor2,regionNameColor0,neuronList_2_0)
neuronList_2p_1, neuronList_2s_1 = getNeuronList_from_primary_higher(regionNameColor2,regionNameColor1,neuronList_2_1)

neuronList_0p, neuronList_0s = getNeuronList_from_primary_higher(regionNameColor0,[],neuronList_0)
neuronList_1p, neuronList_1s = getNeuronList_from_primary_higher(regionNameColor1,[],neuronList_1)
neuronList_2p, neuronList_2s = getNeuronList_from_primary_higher(regionNameColor2,[],neuronList_2)

# In[3-1-1] bar plot
name_ = ['SSptoVIS','SSptoAUD','SSstoVIS','SSstoAUD',
         'VISptoSS','VISptoAUD','HVIStoSS','HVIStoAUD',
         'AUDptoSS','AUDptoVIS','HAUDtoSS','HAUDtoVIS']
pecentage_ = [len(neuronList_0p_1)/len(neuronList_0p),len(neuronList_0p_2)/len(neuronList_0p),
              len(neuronList_0s_1)/len(neuronList_0s),len(neuronList_0s_2)/len(neuronList_0s),
              len(neuronList_1p_0)/len(neuronList_1p),len(neuronList_1p_2)/len(neuronList_1p),
              len(neuronList_1s_0)/len(neuronList_1s),len(neuronList_1s_2)/len(neuronList_1s),
              len(neuronList_2p_0)/len(neuronList_2p),len(neuronList_2p_1)/len(neuronList_2p),
              len(neuronList_2s_0)/len(neuronList_2s),len(neuronList_2s_1)/len(neuronList_2s)]
pecentage_ = np.asanyarray(pecentage_)*100
_,p0p = scipy.stats.fisher_exact([ [len(neuronList_0p_1),len(neuronList_0p)-len(neuronList_0p_1)], [len(neuronList_0p_2),len(neuronList_0p)-len(neuronList_0p_2)] ])
_,p0s = scipy.stats.fisher_exact([ [len(neuronList_0s_1),len(neuronList_0s)-len(neuronList_0s_1)], [len(neuronList_0s_2),len(neuronList_0s)-len(neuronList_0s_2)] ])
_,p1p = scipy.stats.fisher_exact([ [len(neuronList_1p_0),len(neuronList_1p)-len(neuronList_1p_0)], [len(neuronList_1p_2),len(neuronList_1p)-len(neuronList_1p_2)] ])
_,p1s = scipy.stats.fisher_exact([ [len(neuronList_1s_0),len(neuronList_1s)-len(neuronList_1s_0)], [len(neuronList_1s_2),len(neuronList_1s)-len(neuronList_1s_2)] ])
_,p2p = scipy.stats.fisher_exact([ [len(neuronList_2p_0),len(neuronList_2p)-len(neuronList_2p_0)], [len(neuronList_2p_1),len(neuronList_2p)-len(neuronList_2p_1)] ])
_,p2s = scipy.stats.fisher_exact([ [len(neuronList_2s_0),len(neuronList_2s)-len(neuronList_2s_0)], [len(neuronList_2s_1),len(neuronList_2s)-len(neuronList_2s_1)] ])

_,p01 = scipy.stats.fisher_exact([ [len(neuronList_0p_1),len(neuronList_0_1)-len(neuronList_0p_1)], [len(neuronList_0s_1),len(neuronList_0_1)-len(neuronList_0s_1)] ])
_,p02 = scipy.stats.fisher_exact([ [len(neuronList_0p_2),len(neuronList_0_2)-len(neuronList_0p_2)], [len(neuronList_0s_2),len(neuronList_0_2)-len(neuronList_0s_2)] ])
_,p10 = scipy.stats.fisher_exact([ [len(neuronList_1p_0),len(neuronList_1_0)-len(neuronList_1p_0)], [len(neuronList_1s_0),len(neuronList_1_0)-len(neuronList_1s_0)] ])
_,p12 = scipy.stats.fisher_exact([ [len(neuronList_1p_2),len(neuronList_1_2)-len(neuronList_1p_2)], [len(neuronList_1s_2),len(neuronList_1_2)-len(neuronList_1s_2)] ])
_,p20 = scipy.stats.fisher_exact([ [len(neuronList_2p_0),len(neuronList_2_0)-len(neuronList_2p_0)], [len(neuronList_2s_0),len(neuronList_2_0)-len(neuronList_2s_0)] ])
_,p21 = scipy.stats.fisher_exact([ [len(neuronList_2p_1),len(neuronList_2_1)-len(neuronList_2p_1)], [len(neuronList_2s_1),len(neuronList_2_1)-len(neuronList_2s_1)] ])

fig1 = plt.figure(figsize=(16,6))
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.7
xtick=np.asarray(range(len(pecentage_)))
ax1.bar(x=xtick[:4],height=pecentage_[:4],width=bar_width,label='',color=regionNameColor0[1])
ax1.bar(x=xtick[4:8],height=pecentage_[4:8],width=bar_width,label='',color=regionNameColor1[1])
ax1.bar(x=xtick[8:12],height=pecentage_[8:12],width=bar_width,label='',color=regionNameColor2[1])
plt.xticks(xtick, name_)
plt.ylabel('Percentage of neurons (%)')
plt.title('p = {:.3f} {:.3f} {:.3f} {:.3f} {:.3f} {:.3f} (Fisher exact test)\n\
          p = {:.3f} {:.3f} {:.3f} {:.3f} {:.3f} {:.3f}'.format(p0p,p0s,p1p,p1s,p2p,p2s,p01,p02,p10,p12,p20,p21))
# plt.legend()
plt.savefig(dirName+'barGraph_projection_percentage.pdf',format='pdf')

# In[3-2] soma depth    
somaD_ = []
pa = copy.deepcopy(pa_0)
for nL_ in [neuronList_0p_1, neuronList_0p_2, neuronList_0s_1, neuronList_0s_2, 
            neuronList_1p_0, neuronList_1p_2, neuronList_1s_0, neuronList_1s_2,
            neuronList_2p_0, neuronList_2p_1, neuronList_2s_0, neuronList_2s_1,]:
    somaD_.append(pa.getSomaDepth(neuronList=nL_))
# In[3-2-1] hist plot
jj = 0
for d in somaD_:
    data = pd.DataFrame(d, columns=['Depth'])
    fig = plt.figure(figsize=(2,6))
    ax1 = fig.add_subplot(1, 1, 1)  
    ax1 = sns.kdeplot(data=data,y='Depth',color='k',bw_adjust=.5)
    ax1.set_ylabel("Depth ($\mu$m)")  
    ax1.set_ylim([0,1250])
    ax1.invert_yaxis()    
    # ax1.set_title('Somas in '+regionNameColor[0])
    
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
    
    fig.savefig((dirName+name_[jj]+'_{:0>3d}_somaLayerDistribution.pdf').format(len(d)),format='pdf')
    fig.savefig((dirName+name_[jj]+'_{:0>3d}_somaLayerDistribution.png').format(len(d)))
    jj += 1

# In[3-3] axon length
axonLength_0p_1 = getArborLengthEachLayer(neuronList_0p_1,regionName1_sub)
print('________________________________1/12')
axonLength_0p_2 = getArborLengthEachLayer(neuronList_0p_2,regionName2_sub)
print('________________________________2/12')
axonLength_0s_1 = getArborLengthEachLayer(neuronList_0s_1,regionName1_sub)
print('________________________________3/12')
axonLength_0s_2 = getArborLengthEachLayer(neuronList_0s_2,regionName2_sub)
print('________________________________4/12')

axonLength_1p_0 = getArborLengthEachLayer(neuronList_1p_0,regionName0_sub)
print('________________________________5/12')
axonLength_1p_2 = getArborLengthEachLayer(neuronList_1p_2,regionName2_sub)
print('________________________________6/12')
axonLength_1s_0 = getArborLengthEachLayer(neuronList_1s_0,regionName0_sub)
print('________________________________7/12')
axonLength_1s_2 = getArborLengthEachLayer(neuronList_1s_2,regionName2_sub)
print('________________________________8/12')

axonLength_2p_0 = getArborLengthEachLayer(neuronList_2p_0,regionName0_sub)
print('________________________________9/12')
axonLength_2p_1 = getArborLengthEachLayer(neuronList_2p_1,regionName1_sub)
print('________________________________10/12')
axonLength_2s_0 = getArborLengthEachLayer(neuronList_2s_0,regionName0_sub)
print('________________________________11/12')
axonLength_2s_1 = getArborLengthEachLayer(neuronList_2s_1,regionName1_sub)
print('________________________________12/12')

# In[3-3-1] hist plot
jj = 0
for aL_ in [axonLength_0p_1, axonLength_0p_2, axonLength_0s_1, axonLength_0s_2, 
            axonLength_1p_0, axonLength_1p_2, axonLength_1s_0, axonLength_1s_2,
            axonLength_2p_0, axonLength_2p_1, axonLength_2s_0, axonLength_2s_1]:
    aL_layer = np.asarray(aL_).mean(axis=1)
    fig1 = plt.figure(figsize=(2,6))
    ax1 = fig1.add_subplot(1, 1, 1)  
    bar_width = 0.7
    ytick=np.asarray(range(len(aL_layer)))
    ax1.barh(y=ytick,width=np.asanyarray(aL_layer)/1000,height=bar_width,label=name_[jj],color=[0,0,0])
    plt.yticks(ytick, layerName)
    ax1.invert_yaxis()  
    plt.legend()
    plt.xlabel('Mean axon length (mm)')   
    fig1.savefig((dirName+name_[jj]+'_{:0>3d}_axonLayerDistribution_bar.pdf').format(np.size(aL_,1)),format='pdf')
    
    data = pd.DataFrame(np.asanyarray(aL_layer)/1000, columns=['Mean axon length'])
    data.set_index(pd.Index(layerName))
    fig1 = plt.figure(figsize=(2,6))
    sns.heatmap(data=data,vmax=2.5,center=0,cmap='Spectral',yticklabels=layerName,
                linewidths=1,annot=True,annot_kws={'size':12, 'color':'m'})
    fig1.savefig((dirName+name_[jj]+'_{:0>3d}_axonLayerDistribution_heatmap.pdf').format(np.size(aL_,1)),format='pdf')
    jj += 1



# In[2] 
pa.getTargetRegion(neuronList=neuronList, st_level=11,root='VIS',higherLevel=True)
df = pa.getTargetProperty(neuronList=neuronList, prop_=prop_)  

# In[7] quantify
legend_ = regionNameColor_s[0]+' to '+regionNameColor_t[0]
df_ = df.iloc[:int(df.shape[0]/2),:]
region = pa.regionList_
parent_ = pa.parentbrUnique
region_all = []
for regionName in parent_:
    subRegion = pa.br.getRegionList(regionName)
    subRegionName = []
    for sub in subRegion:
        if regionNameColor_t[0] in sub[0]:
            if '1' in sub[0] or '2' in sub[0] or '4' in sub[0] or '5' in sub[0] or '6' in sub[0] :
                subRegionName.append(sub[0])
    region_all.extend(subRegionName)
region_miss = set(region_all).difference(region)
for region in region_miss:
    df_.loc[region] = 0
df_ = df_.sort_index(ascending=True)
BR_mean = []
ii = 0
for br in pa.parentbrUnique:    
    BR_mean.append( df_.iloc[ii*6:(ii+1)*6,:].sum(axis=0).mean() )
    ii += 1
fig1 = plt.figure()
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.7
xtick=np.asarray(range(len(BR_mean)))
ax1.bar(x=xtick,height=np.asanyarray(BR_mean)/1000,width=bar_width,label=legend_,color=[0,0,0])
plt.xticks(xtick, pa.parentbrUnique)
plt.ylabel('Mean axon length (mm)')
plt.legend()
plt.savefig(dirName+'barGraph_ipsi_axonLength_subbr.pdf',format='pdf')

layerName_ = copy.deepcopy(layerName)
layerName_.append('L6b')
layer_mean = []
ii = 0
for br in layerName_:    
    layer_mean.append( df_.iloc[range(ii,df_.shape[0],6),:].sum(axis=0).mean() )
    ii += 1
L_mean = layer_mean[0:4]
L_mean.append(layer_mean[4]+layer_mean[5])
fig1 = plt.figure()
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.7
xtick=np.asarray(range(len(L_mean)))
ax1.bar(x=xtick,height=np.asanyarray(L_mean)/1000,width=bar_width,label=legend_,color=[0,0,0])
plt.xticks(xtick, layerName)
plt.ylabel('Mean axon length (mm)')
plt.legend()
plt.savefig(dirName+'barGraph_ipsi_axonLength_layer.pdf',format='pdf')




