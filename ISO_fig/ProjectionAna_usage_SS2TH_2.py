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
import BrainRegion as BR 
import RenderEdges
import IONData
re = RenderEdges.RenderEdges()
br = BR.BrainRegion()
br.praseJson()
iondata = IONData.IONData()
import NeuronProcess 
import pickle
from skimage import measure,io
import trimesh
import NeuronListID as NLID
nlID = NLID.NeuronListID()
import math
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats import multicomp
import scipy


def distance_(p1,p2):
    return ((p1.x-p2.x)**2+(p1.y-p2.y)**2+(p1.z-p2.z)**2)**0.5

layer = [120, 400, 570, 850, 1200] # in micron, SS results employing ../neuronVis/LayerThickness.py
layerName = ['L1','L2/3','L4','L5','L6']

thresholdLen = 1 # in mm
ipsi = True
occupyRange = 20 # in um
thresholdNum = 5
prop_ = 'terminal'
# In[0-0]
pa = copy.deepcopy(pa_0)
regionNameColor_s = pa.setSourceRegion('SS',color = [(1, 0, 1)])
neuronList_SS = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)
regionNameColor_t = pa.setTargetRegion('TH',color = [(0, 1, 0)])
neuronList_SS2TH = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)
regionNameColor_t = pa.setTargetRegion('RT',color = [(0, 1, 0)])
neuronList_SS2RT = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)

pa = copy.deepcopy(pa_0)
regionNameColor_s = pa.setSourceRegion('VIS',color = [(1, 0, 1)])
neuronList_VIS = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)
regionNameColor_t = pa.setTargetRegion('TH',color = [(0, 1, 0)])
neuronList_VIS2TH = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)
regionNameColor_t = pa.setTargetRegion('RT',color = [(0, 1, 0)])
neuronList_VIS2RT = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)

pa = copy.deepcopy(pa_0)
regionNameColor_s = pa.setSourceRegion('AUD',color = [(1, 0, 1)])
neuronList_AUD = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)
regionNameColor_t = pa.setTargetRegion('TH',color = [(0, 1, 0)])
neuronList_AUD2TH = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)
regionNameColor_t = pa.setTargetRegion('RT',color = [(0, 1, 0)])
neuronList_AUD2RT = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)
# In[0-1]
dirName = '../resource/SS_VIS_AUD_2_TH_20231127_20240111/'
# dirName = '../resource/'+regionNameColor_s[0]+'_2_'+regionNameColor_t[0]+'_20230708/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
# with open((dirName+'neuronList_SS_VIS_AUD.pkl'), 'wb') as result_file:
#     pickle.dump((neuronList_SS,neuronList_SS2TH,neuronList_SS2RT,neuronList_VIS,neuronList_VIS2TH,neuronList_VIS2RT,
#                  neuronList_AUD,neuronList_AUD2TH,neuronList_AUD2RT), result_file) 

# In[1] quantify projection number
regionNameColor0 = ['SS', [1.0,0.5,1.0]]
regionNameColor1 = ['VIS', [0.5,1.0,0.5]]
regionNameColor2 = ['AUD', [0.5,0.5,1.0]]
regionNameColor_set = [regionNameColor0, regionNameColor1, regionNameColor2]

with open(('../resource/SS_VIS_AUD_2_TH_20231127/neuronList_SS_VIS_AUD.pkl'), 'rb') as result_file:
    neuronList_SS,neuronList_SS2TH,neuronList_SS2RT,neuronList_VIS,neuronList_VIS2TH,neuronList_VIS2RT,\
        neuronList_AUD,neuronList_AUD2TH,neuronList_AUD2RT = pickle.load(result_file) 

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

# layer_ = '5'
# _, nL_SS_5, _ = regionPick(neuronList_SS,layer_=layer_,position_=len(regionNameColor0[0])) # for 5, 6, p
# _, nL_SS2RT_5, _ = regionPick(neuronList_SS2RT,layer_=layer_,position_=len(regionNameColor0[0])) # for 5, 6, p
# _, nL_SS2TH_5, _ = regionPick(neuronList_SS2TH,layer_=layer_,position_=len(regionNameColor0[0])) # for 5, 6, p
# _, nL_VIS_5, _ = regionPick(neuronList_VIS,layer_=layer_,position_=len(regionNameColor1[0])) # for 5, 6, p
# _, nL_VIS2RT_5, _ = regionPick(neuronList_VIS2RT,layer_=layer_,position_=len(regionNameColor1[0])) # for 5, 6, p
# _, nL_VIS2TH_5, _ = regionPick(neuronList_VIS2TH,layer_=layer_,position_=len(regionNameColor1[0])) # for 5, 6, p
# _, nL_AUD_5, _ = regionPick(neuronList_AUD,layer_=layer_,position_=len(regionNameColor2[0])) # for 5, 6, p
# _, nL_AUD2RT_5, _ = regionPick(neuronList_AUD2RT,layer_=layer_,position_=len(regionNameColor2[0])) # for 5, 6, p
# _, nL_AUD2TH_5, _ = regionPick(neuronList_AUD2TH,layer_=layer_,position_=len(regionNameColor2[0])) # for 5, 6, p

# layer_ = '6'
# _, nL_SS_6, _ = regionPick(neuronList_SS,layer_=layer_,position_=len(regionNameColor0[0])) # for 5, 6, p
# _, nL_SS2RT_6, _ = regionPick(neuronList_SS2RT,layer_=layer_,position_=len(regionNameColor0[0])) # for 5, 6, p
# _, nL_SS2TH_6, _ = regionPick(neuronList_SS2TH,layer_=layer_,position_=len(regionNameColor0[0])) # for 5, 6, p
# _, nL_VIS_6, _ = regionPick(neuronList_VIS,layer_=layer_,position_=len(regionNameColor1[0])) # for 5, 6, p
# _, nL_VIS2RT_6, _ = regionPick(neuronList_VIS2RT,layer_=layer_,position_=len(regionNameColor1[0])) # for 5, 6, p
# _, nL_VIS2TH_6, _ = regionPick(neuronList_VIS2TH,layer_=layer_,position_=len(regionNameColor1[0])) # for 5, 6, p
# _, nL_AUD_6, _ = regionPick(neuronList_AUD,layer_=layer_,position_=len(regionNameColor2[0])) # for 5, 6, p
# _, nL_AUD2RT_6, _ = regionPick(neuronList_AUD2RT,layer_=layer_,position_=len(regionNameColor2[0])) # for 5, 6, p
# _, nL_AUD2TH_6, _ = regionPick(neuronList_AUD2TH,layer_=layer_,position_=len(regionNameColor2[0])) # for 5, 6, p

layer_ = 'p'
_, nL_SS_5, _ = regionPick(neuronList_SS,layer_=layer_,position_=len(regionNameColor0[0])) # for 5, 6, p
_, nL_SS2RT_5, _ = regionPick(neuronList_SS2RT,layer_=layer_,position_=len(regionNameColor0[0])) # for 5, 6, p
_, nL_SS2TH_5, _ = regionPick(neuronList_SS2TH,layer_=layer_,position_=len(regionNameColor0[0])) # for 5, 6, p
_, nL_VIS_5, _ = regionPick(neuronList_VIS,layer_=layer_,position_=len(regionNameColor1[0])) # for 5, 6, p
_, nL_VIS2RT_5, _ = regionPick(neuronList_VIS2RT,layer_=layer_,position_=len(regionNameColor1[0])) # for 5, 6, p
_, nL_VIS2TH_5, _ = regionPick(neuronList_VIS2TH,layer_=layer_,position_=len(regionNameColor1[0])) # for 5, 6, p
_, nL_AUD_5, _ = regionPick(neuronList_AUD,layer_=layer_,position_=len(regionNameColor2[0])) # for 5, 6, p
_, nL_AUD2RT_5, _ = regionPick(neuronList_AUD2RT,layer_=layer_,position_=len(regionNameColor2[0])) # for 5, 6, p
_, nL_AUD2TH_5, _ = regionPick(neuronList_AUD2TH,layer_=layer_,position_=len(regionNameColor2[0])) # for 5, 6, p

layer_ = 'h'
_, _, nL_SS_6 = regionPick(neuronList_SS,layer_='p',position_=len(regionNameColor0[0])) # for 5, 6, p
_, _, nL_SS2RT_6 = regionPick(neuronList_SS2RT,layer_='p',position_=len(regionNameColor0[0])) # for 5, 6, p
_, _, nL_SS2TH_6 = regionPick(neuronList_SS2TH,layer_='p',position_=len(regionNameColor0[0])) # for 5, 6, p
_, _, nL_VIS_6 = regionPick(neuronList_VIS,layer_='p',position_=len(regionNameColor1[0])) # for 5, 6, p
_, _ , nL_VIS2RT_6= regionPick(neuronList_VIS2RT,layer_='p',position_=len(regionNameColor1[0])) # for 5, 6, p
_, _, nL_VIS2TH_6 = regionPick(neuronList_VIS2TH,layer_='p',position_=len(regionNameColor1[0])) # for 5, 6, p
_, _, nL_AUD_6 = regionPick(neuronList_AUD,layer_='p',position_=len(regionNameColor2[0])) # for 5, 6, p
_, _, nL_AUD2RT_6 = regionPick(neuronList_AUD2RT,layer_='p',position_=len(regionNameColor2[0])) # for 5, 6, p
_, _, nL_AUD2TH_6 = regionPick(neuronList_AUD2TH,layer_='p',position_=len(regionNameColor2[0])) # for 5, 6, p

# In[2-1]
rate_5_ = [len(nL_SS2RT_5)/len(nL_SS_5),len(nL_VIS2RT_5)/len(nL_VIS_5),len(nL_AUD2RT_5)/len(nL_AUD_5)]
rate_6_ = [len(nL_SS2RT_6)/len(nL_SS_6),len(nL_VIS2RT_6)/len(nL_VIS_6),len(nL_AUD2RT_6)/len(nL_AUD_6)]
_,pSS = scipy.stats.fisher_exact([ [len(nL_SS2RT_5),len(nL_SS_5)-len(nL_SS2RT_5)], [len(nL_SS2RT_6),len(nL_SS_6)-len(nL_SS2RT_6)] ])
_,pVIS = scipy.stats.fisher_exact([ [len(nL_VIS2RT_5),len(nL_VIS_5)-len(nL_VIS2RT_5)], [len(nL_VIS2RT_6),len(nL_VIS_6)-len(nL_VIS2RT_6)] ])
_,pAUD= scipy.stats.fisher_exact([ [len(nL_AUD2RT_5),len(nL_AUD_5)-len(nL_AUD2RT_5)], [len(nL_AUD2RT_6),len(nL_AUD_6)-len(nL_AUD2RT_6)] ])

figsize = (3, 2)
xLabel = ['SS', 'VIS','AUD']
fig1 = plt.figure(figsize=figsize)
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.4
xtick=np.asarray(range(len(xLabel)))
ax1.bar(x=xtick,width=bar_width,height=np.asanyarray(rate_5_)*100,label='Primary area',color='orange')
ax1.bar(x=xtick+bar_width,width=bar_width,height=np.asanyarray(rate_6_)*100,label='Higher area',color='orangered')
# ax1.invert_yaxis()
plt.xticks(xtick+bar_width/2, xLabel)
plt.ylim(0,30)
plt.ylabel('Percentage of neurons\nprojecting to RT (%)')
plt.legend()
plt.title('p = {:.3f} {:.3f} {:.3f} \n(Fisher exact test)'.format(pSS,pVIS,pAUD))

plt.savefig(dirName+'barGraph_RT_percentage_SS_VIS_AUD_PvsH.pdf',format='pdf')
# # In[3]
# dirName = dirName+'4module/'
# if not os.path.exists(dirName):
#     os.mkdir(dirName)
# In[3-0]
thresholdNum_ = 2
# layer_ = 'h' #_____________________________________________
# nL_SS2TH__ = nL_SS2TH_6 #_____________________________________________
# nL_VIS2TH__ = nL_VIS2TH_6 #_____________________________________________
# nL_AUD2TH__ = nL_AUD2TH_6 #_____________________________________________
layer_ = 'all' #_____________________________________________
nL_SS2TH__ = neuronList_SS2TH #_____________________________________________
nL_VIS2TH__ = neuronList_VIS2TH #_____________________________________________
nL_AUD2TH__ = neuronList_AUD2TH #_____________________________________________

neuronList=nL_SS2TH__+nL_VIS2TH__+nL_AUD2TH__
pa = copy.deepcopy(pa_0)
# pa.getParentbr(['RT','DORsm','DORpm'])
regiSequency = ['POL','PoT','MGd','MGv','PIL','SGN','MGm','LGd-co','LGv','LD','LP','VPL','PO','VPM','RT'] # st_level=9
pa.getParentbr(regiSequency)
df__ = pa.getTargetProperty(neuronList=neuronList, prop_=prop_)
# In[3-1]
df__T = df__.iloc[:int(df__.shape[0]/2),:].T
df__T[df__T<=thresholdNum_] = 0
# df__T['DORpm-ipsi'] = df__T['DORpm-ipsi'] - df__T['RT-ipsi']
df__T_ = pd.DataFrame()
df__T_['m1'] = df__T['POL-ipsi'] + df__T['PoT-ipsi']
df__T_['m2'] = df__T['MGv-ipsi'] + df__T['MGd-ipsi'] + df__T['PIL-ipsi'] + df__T['SGN-ipsi'] + df__T['MGm-ipsi']
df__T_['m3'] = df__T['LGd-co-ipsi'] + df__T['LGv-ipsi'] + df__T['LD-ipsi'] + df__T['LP-ipsi']
df__T_['m4'] = df__T['VPL-ipsi'] + df__T['PO-ipsi'] + df__T['VPM-ipsi']
df__T_['RT'] = df__T['RT-ipsi']
df__T_[df__T_<=thresholdNum_] = 0
df__T_[df__T_>thresholdNum_] = 1

SS_ = df__T_.T.iloc[:,0:len(nL_SS2TH__)]
VIS_ = df__T_.T.iloc[:,len(nL_SS2TH__):len(nL_SS2TH__)+len(nL_VIS2TH__)]
AUD_ = df__T_.T.iloc[:,len(nL_SS2TH__)+len(nL_VIS2TH__):len(nL_SS2TH__)+len(nL_VIS2TH__)+len(nL_AUD2TH__)]

# In[3-2]
df__TT = df__T.T
sub__ = []
for i in df__TT.index:
    sub__.append(i[:-5])
df__TT = df__TT.set_index(pd.Index(sub__))
df__T__ = df__TT.T[regiSequency]
df_1_SS = df__T__.iloc[0:len(nL_SS2TH__),:]
df_1_VIS = df__T__.iloc[len(nL_SS2TH__):len(nL_SS2TH__)+len(nL_VIS2TH__),:]
df_1_AUD = df__T__.iloc[len(nL_SS2TH__)+len(nL_VIS2TH__):len(nL_SS2TH__)+len(nL_VIS2TH__)+len(nL_AUD2TH__),:]
SS__ = df_1_SS.loc[~(df_1_SS==0).all(axis=1), :]
VIS__ = df_1_VIS.loc[~(df_1_VIS==0).all(axis=1), :]
AUD__ = df_1_AUD.loc[~(df_1_AUD==0).all(axis=1), :]

SS_mean = ( SS__.mean(axis=0) )
SS_sem = ( SS__.std(axis=0)/math.sqrt(len(SS__)) )
VIS_mean = ( VIS__.mean(axis=0) )
VIS_sem = ( VIS__.std(axis=0)/math.sqrt(len(VIS__)) )
AUD_mean = ( AUD__.mean(axis=0) )
AUD_sem = ( AUD__.std(axis=0)/math.sqrt(len(AUD__)) )

thres_ = 0
sum_mean = SS_mean + VIS_mean + AUD_mean
SS_mean[sum_mean<thres_] = 0
SS_sem[sum_mean<thres_] = 0
VIS_mean[sum_mean<thres_] = 0
VIS_sem[sum_mean<thres_] = 0
AUD_mean[sum_mean<thres_] = 0
AUD_sem[sum_mean<thres_] = 0

figsize = (1, 5)
yLabel = SS_mean.index
fig1 = plt.figure(figsize=figsize)
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.3
ytick=np.asarray(range(len(yLabel)))
ax1.barh(y=ytick,width=np.asanyarray(SS_mean),height=bar_width,label=regionNameColor0[0],color=regionNameColor0[1])
ax1.barh(y=ytick+bar_width,width=np.asanyarray(VIS_mean),height=bar_width,label=regionNameColor1[0],color=regionNameColor1[1])
ax1.barh(y=ytick+2*bar_width,width=np.asanyarray(AUD_mean),height=bar_width,label=regionNameColor2[0],color=regionNameColor2[1])
ax1.invert_yaxis()
plt.yticks(ytick+bar_width, yLabel)
plt.xlim(0,40)
plt.xlabel('Terminal number')
plt.legend()

plt.errorbar(y=ytick,x=np.asanyarray(SS_mean),xerr=np.asanyarray(SS_sem),
             fmt='+',ms=0,ecolor=regionNameColor0[1],color=regionNameColor0[1],elinewidth=1,capsize=2,capthick=1)
plt.errorbar(y=ytick+bar_width,x=np.asanyarray(VIS_mean),xerr=np.asanyarray(VIS_sem),
             fmt='+',ms=0,ecolor=regionNameColor1[1],color=regionNameColor1[1],elinewidth=1,capsize=2,capthick=1)
plt.errorbar(y=ytick+2*bar_width,x=np.asanyarray(AUD_mean),xerr=np.asanyarray(AUD_sem),
             fmt='+',ms=0,ecolor=regionNameColor2[1],color=regionNameColor2[1],elinewidth=1,capsize=2,capthick=1)
plt.savefig(dirName+'barGraph_terminalNumber_SS_VIS_AUD_{}.pdf'.format(layer_),format='pdf')

p_anova = [];       p_AUD_SS = [];      p_AUD_VIS = [];     p_SS_VIS = []
# for regi_ in pa.subbrUnique_:
for regi_ in SS_mean.index:
    data0 = pd.DataFrame()
    data0['weight'] = SS__[regi_]
    data0['group'] = regionNameColor0[0]
    data1 = pd.DataFrame()
    data1['weight'] = VIS__[regi_]
    data1['group'] = regionNameColor1[0]
    data2 = pd.DataFrame()
    data2['weight'] = AUD__[regi_]
    data2['group'] = regionNameColor2[0]
    data = pd.concat([data0,data1,data2],axis=0)
    model = ols('weight ~ C(group)', data=data).fit()
    anova_results = sm.stats.anova_lm(model, typ=2)
    mc = multicomp.MultiComparison(data['weight'],data['group'])
    tukeyhsd_results = mc.tukeyhsd()
    # print(anova_results)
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
res = res.set_index(SS_mean.index)

res.to_csv(dirName+'barGraph_terminalNumber_SS_VIS_AUD_{}_pValue.csv'.format(layer_),sep=',',index=True,header=True)
# In[4] RT analysis
# DORsm_num_ = [];    DORpm_num_ = [];    RTsm_num_ = [];    RTpm_num_ = [];    
# DORsm_rate = [];    DORpm_rate = [];    nL_noRT = [];    nL_RT = []
# for AA in [SS_, VIS_, AUD_]:
#     AA_T = AA.T
#     nL_noRT_ = [];  nL_RT_ = []
#     DORsm_num = 0;  DORpm_num = 0;  RT_sm_num = 0;  RT_pm_num = 0;
#     for n in AA_T.index[:]:
#         a_ = pd.DataFrame(AA[n])
#         ii = 0;    DORsm_ = 0;    DORpm_ = 0;    RT_ = 0
#         for num_ in list(a_[n]):
#             if num_ > thresholdNum_:
#                 if 'DORsm' in a_.index[ii]:
#                     DORsm_ += 1
#                 if 'DORpm' in a_.index[ii]:
#                     DORpm_ += 1
#                 if 'RT' in a_.index[ii]:
#                     RT_ += 1
#             ii += 1
#         if DORsm_ > 0:
#             DORsm_num += 1
#             if RT_ > 0:
#                 RT_sm_num += 1
#                 nL_RT_.append(n)
#             else:
#                 nL_noRT_.append(n)
            
#         if DORpm_ > 0:
#             DORpm_num += 1        
#             if RT_ > 0:
#                 RT_pm_num += 1
#                 nL_RT_.append(n)
#             else:
#                 nL_noRT_.append(n)
#     nL_RT_ = nlID.ID2List(set(nL_RT_),neuronidRange=[7,10])
#     nL_noRT_ = nlID.ID2List(set(nL_noRT_),neuronidRange=[7,10])
#     nL_RT.append(nL_RT_)
#     nL_noRT.append(nL_noRT_)
#     DORsm_rate.append(RT_sm_num/DORsm_num)
#     DORpm_rate.append(RT_pm_num/DORpm_num)
#     DORsm_num_.append(DORsm_num)
#     DORpm_num_.append(DORpm_num)
#     RTsm_num_.append(RT_sm_num)
#     RTpm_num_.append(RT_pm_num)

# with open((dirName+('RTnum_SS_VIS_AUD_{}.pkl').format(layer_)), 'wb') as result_file:
#     pickle.dump((DORsm_rate,DORpm_rate,DORsm_num_,DORpm_num_,RTsm_num_,RTpm_num_,nL_noRT,nL_RT), result_file) 
    
# In[4-1]
# figsize = (2, 2)
# xLabel = ['DORsm', 'DORpm']
# fig1 = plt.figure(figsize=figsize)
# ax1 = fig1.add_subplot(1, 1, 1)  
# bar_width = 0.3
# xtick=np.asarray(range(len(xLabel)))
# ax1.bar(x=xtick,width=bar_width,height=np.asanyarray([DORsm_rate[0]*100,DORpm_rate[0]*100]),label=regionNameColor0[0],color=regionNameColor0[1])
# ax1.bar(x=xtick+bar_width,width=bar_width,height=np.asanyarray([DORsm_rate[1]*100,DORpm_rate[1]*100]),label=regionNameColor1[0],color=regionNameColor1[1])
# ax1.bar(x=xtick+2*bar_width,width=bar_width,height=np.asanyarray([DORsm_rate[2]*100,DORpm_rate[2]*100]),label=regionNameColor2[0],color=regionNameColor2[1])
# # ax1.invert_yaxis()
# plt.xticks(xtick+bar_width, xLabel)
# plt.ylim(0,100)
# plt.ylabel('Percentage of neurons\nprojecting to RT (%)')
# plt.legend()

# plt.savefig(dirName+'barGraph_RT_percentage_SS_VIS_AUD_{}.pdf'.format(layer_),format='pdf')

# In[5]
# with open((dirName+'RTnum_SS_VIS_AUD_5.pkl'), 'rb') as result_file:
#     DORsm_rate,DORpm_rate,DORsm_num_,DORpm_num_,RTsm_num_,RTpm_num_,nL_noRT5,nL_RT5 = pickle.load(result_file)
# SS_rate_5 = [DORsm_rate[0],DORpm_rate[0]]
# SS_num_5 = [DORsm_num_[0],DORpm_num_[0]]
# SS_RTnum_5 = [RTsm_num_[0],RTpm_num_[0]]
# VIS_rate_5 = [DORsm_rate[1],DORpm_rate[1]]
# VIS_num_5 = [DORsm_num_[1],DORpm_num_[1]]
# VIS_RTnum_5 = [RTsm_num_[1],RTpm_num_[1]]
# AUD_rate_5 = [DORsm_rate[2],DORpm_rate[2]]
# AUD_num_5 = [DORsm_num_[2],DORpm_num_[2]]
# AUD_RTnum_5 = [RTsm_num_[2],RTpm_num_[2]]
# with open((dirName+'RTnum_SS_VIS_AUD_6.pkl'), 'rb') as result_file:
#     DORsm_rate,DORpm_rate,DORsm_num_,DORpm_num_,RTsm_num_,RTpm_num_,nL_noRT6,nL_RT6 = pickle.load(result_file)
# SS_rate_6 = [DORsm_rate[0],DORpm_rate[0]]
# SS_num_6 = [DORsm_num_[0],DORpm_num_[0]]
# SS_RTnum_6 = [RTsm_num_[0],RTpm_num_[0]]
# VIS_rate_6 = [DORsm_rate[1],DORpm_rate[1]]
# VIS_num_6 = [DORsm_num_[1],DORpm_num_[1]]
# VIS_RTnum_6 = [RTsm_num_[1],RTpm_num_[1]]
# AUD_rate_6 = [DORsm_rate[2],DORpm_rate[2]]
# AUD_num_6 = [DORsm_num_[2],DORpm_num_[2]]
# AUD_RTnum_6 = [RTsm_num_[2],RTpm_num_[2]]

# In[4] RT analysis
m1 = [];    m2 = [];    m3 = [];    m4 = []
m1_RT = [];    m2_RT = [];    m3_RT = [];    m4_RT = []
m1_rate = [];    m2_rate = [];    m3_rate = [];    m4_rate = []
nL_noRT = [];    nL_RT = []
for AA in [SS_, VIS_, AUD_]:
    AA_T = AA.T
    nL_noRT_ = [];  nL_RT_ = []
    m1_ = 0;    m2_ = 0;    m3_ = 0;    m4_ = 0
    m1_RT_ = 0;    m2_RT_ = 0;    m3_RT_ = 0;    m4_RT_ = 0
    for n in AA_T.index[:]:
        a_ = pd.DataFrame(AA[n])
        ii = 0
        isorno = [0,0,0,0,0]
        for num_ in list(a_[n]):
            ii += 1
            if num_:
                isorno[ii-1] = 1
                
        if isorno[0]:
            m1_ += 1
            if isorno[4]:
                m1_RT_ += 1
                nL_RT_.append(n)
            else:
                nL_noRT_.append(n)
        if isorno[1]:
            m2_ += 1
            if isorno[4]:
                m2_RT_ += 1
                nL_RT_.append(n)
            else:
                nL_noRT_.append(n)
        if isorno[2]:
            m3_ += 1
            if isorno[4]:
                m3_RT_ += 1
                nL_RT_.append(n)
            else:
                nL_noRT_.append(n)
        if isorno[3]:
            m4_ += 1
            if isorno[4]:
                m4_RT_ += 1
                nL_RT_.append(n)
            else:
                nL_noRT_.append(n)
    nL_RT_ = nlID.ID2List(set(nL_RT_),neuronidRange=[7,10])
    nL_noRT_ = nlID.ID2List(set(nL_noRT_),neuronidRange=[7,10])
    nL_RT.append(nL_RT_)
    nL_noRT.append(nL_noRT_)
    m1.append(m1_);    m2.append(m2_);    m3.append(m3_);    m4.append(m4_)
    m1_RT.append(m1_RT_);    m2_RT.append(m2_RT_);    m3_RT.append(m3_RT_);    m4_RT.append(m4_RT_)
    m1_rate.append(m1_RT_/m1_);    m2_rate.append(m2_RT_/m2_);    m3_rate.append(m3_RT_/m3_);    m4_rate.append(m4_RT_/m4_)

with open((dirName+('RTnum_SS_VIS_AUD_{}.pkl').format(layer_)), 'wb') as result_file:
    pickle.dump((m1_rate,m2_rate,m3_rate,m4_rate,m1,m2,m3,m4,m1_RT,m2_RT,m3_RT,m4_RT,nL_noRT,nL_RT), result_file) 

# In[5-3]
SS_rate_ = [m1_rate[0],m2_rate[0],m3_rate[0],m4_rate[0]]
SS_num_ = [m1[0],m2[0],m3[0],m4[0]]
SS_RTnum_ = [m1_RT[0],m2_RT[0],m3_RT[0],m4_RT[0]]
VIS_rate_ = [m1_rate[1],m2_rate[1],m3_rate[1],m4_rate[1]]
VIS_num_ = [m1[1],m2[1],m3[1],m4[1]]
VIS_RTnum_ = [m1_RT[1],m2_RT[1],m3_RT[1],m4_RT[1]]
AUD_rate_ = [m1_rate[2],m2_rate[2],m3_rate[2],m4_rate[2]]
AUD_num_ = [m1[2],m2[2],m3[2],m4[2]]
AUD_RTnum_ = [m1_RT[2],m2_RT[2],m3_RT[2],m4_RT[2]]

figsize = (3.5, 2)
xLabel = ['Module 1', 'Module 2', 'Module 3', 'Module 4']
bar_width = 0.3
fig1 = plt.figure(figsize=figsize)
ax1 = fig1.add_subplot(1, 1, 1)  
xtick=np.asarray(range(len(xLabel)))
ax1.bar(x=xtick-bar_width,width=bar_width,height=np.asanyarray(SS_rate_)*100,label='SS',color=regionNameColor0[1])
ax1.bar(x=xtick,width=bar_width,height=np.asanyarray(VIS_rate_)*100,label='VIS',color=regionNameColor1[1])
ax1.bar(x=xtick+bar_width,width=bar_width,height=np.asanyarray(AUD_rate_)*100,label='AUD',color=regionNameColor2[1])
plt.xticks(xtick, xLabel,rotation=45)
plt.ylim(0,90)
plt.ylabel('Percentage of neurons\nprojecting to RT (%)')
plt.legend()
for ii in range(len(SS_RTnum_)):
    _,pMii_01 = scipy.stats.fisher_exact([ [SS_RTnum_[ii],SS_num_[ii]-SS_RTnum_[ii]], [VIS_RTnum_[ii],VIS_num_[ii]-VIS_RTnum_[ii]] ])
    print('Module',ii+1,'SS vs VIS:  fisher_exact P = ', pMii_01)
    _,pMii_02 = scipy.stats.fisher_exact([ [SS_RTnum_[ii],SS_num_[ii]-SS_RTnum_[ii]], [AUD_RTnum_[ii],AUD_num_[ii]-AUD_RTnum_[ii]] ])
    print('Module',ii+1,'SS vs AUD:  fisher_exact P = ', pMii_02)
    _,pMii_12 = scipy.stats.fisher_exact([ [VIS_RTnum_[ii],VIS_num_[ii]-VIS_RTnum_[ii]], [AUD_RTnum_[ii],AUD_num_[ii]-AUD_RTnum_[ii]] ])
    print('Module',ii+1,'VSI vs AUD: fisher_exact P = ', pMii_12)
plt.savefig(dirName+'barGraph_RT_percentage_of_{}_{}_{}.pdf'.format(regionNameColor0[0],regionNameColor1[0],regionNameColor2[0]),format='pdf')

# In[5-4]
SS_num_rate = np.asarray(SS_num_)/len(neuronList_SS2TH)
VIS_num_rate = np.asarray(VIS_num_)/len(neuronList_VIS2TH)
AUD_num_rate = np.asarray(AUD_num_)/len(neuronList_AUD2TH)
figsize = (3.5, 2)
xLabel = ['Module 1', 'Module 2', 'Module 3', 'Module 4']
bar_width = 0.3
fig1 = plt.figure(figsize=figsize)
ax1 = fig1.add_subplot(1, 1, 1)  
xtick=np.asarray(range(len(xLabel)))
ax1.bar(x=xtick-bar_width,width=bar_width,height=np.asanyarray(SS_num_rate)*100,label='SS',color=regionNameColor0[1])
ax1.bar(x=xtick,width=bar_width,height=np.asanyarray(VIS_num_rate)*100,label='VIS',color=regionNameColor1[1])
ax1.bar(x=xtick+bar_width,width=bar_width,height=np.asanyarray(AUD_num_rate)*100,label='AUD',color=regionNameColor2[1])
plt.xticks(xtick, xLabel,rotation=45)
plt.ylim(0,110)
plt.ylabel('Percentage of neurons\nprojecting to each module (%)')
plt.legend()
for ii in range(len(SS_RTnum_)):
    _,pMii_01 = scipy.stats.fisher_exact([ [SS_num_[ii],len(neuronList_SS2TH)-SS_num_[ii]], [VIS_num_[ii],len(neuronList_VIS2TH)-VIS_num_[ii]] ])
    print('Module',ii+1,'SS vs VIS:  fisher_exact P = ', pMii_01)
    _,pMii_02 = scipy.stats.fisher_exact([ [SS_RTnum_[ii],len(neuronList_SS2TH)-SS_RTnum_[ii]], [AUD_num_[ii],len(neuronList_AUD2TH)-AUD_num_[ii]] ])
    print('Module',ii+1,'SS vs AUD:  fisher_exact P = ', pMii_02)
    _,pMii_12 = scipy.stats.fisher_exact([ [VIS_num_[ii],len(neuronList_VIS2TH)-VIS_num_[ii]], [AUD_num_[ii],len(neuronList_AUD2TH)-AUD_num_[ii]] ])
    print('Module',ii+1,'VSI vs AUD: fisher_exact P = ', pMii_12)
plt.savefig(dirName+'barGraph_eachModule_percentage_of_{}_{}_{}.pdf'.format(regionNameColor0[0],regionNameColor1[0],regionNameColor2[0]),format='pdf')

# In[5]
with open((dirName+'RTnum_SS_VIS_AUD_p.pkl'), 'rb') as result_file:
    m1_rate,m2_rate,m3_rate,m4_rate,m1,m2,m3,m4,m1_RT,m2_RT,m3_RT,m4_RT,nL_noRT5,nL_RT5 = pickle.load(result_file)
SS_rate_5 = [m1_rate[0],m2_rate[0],m3_rate[0],m4_rate[0]]
SS_num_5 = [m1[0],m2[0],m3[0],m4[0]]
SS_RTnum_5 = [m1_RT[0],m2_RT[0],m3_RT[0],m4_RT[0]]
VIS_rate_5 = [m1_rate[1],m2_rate[1],m3_rate[1],m4_rate[1]]
VIS_num_5 = [m1[1],m2[1],m3[1],m4[1]]
VIS_RTnum_5 = [m1_RT[1],m2_RT[1],m3_RT[1],m4_RT[1]]
AUD_rate_5 = [m1_rate[2],m2_rate[2],m3_rate[2],m4_rate[2]]
AUD_num_5 = [m1[2],m2[2],m3[2],m4[2]]
AUD_RTnum_5 = [m1_RT[2],m2_RT[2],m3_RT[2],m4_RT[2]]
with open((dirName+'RTnum_SS_VIS_AUD_h.pkl'), 'rb') as result_file:
    m1_rate,m2_rate,m3_rate,m4_rate,m1,m2,m3,m4,m1_RT,m2_RT,m3_RT,m4_RT,nL_noRT6,nL_RT6 = pickle.load(result_file)
SS_rate_6 = [m1_rate[0],m2_rate[0],m3_rate[0],m4_rate[0]]
SS_num_6 = [m1[0],m2[0],m3[0],m4[0]]
SS_RTnum_6 = [m1_RT[0],m2_RT[0],m3_RT[0],m4_RT[0]]
VIS_rate_6 = [m1_rate[1],m2_rate[1],m3_rate[1],m4_rate[1]]
VIS_num_6 = [m1[1],m2[1],m3[1],m4[1]]
VIS_RTnum_6 = [m1_RT[1],m2_RT[1],m3_RT[1],m4_RT[1]]
AUD_rate_6 = [m1_rate[2],m2_rate[2],m3_rate[2],m4_rate[2]]
AUD_num_6 = [m1[2],m2[2],m3[2],m4[2]]
AUD_RTnum_6 = [m1_RT[2],m2_RT[2],m3_RT[2],m4_RT[2]]

# In[5-1]
figsize = (3.5, 2)
xLabel = ['Module 1', 'Module 2', 'Module 3', 'Module 4']
bar_width = 0.4
rate_5_all = [SS_rate_5, VIS_rate_5, AUD_rate_5]
rate_6_all = [SS_rate_6, VIS_rate_6, AUD_rate_6]
regionNameColor_all = [regionNameColor0, regionNameColor1, regionNameColor2]
num_5_all = [SS_num_5, VIS_num_5, AUD_num_5]
num_6_all = [SS_num_6, VIS_num_6, AUD_num_6]
RTnum_5_all = [SS_RTnum_5, VIS_RTnum_5, AUD_RTnum_5]
RTnum_6_all = [SS_RTnum_6, VIS_RTnum_6, AUD_RTnum_6]
for ii in range(3):
    rate_5 = rate_5_all[ii]
    rate_6 = rate_6_all[ii]
    regionNameColor_ = regionNameColor_all[ii]
    num_5 = num_5_all[ii]
    num_6 = num_6_all[ii]
    RTnum_5 = RTnum_5_all[ii]
    RTnum_6 = RTnum_6_all[ii]
    fig1 = plt.figure(figsize=figsize)
    ax1 = fig1.add_subplot(1, 1, 1)  
    xtick=np.asarray(range(len(xLabel)))
    ax1.bar(x=xtick,width=bar_width,height=np.asanyarray(rate_5)*100,label='Primary area',color=regionNameColor_[1])
    ax1.bar(x=xtick+bar_width,width=bar_width,height=np.asanyarray(rate_6)*100,label='Higher area',
            color=np.asarray(regionNameColor_[1])-0.5)
    _,pM1 = scipy.stats.fisher_exact([ [RTnum_5[0],num_5[0]-RTnum_5[0]], [RTnum_6[0],num_6[0]-RTnum_6[0]] ])
    _,pM2 = scipy.stats.fisher_exact([ [RTnum_5[1],num_5[1]-RTnum_5[1]], [RTnum_6[1],num_6[1]-RTnum_6[1]] ])
    _,pM3 = scipy.stats.fisher_exact([ [RTnum_5[2],num_5[2]-RTnum_5[2]], [RTnum_6[2],num_6[2]-RTnum_6[2]] ])
    _,pM4 = scipy.stats.fisher_exact([ [RTnum_5[3],num_5[3]-RTnum_5[3]], [RTnum_6[3],num_6[3]-RTnum_6[3]] ])
    # ax1.invert_yaxis()
    plt.xticks(xtick+bar_width/2, xLabel,rotation=45)
    plt.ylim(0,110)
    plt.ylabel('Percentage of neurons\nprojecting to RT (%)')
    plt.legend()
    plt.title('p = {:.3f} {:.3f} {:.3f} {:.3f}\n(Fisher exact test)'.format(pM1,pM2,pM3,pM4))
    
    plt.savefig(dirName+'barGraph_RT_percentage_PvsH_of_{}.pdf'.format(regionNameColor_[0]),format='pdf')
# In[5-2]
dirName1 = dirName+'nL_h_RT/'
if not os.path.exists(dirName1):
    os.mkdir(dirName1)
neuronvis = nv.neuronVis((800,600))
for ii in range(3):
    regionNameColor_ = regionNameColor_all[ii]
    # nL__ = nL_noRT6[ii]
    nL__ = nL_RT6[ii]
    # sampleid = '212258'; neuronid = '041.swc'
    # neuronvis.addNeuronByID(sampleid,neuronid,color=[(1,0,1)],dendriteHide=True)
    neuronvis.addNeuronByList(nL__,somaColor=regionNameColor_[1],color=np.asarray(regionNameColor_[1])-0.5,
                              mirrorToRight=True,dendriteHide=True)
    neuronvis.addRegion('TH',[(0,0,0)])
    neuronvis.addRegion('RT',[(0.5,0.5,0)])
    # neuronvis.addRegion(regionNameColor_[0],regionNameColor_[1])
    neuronvis.render.setLineWidth(2)
    neuronvis.render.setBackgroundColor([1,1,1])
    # re.save3View(dirName1, 'noRT_{}_h_{}neurons'.format(regionNameColor_[0],len(nL__)),dist=20000,neuronvis=neuronvis)
    re.save3View(dirName1, 'RT_{}_h_{}neurons'.format(regionNameColor_[0],len(nL__)),dist=20000,neuronvis=neuronvis)
    # neuronvis.render.run()
    # neuronvis.render.savepng((dirName+'noRT_{}.png').format(regionNameColor_[0]))
    neuronvis.clear(root=False,neurons=True,regions=True)
neuronvis.render.closeWindow()

# In[5-3]
# dirName1 = dirName+'RT_VIS_5/'
# # dirName = '../resource/'+regionNameColor_s[0]+'_2_'+regionNameColor_t[0]+'_20230708/'
# if not os.path.exists(dirName1):
#     os.mkdir(dirName1)
    
# re.setRegion('RT')
# re.getRegionMask()
# In[5-4]
neuronvis = nv.neuronVis((800,600))
for ii in range(3)[0:1]:
    regionNameColor_ = regionNameColor_all[ii]
    # nL__ = nL_noRT5[ii]
    nL__ = nL_RT6[ii]
    jj = 2
    for n__ in nL__[jj:jj+1]:        
        # n__ = nL__[9]
        # sampleid = '212258'; neuronid = '041.swc'
        # neuronvis.addNeuronByID(sampleid,neuronid,color=[(1,0,1)],dendriteHide=True)
        neuronvis.addNeuronByList([n__],color=np.asarray(regionNameColor_[1])-0.5,somaColor=regionNameColor_[1],
                                  mirrorToRight=True,dendriteHide=True)
        # tree = iondata.getNeuronTreeByID(n__['sampleid'], n__['name'])
        # re.tree2edges(tree)
        # re.buildTree()
        # neuronvis = re.renderTree([],lineWidth=2,color=np.asarray(regionNameColor_[1])-0.5,somaColor=regionNameColor_[1],backgroundColor=[1,1,1],clearRoot=False,clearRegion=True,axis_=False,neuronvis=neuronvis,clip=[])
        neuronvis.addRegion('TH',[(0,0,0)])
        neuronvis.addRegion('RT',[(0.5,0.5,0)])
        # neuronvis.addRegion(regionNameColor_[0],regionNameColor_[1])
        neuronvis.render.setLineWidth(2)
        neuronvis.render.setBackgroundColor([1,1,1])
        # re.save3View(dirName, 'noRT_{}_5_{}_{}'.format(regionNameColor_[0],nL__[0]['sampleid'],nL__[0]['name']),
        #              dist=20000,neuronvis=neuronvis)
        # re.save3View(dirName, 'RT_{}_5_{}_{}'.format(regionNameColor_[0],nL__[0]['sampleid'],nL__[0]['name']),
        #              dist=20000,neuronvis=neuronvis)
        neuronvis.render.run()
        neuronvis.render.savepng((dirName+'manual_RT_{}_h_{}_{}.png').format(regionNameColor_[0],n__['sampleid'],n__['name']))
        neuronvis.clear(root=False,neurons=True,regions=True)
        jj += 1
neuronvis.render.closeWindow()

# In[6] show axon in VP
neuronList_set = [neuronList_SS2TH, neuronList_VIS2TH, neuronList_AUD2TH]
for ii in range(len(regionNameColor_set))[1:3]:
    neuronList1 = neuronList_set[ii]
    regionName_1 = 'VPL'
    re.setRegion(regionName=regionName_1,regionColor=[0,0,0])
    pngName = '{}_2_'.format(regionNameColor_set[ii][0])+re.regionName+'_right'
    re.getRegionMask()
    neuronvis = nv.neuronVis((1200,900),renderModel=0) 
    neuronvis.addRegion(re.regionName,re.regionColor)
    
    for neuron in tqdm(neuronList1[:]):
        # pngName = neuronList_ID[ii]
        tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
        edges = re.tree2edges(tree,side='right',mirrorSomaTo='right')
        if edges:   
            re.buildTree(edges,somaHide=True)
            neuronvis = re.renderTree(lineWidth=1,color=regionNameColor_set[ii][1],somaColor=[1,1,1],
                                   backgroundColor=[1,1,1],clearRoot=True,clearRegion=False,axis_=False,
                                   neuronvis=neuronvis,clip=[0,0,1,-5700.0])
            # re.render3D()
            # re.save3View(dirName, pngName)
            # neuronvis.render.closeWindow()        
    re.save3View(dirName,pngName,dist=10000)
    re.addAxis()
    re.render3D()
    neuronvis.render.savepng(dirName+'manual_'+pngName+'.png')
    neuronvis.render.closeWindow()



