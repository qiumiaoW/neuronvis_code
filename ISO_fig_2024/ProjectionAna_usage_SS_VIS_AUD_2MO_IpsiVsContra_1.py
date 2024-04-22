# -*- coding: utf-8 -*-
"""
Created on Thu Apr 11 15:12:56 2024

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
pa_1 = PA.ProjectionAna()
import tensorflow as tf
import pickle
from tqdm import tqdm
import NeuronProcess
from scipy.stats import stats
import NeuronListID as NLID
nlID = NLID.NeuronListID()
from collections import Counter
import RenderEdges
re = RenderEdges.RenderEdges()
import IONData
iondata = IONData.IONData()
import Flatmap
flatenPara = Flatmap.createSurfaceGraph()
import cv2


def distance_(p1,p2):
    return ((p1.x-p2.x)**2+(p1.y-p2.y)**2+(p1.z-p2.z)**2)**0.5

layer = [120, 400, 570, 850, 1200] # in micron, SS results employing ../neuronVis/LayerThickness.py
layerName = ['L1','L2/3','L4','L5','L6']

regionColor_all_vs = [ [[0.8,0.3,0],[1,0.7,0.2]],[[0.0,0.6,0.0],[0.4,1,0.4]],[[0,0.3,0.8],[0.2,0.7,1]] ]
regionNameColor_all = [ ['SS',[1,0.5,0]],['VIS',[0.2,0.8,0.2]],['AUD',[0,0.5,1]] ]
regionNameColor_t = pa_0.setTargetRegion('MO',color = [0.5, 0.5, 0.5])
thresholdNum = 5
prop_ = 'terminal'

# In[0-0]
dirName = '../resource/2024_Ana_1/'+'SS_VIS_AUD_2_'+regionNameColor_t[0]+'_IpsiVsContra_20240411/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
# In[0-1] get ipsi/contra terminal num
ipsi_mean = []
contra_mean = []
df_all = []
nList_all = []
for ii in range(3):
    pa = copy.deepcopy(pa_0)
    regionNameColor_s = pa.setSourceRegion(regionNameColor_all[ii][0],regionNameColor_all[ii][1])
    neuronList = pa.getNeuronList(checkSwc=False,side='bilateral',thresholdNum=thresholdNum,prop_=prop_)
    pa.getParentbr(['MO'])
    df_ = pa.getTargetProperty(prop_=prop_)
    df_all.append(df_)
    nList_all.append(pa.nList)
    ipsi_ = df_.iloc[0,:]
    contra_ = df_.iloc[1,:]
    ipsi_mean.append(ipsi_.mean())
    contra_mean.append(contra_.mean())

with open((dirName+'neuronList_terminalNum.pkl'), 'wb') as f:
    pickle.dump((nList_all,df_all,ipsi_mean,contra_mean), f) 
# In[1] bar plot
fig1 = plt.figure(figsize=(6,3))
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.4
for ii in range(3):
    ax1.bar(x=ii-0.5*bar_width,height=np.array(ipsi_mean[ii]),width=bar_width
            ,label=regionNameColor_all[ii][0]+'_ipsi',color=regionColor_all_vs[ii][0])
    ax1.bar(x=ii+0.5*bar_width,height=np.array(contra_mean[ii]),width=bar_width
            ,label=regionNameColor_all[ii][0]+'_contra',color=regionColor_all_vs[ii][1])
plt.xticks(range(3), [regionNameColor_all[0][0],regionNameColor_all[1][0],regionNameColor_all[2][0]])
plt.ylabel('Mean terminal number')
# plt.title('p = {:.3f} {:.3f} {:.3f} (Fisher exact test)'.format(p0,p1,p2))
plt.legend()
plt.savefig(dirName+'barGraph_SS_VIS_AUD_2_MO_ipsiVsContra_terminalNum.pdf',format='pdf')

# In[2-1] cre analysis
colorSet = ['grey','darkred','r','lightcoral','orange','gold','darkgreen','limegreen','cyan','b']
num_all = []
value_counts_all = []
nList_all_ = []
for ii in range(3)[:]:
    nList = nList_all[ii]
    nList = nlID.listAddInfo(nList)
    nList_all_.append(nList)
    # mouseline = []
    # genelayer = []
    # for n_ in nList:
    #     mouseline.append(n_['mouseline'])
    #     genelayer.append(n_['genelayer'])
    # # mouseline_set = sorted(set(mouseline))
    # df_ = df_all[ii]
    # df_T = df_.T
    # df_T['Cre'] = mouseline
    # df_T['Layer'] = genelayer
    # df_T = df_T.sort_values(by=['Layer','Cre'],ascending=True,axis = 0)
    # num_ = df_T.shape[0]
    # num_all.append( num_ )
    
    # # cre_ = list(set(df_T['Cre']))
    # # cre_.sort(key=list(df_T['Cre']).index)    
    
    # counter_ = Counter(df_T['Cre'])
    # cre_ = list(counter_)
    # count_ = counter_.values()
    
    # fig = plt.figure(figsize=(3, 3))
    # plt.pie(count_,labels=cre_,autopct='%1.1f%%',colors=colorSet)
    # plt.axis('equal')
    # plt.title(('{} projecting to MO ({} neurons)').format(regionNameColor_all[ii][0],num_))
    # fig.savefig(dirName+'pieGraph_{}_2_MO_crePercentage.pdf'.format(regionNameColor_all[ii][0]),format='pdf')
    
    # value_counts = pd.DataFrame(count_)
    # value_counts.set_index(pd.Index(cre_),inplace=True)
    
    # # value_counts = df_T['Cre'].value_counts(normalize=True) * 100
    # # value_counts = value_counts.sort_index(ascending=True,axis = 0)
    # value_counts_all.append( value_counts )
    
with open((dirName+'nList_all_.pkl'), 'wb') as f:
    pickle.dump(nList_all_, f) 
    
# In[2-2] remove c57
for ii in range(3)[:]:
    nList = nList_all_[ii]
    mouseline = []
    genelayer = []
    for n_ in nList:
        mouseline.append(n_['mouseline'])
        genelayer.append(n_['genelayer'])
    df_ = df_all[ii]
    df_T = df_.T
    df_T['Cre'] = mouseline
    df_T['Layer'] = genelayer
    df_T = df_T.sort_values(by=['Layer','Cre'],ascending=True,axis = 0)
    num_ = df_T.shape[0]
    
    counter_ = Counter(df_T['Cre'])
    cre_ = list(counter_)
    count_ = list(counter_.values())
    
    pa_1.setSourceRegion(regionNameColor_all[ii][0])
    neuronList = pa_1.getNeuronList()
    nList = nlID.listAddInfo(neuronList)
    df__ = pd.DataFrame(nList)
    df__ = df__.sort_values(by=['genelayer','mouseline'],ascending=True,axis = 0)    
    counter__ = Counter(df__['mouseline'])
    count_total = []
    for cre__ in cre_:
        count_total.append(counter__[cre__])
    
    fig = plt.figure(figsize=(3, 3))
    plt.pie(np.array(count_[1:])/np.array(count_total[1:]),labels=cre_[1:],autopct='%1.1f%%',colors=colorSet[1:])
    plt.axis('equal')
    plt.title(('{} projecting to MO ({} neurons)').format(regionNameColor_all[ii][0],num_-count_[0]))
    fig.savefig(dirName+'pieGraph_{}_2_MO_crePercentage_rmC57_normalized.pdf'.format(regionNameColor_all[ii][0]),format='pdf')
    
# In[3] terminal layer analysis
for ii in range(3)[0:1]:
    # pa.getTargetRegion(neuronList=nList_all_[ii],st_level=11,root='MO',higherLevel=False)
    # df_ = pa.getTargetProperty(prop_=prop_)
    pa = copy.deepcopy(pa_0)
    pa.getSomaDepth(neuronList=nList_all_[ii])
    pa.getEndPosition()
    endD = pa.getEndDepth()
    endP = pa.endPosition
    somaD = pa.somaDepth
    somaP = pa.somaPosition
    somaRegion = pa.somaRegion
    nList = pa.nList
    
    jj = 0
    endD_ipsi = [];    endD_contra = []
    somaD_ipsi = [];    somaD_contra = []
    endP_ = [];     somaP_ = []
    for points in endP:
        contra_Tag = False
        ipsi_Tag = False
        somaP_.append(somaP[jj].xyz)
        endP__ = []
        kk = 0
        for p in points:
            endP__.append(p.xyz)
            if p.xyz[2] < 5700:
                endD_contra.append(endD[jj][kk])
                contra_Tag = True
            else:
                endD_ipsi.append(endD[jj][kk])
                ipsi_Tage = True                    
            kk += 1
            
        if contra_Tag:
            somaD_contra.append(somaD[jj])
            if ipsi_Tage:
                somaD_ipsi.append(somaD[jj])
        else:
            somaD_ipsi.append(somaD[jj])
        endP_.append(endP__)
        jj += 1
    
    with open((dirName+'{}_2_MO_somaD_endP_endD_somaP_somaRegion_nList.pkl').format(regionNameColor_all[ii][0]), 'wb') as f:
        pickle.dump((somaD,endP_,endD,somaP_,somaRegion,nList), f)
        
    fig = plt.figure(figsize=(1, 3))
    ax1 = fig.add_subplot(1, 1, 1)  
    data = pd.DataFrame(endD_ipsi, columns=['Depth'])
    ax1 = sns.kdeplot( data=data,y='Depth',shade=None,color=regionColor_all_vs[ii][0]
                      ,label=('Ipsi. ({} neurons)').format(len(somaD_ipsi)) )
    plt.scatter(-0.0008*np.ones(len(somaD_ipsi)), somaD_ipsi,c=regionColor_all_vs[ii][0],s=1)
    data = pd.DataFrame(endD_contra, columns=['Depth'])
    ax1 = sns.kdeplot( data=data,y='Depth',shade=None,color=regionColor_all_vs[ii][1]
                      ,label=('Contra. ({} neurons)').format(len(somaD_contra)) )
    plt.scatter(-0.0004*np.ones(len(somaD_contra)), somaD_contra,c=regionColor_all_vs[ii][1],s=1)
    ax1.set_ylabel("Depth ($\mu$m)")  
    ax1.set_ylim([0,1250])
    ax1.invert_yaxis()    
    ax1.set_xlim([-0.001,0.008])
    ax1.set_title(regionNameColor_all[ii][0]+' projecting to '+regionNameColor_t[0])
    ax1.legend()
    # fig.savefig(dirName+'kdeplot_{}_2_MO_terminal_soma_{}.pdf'.format(regionNameColor_all[ii][0],len(somaP_)),format='pdf')

# In[4] soma region analysis
for ii in range(3)[0:1]:
    with open((dirName+'{}_2_MO_somaD_endP_endD_somaP_somaRegion_nList.pkl').format(regionNameColor_all[ii][0]), 'rb') as f:
        somaD,endP_,endD,somaP_,somaRegion,nList = pickle.load(f)
    somaRegion_ = []
    for regi in somaRegion:
        if regionNameColor_all[ii][0] in regi:
            somaRegion_.append(regi)
    counter_ = Counter(sorted(somaRegion_))
    cre_ = list(counter_)
    # cre_[0],cre_[1] = cre_[1],cre_[0] # _____________________need to manually adjust_____________________________AUD
    # cre_[0],cre_[1],cre_[4] = cre_[4],cre_[0],cre_[1] # _____________________need to manually adjust_____________________________VIS
    count_ = list( counter_.values() )
    # count_[0],count_[1] = count_[1],count_[0]# _____________________need to manually adjust_____________________________AUD
    # count_[0],count_[1], count_[4] = count_[4], count_[0],count_[1]# _____________________need to manually adjust____________________________VIS
    
    num_ = []
    for regi in cre_:
        pa_1.setSourceRegion(regi)
        neuronList = pa_1.getNeuronList()
        num_.append(len(neuronList))
    
    fig = plt.figure(figsize=(3, 3))
    plt.pie(np.array(count_)/np.array(num_),labels=cre_,autopct='%1.1f%%',colors=colorSet[1:])
    plt.axis('equal')
    plt.title(('{} projecting to MO ({} neurons)').format(regionNameColor_all[ii][0],len(somaRegion_)))
    fig.savefig(dirName+'pieGraph_{}_2_MO_somaRegion_normalized.pdf'.format(regionNameColor_all[ii][0]),format='pdf')

# In[4-1] flatmap
for ii in range(3)[0:1]:
    with open((dirName+'{}_2_MO_somaD_endP_endD_somaP_somaRegion_nList.pkl').format(regionNameColor_all[ii][0]), 'rb') as f:
        somaD,endP_,endD,somaP_,somaRegion,nList = pickle.load(f)
    
    pa.p2d(somaP_)
    position = pa.pointOut20
    flattened_position=[]
    for p in position:
        flattened_position.append(Flatmap.map2Flatmap(flatenPara,np.array(p)*2,findNearest=True))
    flatmapedge=cv2.imread('../resource/flatmapedge.png',1) # 20 um
    for p in flattened_position:
        if p:
            cv2.circle(flatmapedge, (int(p[0]), int(p[1])),4,np.array(regionNameColor_all[ii][1])*255,-1)
        
    for endP__ in endP_:
        pa.p2d(endP__)
        position = pa.pointOut20
        flattened_position=[]
        for p in position:
            flattened_position.append(Flatmap.map2Flatmap(flatenPara,np.array(p)*2,findNearest=True))
        for p in flattened_position:
            if p:
                cv2.circle(flatmapedge, (int(p[0]), int(p[1])),4,255-np.array(regionNameColor_all[1][1])*255,-1)
    
    fig1 = plt.figure()
    plt.imshow(flatmapedge)
    plt.box(on=False)
    plt.xticks(ticks=[])
    plt.yticks(ticks=[])
    plt.savefig((dirName+regionNameColor_all[ii][0]+'_{:0>3d}soma_end_flatmap.pdf').format(len(somaP_)),format='pdf' )

# In[5] symmetry analysis
for ii in range(3)[:]:
    with open((dirName+'{}_2_MO_somaD_endP_endD_somaP_somaRegion_nList.pkl').format(regionNameColor_all[ii][0]), 'rb') as f:
        somaD,endP_,endD,somaP_,somaRegion,nList = pickle.load(f)
    overlap_ = []
    nList_bi = []
    jj = 0
    for points in endP_:
        endP_contra = [];   endP_ipsi = []
        for p in points:
            if p[2] < 5700:
                p[2] = 11400 - p[2]
                endP_contra.append(p)
            else:
                endP_ipsi.append(p)
        if endP_contra and endP_ipsi:
            if len(endP_contra) >= thresholdNum and len(endP_ipsi) >= thresholdNum:
                density_contra = NeuronProcess.densityEstimation3D( np.array(endP_contra) )
                density_ipsi = NeuronProcess.densityEstimation3D( np.array(endP_ipsi) )
                overlap_.append(NeuronProcess.getOverlap(density_contra, density_ipsi))
                nList_bi.append(nList[jj])
        jj += 1
    with open((dirName+'{}_2_MO_overlap_nList_bi_.pkl').format(regionNameColor_all[ii][0]), 'wb') as f:
        pickle.dump((overlap_,nList_bi), f) 
        
# In[5-1] 
for ii in range(3)[0:1]:
    with open((dirName+'{}_2_MO_overlap_nList_bi_.pkl').format(regionNameColor_all[ii][0]), 'rb') as f:
        overlap_,nList_bi = pickle.load(f) 
        
    fig = plt.figure(figsize=(3, 3))
    h = plt.hist(overlap_,bins=10,color=regionNameColor_all[ii][1],log=True)
    plt.title(('{} projecting to MO').format(regionNameColor_all[ii][0]))
    plt.xlabel('Symmetry')
    plt.ylabel('The number of neurons')
    fig.savefig(dirName+'histPlot_{}_2_MO_overlap.pdf'.format(regionNameColor_all[ii][0]),format='pdf')
    
    jj = 0
    for neuron in nList_bi:
        if overlap_[jj] > 0.4:
            pngName = neuron['sampleid']+'_'+neuron['name']
            neuronvis = nv.neuronVis((800,600))
            neuronvis.addRegion(regionNameColor_all[ii][0],[(0.5,0.5,0.5)])
            neuronvis.addRegion(regionNameColor_t[0],[(0.5,0.5,0.5)])
            neuronvis.addNeuronByID(neuron['sampleid'], neuron['name'],somaColor=1-np.array(regionNameColor_all[ii][1])
                                    ,axonColor=regionNameColor_all[ii][1],somaHide=False,mirrorToRight=True
                                    ,axonHide=False,dendriteHide=True)
            neuronvis.render.setBackgroundColor([1,1,1])
            neuronvis.render.setLineWidth(3)
            re.save3View(dirName,pngName,15000,neuronvis)
            neuronvis.render.run()
            neuronvis.render.savepng(dirName+'manual_'+pngName+'.png')
            neuronvis.render.closeWindow()
        jj += 1

# In[6] to STR
dirName1 = dirName+'2STR/'
if not os.path.exists(dirName1):
    os.mkdir(dirName1)

regionNameColor_t = pa_0.setTargetRegion('STR',color = [0.5, 0.5, 0.5])
with open((dirName+'nList_all_.pkl'), 'rb') as f:
    nList_all_ = pickle.load(f)
nList_2STR = []
for ii in range(3)[1:2]: 
    pa = copy.deepcopy(pa_0)
    regionNameColor_s = pa.setSourceRegion(regionNameColor_all[ii][0],regionNameColor_all[ii][1])
    neuronList = pa.getNeuronList(neuronList=nList_all_[ii],checkSwc=False,side='bilateral'
                                  ,thresholdNum=thresholdNum,prop_=prop_)
    nList_2STR.append(neuronList)
    
    pngName = regionNameColor_all[ii][0]+'2'+regionNameColor_t[0]
    neuronvis = nv.neuronVis((800,600))
    neuronvis.addRegion(regionNameColor_all[ii][0],[(0.5,0.5,0.5)])
    neuronvis.addRegion('MO',[(0.5,0.5,0.5)])
    neuronvis.addRegion(regionNameColor_t[0],[(0.5,0.5,0.5)])
    neuronvis.addNeuronByList(neuronList,somaColor=1-np.array(regionNameColor_all[ii][1])
                            ,axonColor=regionNameColor_all[ii][1],somaHide=False,mirrorToRight=True
                            ,axonHide=False,dendriteHide=True)
    neuronvis.render.setBackgroundColor([1,1,1])
    re.save3View(dirName1,pngName,15000,neuronvis)
    neuronvis.render.run()
    neuronvis.render.savepng(dirName1+'manual_'+pngName+'.png')
    neuronvis.render.closeWindow()
    
# In[6-1]
# color_list = ['darkred', 'r', 'lightcoral', 'saddlebrown', 'orangered', 'chocolate','orange',
#               'gold', 'y', 'yellow','darkgreen','limegreen','yellowgreen', 'g', 'lawngreen',
#               'palegreen','cyan','b', 'dodgerblue','c','skyblue','navy', 'indigo','slateblue',
#               'm','blueviolet', 'deeppink','violet', 'hotpink','pink']
for ii in range(3)[0:1]:
    subbrUnique,parentbrUnique = pa.getTargetRegion(neuronList=nList_2STR[ii],st_level=8,root='root',higherLevel=False)
    df1 = pa.getTargetProperty(neuronList=nList_2STR[ii], prop_=prop_)  
    df1_0 = copy.deepcopy(df1)
    df1_0['Parent'] = pa.parentbrIpsi + pa.parentbrContra
    parent_ = df1_0.pop('Parent')
    df1_mean = df1.mean(axis=1)
    df1_0[df1_mean<thresholdNum] = 0
    df1_0_rm0 = df1_0[(df1_0.T != 0).any()]
    df1_0_rm0[df1_0_rm0<thresholdNum] = 0
    parent__ = parent_[df1_mean>=thresholdNum]
    
    rgb = sns.color_palette("tab10",1+len(parent__.unique()))
    if len(rgb) > 3:
        rgb.pop(3)
    lut1 = dict(zip(parent__.unique(),rgb ))
    c_parent = parent__.map(lut1)
    g = sns.clustermap(df1_0_rm0, fmt="d", metric='euclidean', method='ward', cmap='Reds',vmax=100,
                        xticklabels=False, yticklabels=True, row_cluster=False,row_colors=c_parent)
    species = pd.Series(data = c_parent)
    lut = dict(zip(pd.Series(parent__).unique(), species.unique()))
    handles = [Patch(facecolor=lut[Key]) for Key in lut]
    plt.legend(handles, lut, title='Parent',
                bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
    fig = g.fig
    fig.savefig(dirName1+regionNameColor_all[ii][0]+('_heatmap_parentLegend_{}neurons.pdf').format(len(nList_2STR[ii])),format='pdf')

# In[6-2]
regionName_1 = 'STR'
re.setRegion(regionName=regionName_1,regionColor=[0,0,0])
re.getRegionMask()
for ii in range(3)[0:]:
    pngName = '{}_2_'.format(regionNameColor_all[ii][0])+re.regionName
    neuronvis = nv.neuronVis((1200,900),renderModel=0) 
    neuronvis.addRegion(re.regionName,re.regionColor)
    
    for neuron in tqdm(nList_2STR[ii]):
        # pngName = neuronList_ID[ii]
        tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
        edges = re.tree2edges(tree,side='right',mirrorSomaTo='right')
        if edges:   
            re.buildTree(edges,somaHide=True)
            neuronvis = re.renderTree(lineWidth=1,color=regionNameColor_all[ii][1],somaColor=1-np.array(regionNameColor_all[ii][1]),
                                   backgroundColor=[1,1,1],clearRoot=True,clearRegion=False,axis_=False,
                                   neuronvis=neuronvis,clip=[])
            # re.render3D()
            # re.save3View(dirName, pngName)
            # neuronvis.render.closeWindow()        
    re.save3View(dirName1,pngName,dist=10000)
    re.addAxis()
    re.render3D()
    neuronvis.render.savepng(dirName1+'manual_'+pngName+'.png')
    neuronvis.render.closeWindow()

# In[6-3]
regionName_1 = 'STR'
re.setRegion(regionName=regionName_1,regionColor=[0,0,0])
re.getRegionMask()
pngName = 'SS_VIS_AUD_2_'+re.regionName
neuronvis = nv.neuronVis((1200,900),renderModel=0) 
neuronvis.addRegion(re.regionName,re.regionColor)
for ii in range(3)[0:]:    
    for neuron in tqdm(nList_2STR[ii]):
        # pngName = neuronList_ID[ii]
        tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
        edges = re.tree2edges(tree,side='right',mirrorSomaTo='right')
        if edges:   
            re.buildTree(edges,somaHide=True)
            neuronvis = re.renderTree(lineWidth=1,color=regionNameColor_all[ii][1],somaColor=1-np.array(regionNameColor_all[ii][1]),
                                   backgroundColor=[1,1,1],clearRoot=True,clearRegion=False,axis_=False,
                                   neuronvis=neuronvis,clip=[])
            # re.render3D()
            # re.save3View(dirName, pngName)
            # neuronvis.render.closeWindow()        
re.save3View(dirName1,pngName,dist=10000)
re.addAxis()
re.render3D()
neuronvis.render.savepng(dirName1+'manual_'+pngName+'.png')
neuronvis.render.closeWindow()



