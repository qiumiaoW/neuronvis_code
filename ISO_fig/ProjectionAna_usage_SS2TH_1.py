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
# In[0-0]
pa = copy.deepcopy(pa_0)
# regionNameColor = ['SS',[0,0,1]]
regionNameColor_s = pa.setSourceRegion('SS',color = [(1, 0, 1)])
regionNameColor_t = pa.setTargetRegion('TH',color = [(0, 1, 0)])
thresholdNum = 0
prop_ = 'project'
# In[0]
neuronList = pa.getNeuronList(checkSwc=False,side='bi',thresholdNum=thresholdNum,prop_=prop_)

# In[0-1]
dirName = '../resource/SS_VIS_AUD_2_TH_20230708_1124/'
# dirName = '../resource/'+regionNameColor_s[0]+'_2_'+regionNameColor_t[0]+'_20230708/'
if not os.path.exists(dirName):
    os.mkdir(dirName)

# In[2] cluster in TH
pa.getTargetRegion(neuronList=neuronList, st_level=9,root='TH',higherLevel=True)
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
fig.savefig((dirName+'clusterHeatmap_parentLegend_{:>03d}neurons.pdf').format(len(neuronList)),format='pdf')

# In[6] project region num
nnndf = copy.deepcopy(nndf)
rmLength = thresholdLen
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

# In[5] get occupy volume in TH
dirName = dirName + 'keepMainBranch/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
occupyVolume_ = []
axonLength_ = []
regionList = pa.parentbrUnique
# regionList = ['RT']
# regionList = pa.subbrUnique_
# regionList = ['VPL','VPM','PO','VM']
# regionList = ['VAL','SPFp','VPLpc','VPMpc','SPA','SPFm','PoT','MGm','MGv','PF','RT',
#               'CL','MD','PCN','Eth','LP','RE','POL','LD','LGv','PIL','SGN','IntG','VPL','VPM','PO','VM']
# regionList = ['SPFp','VPMpc','MD','PIL']
# In[5_] get occupy volume in TH
regionColor = regionNameColor_t[1]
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
        # neuron = neuronList[180]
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
        if allBr.shape[2]>rootz:
            somaSide = 'left'
        else:
            somaSide = 'right'
        for edge in neuronT.edges:
            pointsin = []
            axonInLen = 0
            for point in edge.data:
                # z=int(point.z/10) # left
                # z=allBr.shape[2]*2-int(point.z/10) # right
                if ipsi:
                    z=int(point.z/10) if allBr.shape[2]>rootz else allBr.shape[2]*2-int(point.z/10) # ipsi
                else:
                    z=int(point.z/10) if allBr.shape[2]<rootz else allBr.shape[2]*2-int(point.z/10) # contra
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
        v,mask = NeuronProcess.getOccupyVolume(newNeuron1,br1,occupyRange=occupyRange,ipsi=ipsi,somaSide=somaSide)
        occupyVolume.append(v)
        # # mask[mask==1] = 255
        # # nrrd.write(dirName+regionName+'_occupy_Volume_{}-{}.nrrd'.format(neuron['sampleid'], neuron['name']),mask)
        # verts,faces,_,_ = measure.marching_cubes(mask,0,method='lorensen',spacing=(10,10,10))
        # mesh = trimesh.Trimesh(vertices=verts,faces=faces)
        # mesh.export(objName)
        #In[5-0-2]
    occupyVolume_.append(occupyVolume)
    axonLength_.append(axonLength)
# with open((dirName+'occupyVolume_axonLength_regionList.pkl'), 'wb') as result_file:
#     pickle.dump((occupyVolume_,axonLength_,regionList), result_file) 
# In[5__] get occupy volume in TH
maxY = 60 #_______________________________________
neuronList_ID = []
for n in neuronList:
    neuronList_ID.append(n['sampleid']+'-'+n['name'])
dataframe = pd.DataFrame()
dataframe['ID'] = neuronList_ID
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
    data['Length'] = dataframe['Length']*1e-3#[dataframe['cluster']==clusterTag] # in 1e3 um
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
    ax1.set_ylim([0,maxY])
    # ax1.invert_yaxis()    
    ax1.set_title(('{}').format(regionName))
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
    ax2.set_ylim([0,maxY])
    ax2.set_title(('{}').format(regionName))
    plt.savefig((dirName+regionName+'_axon_density_{}_num{:0>3d}.pdf').format(clusterTag,data.shape[0]),format='pdf')
    plt.savefig((dirName+regionName+'_axon_density_{}_num{:0>3d}.png').format(clusterTag,data.shape[0]))
    
    fig3 = plt.figure()
    ax3 = fig3.add_subplot(1, 1, 1)  
    binNum = 20
    ax3 = sns.histplot(data=data,x='Length',bins=range(0,int(5*1e1),int((5*1e1)/binNum)),kde=True)
    ax3.set_xlabel("Length (mm)")
    ax3.set_ylabel("Number of neurons")
    ax3.set_xlim([0,5*1e1])
    ax3.set_ylim([0,maxY])
    ax3.set_title(('{}').format(regionName))
    plt.savefig((dirName+regionName+'_length_{}_num{:0>3d}.pdf').format(clusterTag,data.shape[0]),format='pdf')
    plt.savefig((dirName+regionName+'_length_{}_num{:0>3d}.png').format(clusterTag,data.shape[0]))
    ii += 1
df_v.to_csv((dirName+'occupy_Volume_rm{:0>3d}mm_ipsi.csv').format(thresholdLen))
df_l.to_csv((dirName+'axon_Length_rm{:0>3d}mm_ipsi.csv').format(thresholdLen))
df_d.to_csv((dirName+'axon_Density_rm{:0>3d}mm_ipsi.csv').format(thresholdLen))

# In[9] DORpm vs DORsm
f = dirName+'axon_Density_rm001mm_ipsi.csv'
density_ = pd.read_csv(f)
df = pd.DataFrame()
df['DORpm'] = density_['DORpm']
df['DORsm'] = density_['DORsm']
df = df.set_index(density_['ID'])
df = df.fillna(0)
ndf = df.loc[~(df==0).all(axis=1)] # remove all 0 row

# In[9-0]
ndf['Bigger'] = 0
for ii in range(ndf.shape[0]):
    if ndf['DORpm'][ii] > ndf['DORsm'][ii]:
        ndf['Bigger'][ii] = 1
ndf = ndf.sort_values(by=['Bigger','DORpm','DORsm'],ascending=False,axis = 0)
ndf.pop('Bigger')
fig = plt.figure(figsize=(0.8, 4), dpi=400)
sns.heatmap(ndf*1000,cmap='coolwarm',yticklabels='',vmax=2)
plt.savefig(dirName+'axon_Density_DORpm_DORsm.pdf',format='pdf')

# In[9-1]
ndf['Smaller'] = 1
for ii in range(ndf.shape[0]):
    if ndf['DORpm'][ii] > ndf['DORsm'][ii]:
        ndf['Smaller'][ii] = 0
ndf = ndf.sort_values(by=['Smaller','DORsm','DORpm'],ascending=False,axis = 0)
ndf.pop('Smaller')
fig = plt.figure(figsize=(0.8, 4), dpi=400)
sns.heatmap(ndf*1000,cmap='coolwarm',yticklabels='',vmax=2)
plt.savefig(dirName+'axon_Density_DORsm_DORpm.pdf',format='pdf')

# In[10] DORpm vs DORsm
maxY = 170 #_______________________________________
f = dirName+ 'keepMainBranch/'+'occupy_Volume_rm001mm_ipsi.csv'
volume_ = pd.read_csv(f)
# volume_ = volume_.fillna(0)
f = dirName+ 'keepMainBranch/'+'axon_Density_rm001mm_ipsi.csv'
density_ = pd.read_csv(f)
# density_ = density_.fillna(0)
f = dirName+ 'keepMainBranch/'+'axon_Length_rm001mm_ipsi.csv'
length_ = pd.read_csv(f,index_col=1)
# length_ = length_.fillna(0)

# In[10-1] 
fig1 = plt.figure()
ax1 = fig1.add_subplot(1, 1, 1)  
binNum = 25
ax1_0 = sns.histplot(data=volume_,x='DORpm',bins=range(0,int(8*1e7),int((8*1e7)/binNum)),kde=False,color='deepskyblue')
ax1_1 = sns.histplot(data=volume_,x='DORsm',bins=range(0,int(8*1e7),int((8*1e7)/binNum)),kde=False,color='hotpink')
ax1.set_xlabel("Volume ($\mu$m$^3$)")
ax1.set_ylabel("Number of neurons")
ax1.set_xlim([0,7*1e7])
ax1.set_ylim([0,maxY])
# ax1.set_title(('{}').format(regionName))
plt.legend(labels=['DORpm','DORsm'])
plt.savefig((dirName+'DORpm_vs_DORsm_occupy_Volume_num{:0>3d}.pdf').format(volume_.shape[0]),format='pdf')

fig2 = plt.figure()
ax2 = fig2.add_subplot(1, 1, 1)  
binNum = 40
ax2 = sns.histplot(data=density_*1000,x='DORpm',bins=np.asanyarray(range(0,int(2*1e3),int((2*1e3)/binNum)))/1e3,kde=False,color='deepskyblue')
ax2 = sns.histplot(data=density_*1000,x='DORsm',bins=np.asanyarray(range(0,int(2*1e3),int((2*1e3)/binNum)))/1e3,kde=False,color='hotpink',)
ax2.set_xlabel("Axon density ($\mu$m$^-$$^2$)")  
ax2.set_ylabel("Number of neurons")
ax2.set_xlim([0.400,1.5])
ax2.set_ylim([0,maxY])
# ax2.set_title(('{}').format(regionName))
plt.legend(labels=['DORpm','DORsm'])
plt.savefig((dirName+'DORpm_vs_DORsm_axon_density_num{:0>3d}.pdf').format(density_.shape[0]),format='pdf')

fig3 = plt.figure()
ax3 = fig3.add_subplot(1, 1, 1)  
binNum = 20
ax3 = sns.histplot(data=length_*0.001,x='DORpm',bins=range(0,int(5*1e1),int((5*1e1)/binNum)),kde=False,color='deepskyblue')
ax3 = sns.histplot(data=length_*0.001,x='DORsm',bins=range(0,int(5*1e1),int((5*1e1)/binNum)),kde=False,color='hotpink')
ax3.set_xlabel("Length (mm)")
ax3.set_ylabel("Number of neurons")
ax3.set_xlim([0,5*1e1])
ax3.set_ylim([0,maxY])
# ax3.set_title(('{}').format(regionName))
plt.legend(labels=['DORpm','DORsm'])
plt.savefig((dirName+'DORpm_vs_DORsm_length_num{:0>3d}.pdf').format(length_.shape[0]),format='pdf')

# In[11] quantify projection strength
regionNameColor0 = ['SS', [1.0,0.5,1.0]]
regionNameColor1 = ['VIS', [0.5,1.0,0.5]]
regionNameColor2 = ['AUD', [0.5,0.5,1.0]]
# layer_ = '6'
layer_ = 'all' #useless
f = '../resource/SS_2_TH_20230708/keepMainBranch/'+'axon_Length_rm001mm_ipsi.csv'
data = pd.read_csv(f,index_col=1)
nL_SS_all = nlID.listAddInfo(nlID.ID2List(data.index,neuronidRange=[7,10]))
# nL_SS_p = [];     nL_SS_h = []
# for neuron in nL_SS_all:
#     # if layer_ in neuron['region']:
#     if regionNameColor0[0]+'p' in neuron['region']:
#         nL_SS_p.append(neuron)
#     else:
#         nL_SS_h.append(neuron)

f = '../resource/VIS_2_TH_20230709/keepMainBranch/'+'axon_Length_rm001mm_ipsi.csv'
data = pd.read_csv(f,index_col=1)
nL_VIS_all = nlID.listAddInfo(nlID.ID2List(data.index,neuronidRange=[7,10]))
# nL_VIS_p = [];     nL_VIS_h = []
# for neuron in nL_VIS_all:
#     # if layer_ in neuron['region']:
#     if regionNameColor1[0]+'p' in neuron['region'] and neuron['region'][4].isdigit():
#         nL_VIS_p.append(neuron)
#     else:
#         nL_VIS_h.append(neuron)

f = '../resource/AUD_2_TH_20230709/keepMainBranch/'+'axon_Length_rm001mm_ipsi.csv'
data = pd.read_csv(f,index_col=1)
nL_AUD_all = nlID.listAddInfo(nlID.ID2List(data.index,neuronidRange=[7,10]))
# nL_AUD_p = [];     nL_AUD_h = []
# for neuron in nL_AUD_all:
#     # if layer_ in neuron['region']:
#     if regionNameColor2[0]+'p' in neuron['region'] and neuron['region'][4].isdigit():
#         nL_AUD_p.append(neuron)
#     else:
#         nL_AUD_h.append(neuron)

nL_SS = nL_SS_all
nL_VIS = nL_VIS_all
nL_AUD = nL_AUD_all
neuronList=nL_SS+nL_VIS+nL_AUD
pa = copy.deepcopy(pa_0)
# pa.getTargetRegion(neuronList=neuronList, st_level=8,root='TH',higherLevel=True)
pa.getTargetRegion(neuronList=neuronList, st_level=9,root='TH',higherLevel=True)
# pa.getParentbr(subbrUnique_=pa.parentbrUnique)

df__ = pa.getTargetProperty(neuronList=neuronList, prop_=prop_)  

# In[11-1]
thres_ = 0 # in mm

SS_ = df__.iloc[:,0:len(nL_SS_all)]
SS_ = SS_.iloc[:int(df__.shape[0]/2),:] # get ipsi
SS_raw = copy.deepcopy(SS_)
SS_=(np.log2(SS_/1000+1))
SS_mean = SS_.mean(axis=1)
SS_sem = SS_.std(axis=1)/math.sqrt(np.size(SS_,1))

VIS_ = df__.iloc[:,len(nL_SS_all):len(nL_SS_all)+len(nL_VIS_all)]
VIS_ = VIS_.iloc[:int(df__.shape[0]/2),:] # get ipsi
VIS_raw = copy.deepcopy(VIS_)
VIS_=(np.log2(VIS_/1000+1))
VIS_mean = VIS_.mean(axis=1)
VIS_sem = VIS_.std(axis=1)/math.sqrt(np.size(VIS_,1))

AUD_ = df__.iloc[:,len(nL_SS_all)+len(nL_VIS_all):len(nL_SS_all)+len(nL_VIS_all)+len(nL_AUD_all)]
AUD_ = AUD_.iloc[:int(df__.shape[0]/2),:] # get ipsi
AUD_raw = copy.deepcopy(AUD_)
AUD_=(np.log2(AUD_/1000+1))
AUD_mean = AUD_.mean(axis=1)
AUD_sem = AUD_.std(axis=1)/math.sqrt(np.size(AUD_,1))

sum_df = SS_mean + VIS_mean + AUD_mean
SS_mean = SS_mean[sum_df>np.log2(thres_+1)]
SS_sem = SS_sem[sum_df>np.log2(thres_+1)]
VIS_mean = VIS_mean[sum_df>np.log2(thres_+1)]
VIS_sem = VIS_sem[sum_df>np.log2(thres_+1)]
AUD_mean = AUD_mean[sum_df>np.log2(thres_+1)]
AUD_sem = AUD_sem[sum_df>np.log2(thres_+1)]

sub__ = []
for i in SS_mean.index:
    sub__.append(i[:-5])
pa.getParentbr(subbrUnique_=sub__)

# In[11-2]
# figsize = (1, 4.3)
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
plt.xlim(0,3.5)
plt.xlabel('Axon length (log2(mm))')
plt.legend()

plt.errorbar(y=ytick,x=np.asanyarray(SS_mean),xerr=np.asanyarray(SS_sem),
             fmt='+',ms=0,ecolor=regionNameColor0[1],color=regionNameColor0[1],elinewidth=1,capsize=2,capthick=1)
plt.errorbar(y=ytick+bar_width,x=np.asanyarray(VIS_mean),xerr=np.asanyarray(VIS_sem),
             fmt='+',ms=0,ecolor=regionNameColor1[1],color=regionNameColor1[1],elinewidth=1,capsize=2,capthick=1)
plt.errorbar(y=ytick+2*bar_width,x=np.asanyarray(AUD_mean),xerr=np.asanyarray(AUD_sem),
             fmt='+',ms=0,ecolor=regionNameColor2[1],color=regionNameColor2[1],elinewidth=1,capsize=2,capthick=1)
plt.savefig(dirName+'barGraph_axonLength_SS_VIS_AUD_{}.pdf'.format(layer_),format='pdf')

# In[11-3] one way ANOVA
# SS_raw_ = SS_raw[sum_df>np.log2(thres_+1)]
# VIS_raw_ = VIS_raw[sum_df>np.log2(thres_+1)]
# AUD_raw_ = AUD_raw[sum_df>np.log2(thres_+1)]
p_anova = [];       p_AUD_SS = [];      p_AUD_VIS = [];     p_SS_VIS = []
# for regi_ in pa.subbrUnique_:
for regi_ in SS_mean.index:
    data0 = pd.DataFrame()
    data0['weight'] = SS_raw_[regi_]
    data0['group'] = regionNameColor0[0]
    data1 = pd.DataFrame()
    data1['weight'] = VIS_raw_[regi_]
    data1['group'] = regionNameColor1[0]
    data2 = pd.DataFrame()
    data2['weight'] = AUD_raw_[regi_]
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

res.to_csv(dirName+'barGraph_axonLength_SS_VIS_AUD_{}_pValue.csv'.format(layer_),sep=',',index=True,header=True)

# res = pd.read_csv(dirName+'barGraph_axonLength_SS_VIS_AUD_5_pValue.csv')

# In[12] pearoson correlation
# regionNameColor = regionNameColor0
# SS_raw_ = SS_raw[sum_df>np.log2(thres_+1)]
# SS_raw_ = SS_raw_.set_index(pd.Index(sub__))
# df_0 = SS_raw_.T
# cutTree = 1.6

# regionNameColor = regionNameColor1
# VIS_raw_ = VIS_raw[sum_df>np.log2(thres_+1)]
# VIS_raw_ = VIS_raw_.set_index(pd.Index(sub__))
# df_0 = VIS_raw_.T
# cutTree = 1.9

# regionNameColor = regionNameColor2
# AUD_raw_ = AUD_raw[sum_df>np.log2(thres_+1)]
# AUD_raw_ = AUD_raw_.set_index(pd.Index(sub__))
# df_0 = AUD_raw_.T
# cutTree = 1.9

regionNameColor = ['SS_VIS_AUD']
df_0 = df__.iloc[:int(df__.shape[0]/2),:][sum_df>np.log2(thres_+1)]
df_0 = df_0.set_index(pd.Index(sub__)).T
cutTree = 1.9

# df_0=(np.log2(df_0/1000+1))
corr_ = df_0.corr(method="pearson")

# In[12-4-1]
def regionPick(nL_,layer_='p',position_=2):
    lab_ = []
    for n in nL_:
        if layer_.isdigit():
            if layer_ in n['region']:
                lab_.append(True)
            else:
                lab_.append(False)
        else:
            if n['region'][position_] == layer_ and \
                (n['region'][position_+1].isdigit() or n['region'][position_+1]=='-'):
                lab_.append(True)
            else:
                lab_.append(False)
    return lab_

layer_ = 'all'

# regiSequency = ['POL','PoT','MG','PIL','SGN','LGd','LGv','LD','LP','RT','VP','PO'] # st_level=8
regiSequency = ['POL','PoT','MGd','MGv','PIL','SGN','MGm','LGd-co','LGv','LD','LP','RT','VPL','PO','VPM'] # st_level=9
df_1 = df_0[regiSequency]
df_1_SS = df_1.iloc[0:len(nL_SS_all),:]
df_1_VIS = df_1.iloc[len(nL_SS_all):len(nL_SS_all)+len(nL_VIS_all),:]
df_1_AUD = df_1.iloc[len(nL_SS_all)+len(nL_VIS_all):len(nL_SS_all)+len(nL_VIS_all)+len(nL_AUD_all),:]
SS_ = df_1_SS.loc[~(df_1_SS==0).all(axis=1), :]
VIS_ = df_1_VIS.loc[~(df_1_VIS==0).all(axis=1), :]
AUD_ = df_1_AUD.loc[~(df_1_AUD==0).all(axis=1), :]

id_ = SS_.index
# nL_SS_ = nlID.listAddInfo( nlID.ID2List(id_,neuronidRange=[7,10]) )
# # SS_raw_ = SS_[regionPick(nL_SS_,layer_=layer_,position_=2)] # for 5, 6, p
# SS_raw_ = SS_[~np.array(regionPick(nL_SS_,layer_='p',position_=2))] # for h
SS_raw_ = SS_ # for all
id_ = VIS_.index
# nL_VIS_ = nlID.listAddInfo( nlID.ID2List(id_,neuronidRange=[7,10]) )
# # VIS_raw_ = VIS_[regionPick(nL_VIS_,layer_=layer_,position_=3)]
# VIS_raw_ = VIS_[~np.array(regionPick(nL_VIS_,layer_='p',position_=3))]
VIS_raw_ = VIS_ # for all
id_ = AUD_.index
# nL_AUD_ = nlID.listAddInfo( nlID.ID2List(id_,neuronidRange=[7,10]) )
# # AUD_raw_ = AUD_[regionPick(nL_AUD_,layer_=layer_,position_=3)]
# AUD_raw_ = AUD_[~np.array(regionPick(nL_AUD_,layer_='p',position_=3))]
AUD_raw_ = AUD_ # for all

SS_ = (np.log2(SS_raw_/1000+1))
VIS_ = (np.log2(VIS_raw_/1000+1))
AUD_ = (np.log2(AUD_raw_/1000+1))
SS_mean = ( SS_.mean(axis=0) )
SS_sem = ( SS_.std(axis=0)/math.sqrt(len(SS_)) )
VIS_mean = ( VIS_.mean(axis=0) )
VIS_sem = ( VIS_.std(axis=0)/math.sqrt(len(VIS_)) )
AUD_mean = ( AUD_.mean(axis=0) )
AUD_sem = ( AUD_.std(axis=0)/math.sqrt(len(AUD_)) )

sum_mean = SS_mean + VIS_mean + AUD_mean
SS_mean[sum_mean<np.log2(thres_+1)] = 0
SS_sem[sum_mean<np.log2(thres_+1)] = 0
VIS_mean[sum_mean<np.log2(thres_+1)] = 0
VIS_sem[sum_mean<np.log2(thres_+1)] = 0
AUD_mean[sum_mean<np.log2(thres_+1)] = 0
AUD_sem[sum_mean<np.log2(thres_+1)] = 0

with open((dirName+('axonLength_SS_VIS_AUD_{}.pkl').format(layer_)), 'wb') as result_file:
    pickle.dump((SS_raw_,VIS_raw_,AUD_raw_), result_file) 
# go to # In[11-2]
# In[15] 5 vs 6  or  p vs h
thres_ = 0 # in mm
with open('../resource/SS_VIS_AUD_2_TH_20230708_1124/axonLength_SS_VIS_AUD_p.pkl', 'rb') as result_file:
    SS_raw_,VIS_raw_,AUD_raw_ = pickle.load(result_file) 
SS_ = (np.log2(SS_raw_/1000+1))
VIS_ = (np.log2(VIS_raw_/1000+1))
AUD_ = (np.log2(AUD_raw_/1000+1))
SS_mean = ( SS_.mean(axis=0) )
SS_sem = ( SS_.std(axis=0)/math.sqrt(len(SS_)) )
VIS_mean = ( VIS_.mean(axis=0) )
VIS_sem = ( VIS_.std(axis=0)/math.sqrt(len(VIS_)) )
AUD_mean = ( AUD_.mean(axis=0) )
AUD_sem = ( AUD_.std(axis=0)/math.sqrt(len(AUD_)) )

sum_mean = SS_mean + VIS_mean + AUD_mean
SS_mean[sum_mean<np.log2(thres_+1)] = 0
SS_sem[sum_mean<np.log2(thres_+1)] = 0
VIS_mean[sum_mean<np.log2(thres_+1)] = 0
VIS_sem[sum_mean<np.log2(thres_+1)] = 0
AUD_mean[sum_mean<np.log2(thres_+1)] = 0
AUD_sem[sum_mean<np.log2(thres_+1)] = 0

AA_ = [SS_raw_,VIS_raw_,AUD_raw_]
AA_mean = [SS_mean,VIS_mean,AUD_mean]
AA_sem = [SS_sem,VIS_sem,AUD_sem]

with open('../resource/SS_VIS_AUD_2_TH_20230708_1124/axonLength_SS_VIS_AUD_h.pkl', 'rb') as result_file:
    SS_raw_,VIS_raw_,AUD_raw_ = pickle.load(result_file) 
SS_ = (np.log2(SS_raw_/1000+1))
VIS_ = (np.log2(VIS_raw_/1000+1))
AUD_ = (np.log2(AUD_raw_/1000+1))
SS_mean = ( SS_.mean(axis=0) )
SS_sem = ( SS_.std(axis=0)/math.sqrt(len(SS_)) )
VIS_mean = ( VIS_.mean(axis=0) )
VIS_sem = ( VIS_.std(axis=0)/math.sqrt(len(VIS_)) )
AUD_mean = ( AUD_.mean(axis=0) )
AUD_sem = ( AUD_.std(axis=0)/math.sqrt(len(AUD_)) )

sum_mean = SS_mean + VIS_mean + AUD_mean
SS_mean[sum_mean<np.log2(thres_+1)] = 0
SS_sem[sum_mean<np.log2(thres_+1)] = 0
VIS_mean[sum_mean<np.log2(thres_+1)] = 0
VIS_sem[sum_mean<np.log2(thres_+1)] = 0
AUD_mean[sum_mean<np.log2(thres_+1)] = 0
AUD_sem[sum_mean<np.log2(thres_+1)] = 0

BB_ = [SS_raw_,VIS_raw_,AUD_raw_]
BB_mean = [SS_mean,VIS_mean,AUD_mean]
BB_sem = [SS_sem,VIS_sem,AUD_sem]
regionNameColor_all = [regionNameColor0, regionNameColor1, regionNameColor2]

for ii in range(3):
    figsize = (1, 5)
    yLabel = AA_mean[ii].index
    fig1 = plt.figure(figsize=figsize)
    ax1 = fig1.add_subplot(1, 1, 1)  
    bar_width = 0.4
    ytick=np.asarray(range(len(yLabel)))
    ax1.barh(y=ytick,width=np.asanyarray(AA_mean[ii]),height=bar_width,label='Primary',color=regionNameColor_all[ii][1])
    ax1.barh(y=ytick+bar_width,width=np.asanyarray(BB_mean[ii]),height=bar_width,label='Higher',color=np.asarray(regionNameColor_all[ii][1])-0.5)
    
    plt.errorbar(y=ytick,x=np.asanyarray(AA_mean[ii]),xerr=np.asanyarray(AA_sem[ii]),
                 fmt='+',ms=0,ecolor=regionNameColor_all[ii][1],color=regionNameColor_all[ii][1],elinewidth=1,capsize=2,capthick=1)
    plt.errorbar(y=ytick+bar_width,x=np.asanyarray(BB_mean[ii]),xerr=np.asanyarray(BB_sem[ii]),
                 fmt='+',ms=0,ecolor=np.asarray(regionNameColor_all[ii][1])-0.5,color=np.asarray(regionNameColor_all[ii][1])-0.5,elinewidth=1,capsize=2,capthick=1)
    ax1.invert_yaxis()
    plt.yticks(ytick+bar_width/2, yLabel)
    plt.xlim(0,3.5)
    plt.xlabel('Axon length (log2(mm))')
    plt.legend()
    
    plt.savefig(dirName+'barGraph_axonLength_{}_PvsH.pdf'.format(regionNameColor_all[ii][0]),format='pdf')

    # # In[15-1] one way ANOVA
    p_anova = [];       p_5_6 = []
    # for regi_ in pa.subbrUnique_:
    for regi_ in SS_mean.index:
        data0 = pd.DataFrame()
        data0['weight'] = AA_[ii][regi_]
        data0['group'] = 'Layer 5'
        data1 = pd.DataFrame()
        data1['weight'] = BB_[ii][regi_]
        data1['group'] = 'Layer 6'
        data = pd.concat([data0,data1],axis=0)
        model = ols('weight ~ C(group)', data=data).fit()
        anova_results = sm.stats.anova_lm(model, typ=2)
        mc = multicomp.MultiComparison(data['weight'],data['group'])
        tukeyhsd_results = mc.tukeyhsd()
        # print(anova_results)
        # print(tukeyhsd_results)
        p_anova.append(anova_results.iloc[0,-1])
        p_5_6.append(tukeyhsd_results.pvalues[0])
    
    res = pd.DataFrame()
    res['p_ANOVA'] = p_anova
    res['p_5_6'] = p_5_6
    # res = res.set_index(pd.Index(pa.subbrUnique_))
    res = res.set_index(AA_mean[ii].index)
    
    res.to_csv(dirName+'barGraph_axonLength_{}_PvsH_pValue.csv'.format(regionNameColor_all[ii][0]),sep=',',index=True,header=True)

# res = pd.read_csv(dirName+'barGraph_axonLength_SS_5vs6_pValue.csv')
# In[14-1] RT analysis
dirName = dirName+'RT_analysis/'
# dirName = '../resource/'+regionNameColor_s[0]+'_2_'+regionNameColor_t[0]+'_20230708/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
    
parentBr = []
for br_ in regiSequency:
    parentBr_ = [br_]
    while pa.br.getRegion(parentBr_[0]).st_level > 6:
        parentBr_ = pa.getParentbr(parentBr_)
    parentBr.append(parentBr_[0])

# In[14-2]
DORsm_num_ = [];    DORpm_num_ = [];    RTsm_num_ = [];    RTpm_num_ = [];    
DORsm_rate = [];    DORpm_rate = [];    nL_noRT = [];    nL_RT = []
for AA in [SS_, VIS_, AUD_]:
    AA_ = copy.deepcopy(AA)
    AA_T = AA_.T
    AA_T['Parent'] = parentBr
    AA_T['Parent']['RT'] = 'RT'
    nL_noRT_ = [];  nL_RT_ = []
    DORsm_num = 0;  DORpm_num = 0;  RT_sm_num = 0;  RT_pm_num = 0;
    for n in AA_.index[:]:
        a_ = pd.DataFrame(AA_T[n]).set_index(AA_T['Parent'])
        ii = 0;    DORsm_ = 0;    DORpm_ = 0;    RT_ = 0
        for len_ in list(a_[n]):
            if len_ > 0:
                if 'DORsm' in a_.index[ii]:
                    DORsm_ += 1
                if 'DORpm' in a_.index[ii]:
                    DORpm_ += 1
                if 'RT' in a_.index[ii]:
                    RT_ += 1
            ii += 1
        if DORsm_ > 0:
            DORsm_num += 1
            if RT_ > 0:
                RT_sm_num += 1
                nL_RT_.append(n)
            else:
                nL_noRT_.append(n)
            
        if DORpm_ > 0:
            DORpm_num += 1        
            if RT_ > 0:
                RT_pm_num += 1
                nL_RT_.append(n)
            else:
                nL_noRT_.append(n)
    nL_RT_ = nlID.ID2List(set(nL_RT_),neuronidRange=[7,10])
    nL_noRT_ = nlID.ID2List(set(nL_noRT_),neuronidRange=[7,10])
    nL_RT.append(nL_RT_)
    nL_noRT.append(nL_noRT_)
    DORsm_rate.append(RT_sm_num/DORsm_num)
    DORpm_rate.append(RT_pm_num/DORpm_num)
    DORsm_num_.append(DORsm_num)
    DORpm_num_.append(DORpm_num)
    RTsm_num_.append(RT_sm_num)
    RTpm_num_.append(RT_pm_num)


with open((dirName+('RTnum_SS_VIS_AUD_{}.pkl').format(layer_)), 'wb') as result_file:
    pickle.dump((DORsm_rate,DORpm_rate,DORsm_num_,DORpm_num_,RTsm_num_,RTpm_num_,nL_noRT,nL_RT), result_file) 

# In[14-3]
figsize = (2, 2)
xLabel = ['DORsm', 'DORpm']
fig1 = plt.figure(figsize=figsize)
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.3
xtick=np.asarray(range(len(xLabel)))
ax1.bar(x=xtick,width=bar_width,height=np.asanyarray([DORsm_rate[0]*100,DORpm_rate[0]*100]),label=regionNameColor0[0],color=regionNameColor0[1])
ax1.bar(x=xtick+bar_width,width=bar_width,height=np.asanyarray([DORsm_rate[1]*100,DORpm_rate[1]*100]),label=regionNameColor1[0],color=regionNameColor1[1])
ax1.bar(x=xtick+2*bar_width,width=bar_width,height=np.asanyarray([DORsm_rate[2]*100,DORpm_rate[2]*100]),label=regionNameColor2[0],color=regionNameColor2[1])
# ax1.invert_yaxis()
plt.xticks(xtick+bar_width, xLabel)
plt.ylim(0,100)
plt.ylabel('Percentage of RT\nprojecting neuron (%)')
plt.legend()

plt.savefig(dirName+'barGraph_RT_percentage_SS_VIS_AUD_{}.pdf'.format(layer_),format='pdf')

# In[14-4]
with open((dirName+'RTnum_SS_VIS_AUD_5.pkl'), 'rb') as result_file:
    DORsm_rate,DORpm_rate,DORsm_num_,DORpm_num_,RTsm_num_,RTpm_num_,nL_noRT5,nL_RT5 = pickle.load(result_file)
SS_rate_5 = [DORsm_rate[0],DORpm_rate[0]]
SS_num_5 = [DORsm_num_[0],DORpm_num_[0]]
SS_RTnum_5 = [RTsm_num_[0],RTpm_num_[0]]
VIS_rate_5 = [DORsm_rate[1],DORpm_rate[1]]
VIS_num_5 = [DORsm_num_[1],DORpm_num_[1]]
VIS_RTnum_5 = [RTsm_num_[1],RTpm_num_[1]]
AUD_rate_5 = [DORsm_rate[2],DORpm_rate[2]]
AUD_num_5 = [DORsm_num_[2],DORpm_num_[2]]
AUD_RTnum_5 = [RTsm_num_[2],RTpm_num_[2]]
with open((dirName+'RTnum_SS_VIS_AUD_6.pkl'), 'rb') as result_file:
    DORsm_rate,DORpm_rate,DORsm_num_,DORpm_num_,RTsm_num_,RTpm_num_,nL_noRT6,nL_RT6 = pickle.load(result_file)
SS_rate_6 = [DORsm_rate[0],DORpm_rate[0]]
SS_num_6 = [DORsm_num_[0],DORpm_num_[0]]
SS_RTnum_6 = [RTsm_num_[0],RTpm_num_[0]]
VIS_rate_6 = [DORsm_rate[1],DORpm_rate[1]]
VIS_num_6 = [DORsm_num_[1],DORpm_num_[1]]
VIS_RTnum_6 = [RTsm_num_[1],RTpm_num_[1]]
AUD_rate_6 = [DORsm_rate[2],DORpm_rate[2]]
AUD_num_6 = [DORsm_num_[2],DORpm_num_[2]]
AUD_RTnum_6 = [RTsm_num_[2],RTpm_num_[2]]

# In[14-5]
figsize = (2, 2)
xLabel = ['DORsm', 'DORpm']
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
    ax1.bar(x=xtick,width=bar_width,height=np.asanyarray(rate_5)*100,label='Layer 5',color=regionNameColor_[1])
    ax1.bar(x=xtick+bar_width,width=bar_width,height=np.asanyarray(rate_6)*100,label='Layer 6',
            color=np.asarray(regionNameColor_[1])-0.5)
    _,pDORsm = scipy.stats.fisher_exact([ [RTnum_5[0],num_5[0]-RTnum_5[0]], [RTnum_6[0],num_6[0]-RTnum_6[0]] ])
    _,pDORpm = scipy.stats.fisher_exact([ [RTnum_5[1],num_5[1]-RTnum_5[1]], [RTnum_6[1],num_6[1]-RTnum_6[1]] ])
    # ax1.invert_yaxis()
    plt.xticks(xtick+bar_width/2, xLabel)
    plt.ylim(0,110)
    plt.ylabel('Percentage of RT\nprojecting neuron (%)')
    plt.legend()
    plt.title('p = {:.3f} {:.3f} (Fisher exact test)'.format(pDORsm,pDORpm))
    
    plt.savefig(dirName+'barGraph_RT_percentage_5vs6_of_{}.pdf'.format(regionNameColor_[0]),format='pdf')

# In[14-6]
neuronvis = nv.neuronVis((800,600))
for ii in range(3):
    regionNameColor_ = regionNameColor_all[ii]
    # nL__ = nL_noRT5[ii]
    nL__ = nL_RT5[ii]
    # sampleid = '212258'; neuronid = '041.swc'
    # neuronvis.addNeuronByID(sampleid,neuronid,color=[(1,0,1)],dendriteHide=True)
    neuronvis.addNeuronByList(nL__,color=regionNameColor_[1],somaColor=np.asarray(regionNameColor_[1])-0.5,
                              mirrorToRight=True,dendriteHide=True)
    neuronvis.addRegion('TH',[(0,0,0)])
    neuronvis.addRegion('RT',[(0.5,0,0)])
    neuronvis.addRegion(regionNameColor_[0],regionNameColor_[1])
    neuronvis.render.setLineWidth(2)
    neuronvis.render.setBackgroundColor([1,1,1])
    # re.save3View(dirName, 'noRT_{}_5'.format(regionNameColor_[0]),dist=20000,neuronvis=neuronvis)
    re.save3View(dirName, 'RT_{}_5'.format(regionNameColor_[0]),dist=20000,neuronvis=neuronvis)
    # neuronvis.render.run()
    # neuronvis.render.savepng((dirName+'noRT_{}.png').format(regionNameColor_[0]))
    neuronvis.clear(root=False,neurons=True,regions=True)
neuronvis.render.closeWindow()

# In[14-7]
dirName1 = dirName+'RT_VIS_5/'
# dirName = '../resource/'+regionNameColor_s[0]+'_2_'+regionNameColor_t[0]+'_20230708/'
if not os.path.exists(dirName1):
    os.mkdir(dirName1)
    
re.setRegion('RT')
re.getRegionMask()
# In[14-8]
neuronvis = nv.neuronVis((800,600))
for ii in range(3)[1:2]:
    regionNameColor_ = regionNameColor_all[ii]
    # nL__ = nL_noRT5[ii]
    nL__ = nL_RT5[ii]
    jj = 26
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
        neuronvis.addRegion('RT',[(1,1,0)])
        # neuronvis.addRegion(regionNameColor_[0],regionNameColor_[1])
        neuronvis.render.setLineWidth(2)
        neuronvis.render.setBackgroundColor([1,1,1])
        # re.save3View(dirName, 'noRT_{}_5_{}_{}'.format(regionNameColor_[0],nL__[0]['sampleid'],nL__[0]['name']),
        #              dist=20000,neuronvis=neuronvis)
        # re.save3View(dirName, 'RT_{}_5_{}_{}'.format(regionNameColor_[0],nL__[0]['sampleid'],nL__[0]['name']),
        #              dist=20000,neuronvis=neuronvis)
        neuronvis.render.run()
        neuronvis.render.savepng((dirName1+'manual_RT_{}_5_{}_{}.png').format(regionNameColor_[0],n__['sampleid'],n__['name']))
        neuronvis.clear(root=False,neurons=True,regions=True)
        jj += 1
neuronvis.render.closeWindow()



# In[12-1] cluster
# cutTree = 2.5
dfT = corr_
dfT = dfT.reset_index(drop = True)
Z = hierarchy.linkage(dfT,  method='ward',
                      metric='euclidean', optimal_ordering=False)
fig = plt.figure(figsize=(3.5, 1.5), dpi=300)
ax = fig.add_subplot(1, 1, 1) 
ax.set_ylabel("Distance") 
color_list = ['r','g','b','c','m','y','chocolate','gold','lawngreen','dodgerblue','blueviolet','hotpink','gray']
hierarchy.set_link_color_palette(color_list)
dn = hierarchy.dendrogram(Z, labels=['']*(Z.shape[0]+1),color_threshold=cutTree,
                          above_threshold_color='k')
fig.savefig((dirName+regionNameColor[0]+'_dendrogram_{:0>3d}cells.pdf'.format(df_0.shape[0])),format='pdf')

# In[12-2]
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
    cluster.append(color_list_dic.get(i)+1) 

# # In[5-2]
# temp = max(score)
# maxScoreInd = score.index(temp)
# print(Z[maxScoreInd+1,2])
# cluster = hierarchy.cut_tree(Z, height=Z[maxScoreInd+1,2]) # automatic
# cluster = hierarchy.cut_tree(Z, height=cutTree) # Customized, height=6.5 for SS, height=8 for VIS

dfT['Module'] = cluster
clusterTag = sorted(np.unique(cluster))
print(clusterTag)
cluster_ = dfT.pop("Module")
dfT = dfT.set_index(pd.Index(sub__))

# # In[5-3]
cmap= sns.light_palette([0,0,1],reverse=True,n_colors=50)
# cmap2=sns.dark_palette('white',reverse=False,n_colors=25)
# cmap3=sns.dark_palette('white',reverse=True,n_colors=25)
cmap4=sns.light_palette([1,0,0],reverse=False,n_colors=50)
# cmap.extend(cmap2)
# cmap.extend(cmap3)
cmap.extend(cmap4)

# c_cent = (len(clusterTag)+3)//2
# cc = sns.diverging_palette(10,100, s=80, l=30, n=len(clusterTag)+3)
# cc.remove(cc[c_cent]);  cc.remove(cc[c_cent-1]);  cc.remove(cc[c_cent-1])
# c_cent = (len(clusterTag)*2+3)//2
# cc = sns.diverging_palette(10,100, s=80, l=30, n=len(clusterTag)*2+3)
# cc.remove(cc[c_cent]);  cc.remove(cc[c_cent-1]);  cc.remove(cc[c_cent-1])
# cc = cc[0::2]
# lut2 = dict(zip(cluster_.unique(),cc))
# c_cluster = cluster_.map(lut2)
# lut2 = dict(zip(sorted(cluster_.unique()),color_list))
# c_cluster = cluster_.map(lut2)
g = sns.clustermap(dfT, fmt="d", metric='euclidean', method='ward', cmap=cmap,
                   xticklabels=True, yticklabels=True, row_cluster=True, 
                   vmin=-1,vmax=1)

# species = pd.Series(data = c_cluster)
# lut = dict(sorted(zip(pd.Series(cluster_).unique(), species.unique())))
# handles = [Patch(facecolor=lut[Key]) for Key in lut]
# plt.legend(handles, lut, title='Module',
#             bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
fig = g.fig
fig.savefig(dirName+regionNameColor[0]+'_clusterHeatmap_clusterLegend.pdf',format='pdf')

# In[12-3] quantify cell number
clusterSorted = cluster_.sort_values()
clusterSortedDf=pd.DataFrame(clusterSorted)
clusterSortedDf.reset_index(inplace=True)
regiNum = []
jj = 0
for tag in clusterTag:
    print('Module:',tag)
    clusterNeuronList =[]
    for ii in range(jj,len(clusterSorted)):
        # print(ii)
        if clusterSortedDf['Module'][ii] == tag:
            print(ii)
            clusterNeuronList.append(sub__[clusterSortedDf['index'][ii]])
            jj = ii
            if ii == len(clusterSorted)-1:
                with open((dirName+regionNameColor[0]+'_regionList_cluster_{:0>3d}_{:0>3d}regions.json').\
                          format(tag,len(clusterNeuronList)), 'w') as result_file:
                    json.dump(clusterNeuronList, result_file) 
                regiNum.append(len(clusterNeuronList))
        else:
            with open((dirName+regionNameColor[0]+'_regionList_cluster_{:0>3d}_{:0>3d}regions.json').\
                      format(tag,len(clusterNeuronList)), 'w') as result_file:
                json.dump(clusterNeuronList, result_file)
            regiNum.append(len(clusterNeuronList))
            jj += 1
            break
# In[12-4] 
# clusterTag = [1,2,3,4] #_____________________________________________________
# regiNum = [2,5,4,4] #_____________________________________________________
# def regionPick(layer_):
#     lab_ = []
#     for n in nL_:
#         if layer_ in n['region']:
#             lab_.append(True)
#         else:
#             lab_.append(False)
#     return lab_

def regionPick(position_,layer_='p'):
    lab_ = []
    for n in nL_:
        if n['region'][position_] == layer_ and \
            (n['region'][position_+1].isdigit() or n['region'][position_+1]=='-'):
            lab_.append(True)
        else:
            lab_.append(False)
    return lab_


layer_ = 'h'
SS_num = [];    SS_mean = [];   SS_sem = [];   SS_all = []
VIS_num = [];    VIS_mean = [];   VIS_sem = [];   VIS_all = []
AUD_num = [];    AUD_mean = [];   AUD_sem = [];   AUD_all = []
for tag in clusterTag:
    with open(('../resource/SS_VIS_AUD_2_TH_20230708_0716_0804/SS_VIS_AUD_regionList_cluster_{:0>3d}_{:0>3d}regions.json').format(tag,regiNum[tag-1]), 'r') as result_file:
        regiList_ = json.load(result_file)
    df_module = df_0[regiList_]
    df_module_SS = df_module.iloc[0:len(nL_SS_all),:]
    df_module_VIS = df_module.iloc[len(nL_SS_all):len(nL_SS_all)+len(nL_VIS_all),:]
    df_module_AUD = df_module.iloc[len(nL_SS_all)+len(nL_VIS_all):len(nL_SS_all)+len(nL_VIS_all)+len(nL_AUD_all),:]
    SS_ = df_module_SS.loc[~(df_module_SS==0).all(axis=1), :].sum(axis=1)
    VIS_ = df_module_VIS.loc[~(df_module_VIS==0).all(axis=1), :].sum(axis=1)
    AUD_ = df_module_AUD.loc[~(df_module_AUD==0).all(axis=1), :].sum(axis=1)
    
    id_ = SS_.index
    nL_ = nlID.listAddRegion( nlID.ID2List(id_,neuronidRange=[7,10]) )
    # SS_ = SS_[regionPick(2,layer_)]
    SS_ = SS_[~np.array(regionPick(2))]
    id_ = VIS_.index
    nL_ = nlID.listAddRegion( nlID.ID2List(id_,neuronidRange=[7,10]) )
    # VIS_ = VIS_[regionPick(3,layer_)]
    VIS_ = VIS_[~np.array(regionPick(3))]
    id_ = AUD_.index
    nL_ = nlID.listAddRegion( nlID.ID2List(id_,neuronidRange=[7,10]) )
    # AUD_ = AUD_[regionPick(3,layer_)]
    AUD_ = AUD_[~np.array(regionPick(3))]
    
    SS_all.append(SS_)
    VIS_all.append(VIS_)
    AUD_all.append(AUD_)
    SS_ = (np.log2(SS_/1000+1))
    VIS_ = (np.log2(VIS_/1000+1))
    AUD_ = (np.log2(AUD_/1000+1))
    SS_num.append( len(SS_) )
    SS_mean.append( SS_.mean(axis=0) )
    SS_sem.append( SS_.std(axis=0)/math.sqrt(len(SS_)) )
    VIS_num.append( len(VIS_) )
    VIS_mean.append( VIS_.mean(axis=0) )
    VIS_sem.append( VIS_.std(axis=0)/math.sqrt(len(VIS_)) )
    AUD_num.append( len(AUD_) )
    AUD_mean.append( AUD_.mean(axis=0) )
    AUD_sem.append( AUD_.std(axis=0)/math.sqrt(len(AUD_)) )

# In[12-5]
figsize = (1, 3)
yLabel = ['Module_'+str(tag) for tag in clusterTag]
fig1 = plt.figure(figsize=figsize)
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.3
ytick=np.asarray(range(len(yLabel)))
ax1.barh(y=ytick,width=np.asanyarray(SS_mean),height=bar_width,label=regionNameColor0[0],color=regionNameColor0[1])
ax1.barh(y=ytick+bar_width,width=np.asanyarray(VIS_mean),height=bar_width,label=regionNameColor1[0],color=regionNameColor1[1])
ax1.barh(y=ytick+2*bar_width,width=np.asanyarray(AUD_mean),height=bar_width,label=regionNameColor2[0],color=regionNameColor2[1])
ax1.invert_yaxis()
plt.yticks(ytick+bar_width, yLabel)
plt.xlim(0,3.5)
plt.xlabel('Axon length (log2(mm))')
plt.legend()

plt.errorbar(y=ytick,x=np.asanyarray(SS_mean),xerr=np.asanyarray(SS_sem),
             fmt='+',ms=0,ecolor=regionNameColor0[1],color=regionNameColor0[1],elinewidth=1,capsize=2,capthick=1)
plt.errorbar(y=ytick+bar_width,x=np.asanyarray(VIS_mean),xerr=np.asanyarray(VIS_sem),
             fmt='+',ms=0,ecolor=regionNameColor1[1],color=regionNameColor1[1],elinewidth=1,capsize=2,capthick=1)
plt.errorbar(y=ytick+2*bar_width,x=np.asanyarray(AUD_mean),xerr=np.asanyarray(AUD_sem),
             fmt='+',ms=0,ecolor=regionNameColor2[1],color=regionNameColor2[1],elinewidth=1,capsize=2,capthick=1)
plt.savefig(dirName+'module_barGraph_axonLength_SS_VIS_AUD_{}.pdf'.format(layer_),format='pdf')

# In[12-6] one way ANOVA
p_anova = [];       p_AUD_SS = [];      p_AUD_VIS = [];     p_SS_VIS = []
for ii in range(len(clusterTag)):
    data0 = pd.DataFrame()
    data0['weight'] = SS_all[ii]
    data0['group'] = regionNameColor0[0]
    data1 = pd.DataFrame()
    data1['weight'] = VIS_all[ii]
    data1['group'] = regionNameColor1[0]
    data2 = pd.DataFrame()
    data2['weight'] = AUD_all[ii]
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
res = res.set_index(pd.Index(yLabel))

res.to_csv(dirName+'module_barGraph_axonLength__SS_VIS_AUD_{}_pValue.csv'.format(layer_),sep=',',index=True,header=True)


# # In[13] Neuron ID overlap rate
# regionNameColor = regionNameColor0
# pa = copy.deepcopy(pa_0)
# pa.setSourceRegion(regionNameColor[0],regionNameColor[1])
# id_ = []
# for r in tqdm(sub__):
#     pa.setTargetRegion(r)
#     id_.append(nlID.list2ID( pa.getNeuronList(prop_='project',side='ipsi',thresholdNum=0) ))

# with open(dirName+'neuronID_'+regionNameColor[0]+'.pkl','wb') as f:
#     pickle.dump([id_,sub__],f)
# # In[13-1] overlap rate
# overlapRate = np.zeros((len(id_),len(id_)))
# jj = 0
# for id_1 in id_:
#     ii = 0
#     for id_2 in id_:
#         overlapRate[jj,ii] = len(set(id_1).intersection(id_2))/len(set(id_1).union(id_2))
#         ii += 1
#     jj += 1

# data =pd.DataFrame(overlapRate)
# data = data.set_index(pd.Index(sub__))
# data = data.T.set_index(pd.Index(sub__))

# # In[13-2] cluster
# cutTree = 1.6
# dfT = data
# dfT = dfT.reset_index(drop = True)
# Z = hierarchy.linkage(dfT,  method='ward',
#                       metric='euclidean', optimal_ordering=False)
# fig = plt.figure(figsize=(3.5, 1.5), dpi=300)
# ax = fig.add_subplot(1, 1, 1) 
# ax.set_ylabel("Distance") 
# color_list = ['r','g','b','c','m','y','chocolate','gold','lawngreen','dodgerblue','blueviolet','hotpink','gray']
# hierarchy.set_link_color_palette(color_list)
# dn = hierarchy.dendrogram(Z, labels=['']*(Z.shape[0]+1),color_threshold=cutTree,
#                           above_threshold_color='k')
# fig.savefig((dirName+regionNameColor[0]+'_dendrogram_{:0>3d}cells_overlap.pdf'.format(df_0.shape[0])),format='pdf')

# # In[13-3]
# df_c = pd.DataFrame()
# df_c['leaves'] = dn['leaves']
# df_c['leaves_color_list'] = dn['leaves_color_list']
# df_c.index = np.asarray(dfT.index)[dn['leaves']]
# df_c = df_c.sort_values(by='leaves',ascending=True,axis = 0)

# color_list_dic = {}
# colormap = []
# ii = 0
# for c in color_list:
#     color_list_dic[c] = ii
#     colormap.append(matplotlib.colors.to_rgb(c))
#     ii += 1
    
# cluster = []
# for i in df_c['leaves_color_list']:
#     cluster.append(color_list_dic.get(i)) 

# # # In[5-2]
# # temp = max(score)
# # maxScoreInd = score.index(temp)
# # print(Z[maxScoreInd+1,2])
# # cluster = hierarchy.cut_tree(Z, height=Z[maxScoreInd+1,2]) # automatic
# # cluster = hierarchy.cut_tree(Z, height=cutTree) # Customized, height=6.5 for SS, height=8 for VIS
# dfT['Module'] = np.array(cluster)+1
# clusterTag = sorted(np.unique(cluster))
# print(clusterTag)
# cluster_ = dfT.pop("Module")
# dfT = dfT.set_index(pd.Index(sub__))

# # # In[5-3]
# # c_cent = (len(clusterTag)+3)//2
# # cc = sns.diverging_palette(10,100, s=80, l=30, n=len(clusterTag)+3)
# # cc.remove(cc[c_cent]);  cc.remove(cc[c_cent-1]);  cc.remove(cc[c_cent-1])
# # c_cent = (len(clusterTag)*2+3)//2
# # cc = sns.diverging_palette(10,100, s=80, l=30, n=len(clusterTag)*2+3)
# # cc.remove(cc[c_cent]);  cc.remove(cc[c_cent-1]);  cc.remove(cc[c_cent-1])
# # cc = cc[0::2]
# # lut2 = dict(zip(cluster_.unique(),cc))
# # c_cluster = cluster_.map(lut2)
# lut2 = dict(zip(sorted(cluster_.unique()),color_list))
# c_cluster = cluster_.map(lut2)
# g = sns.clustermap(dfT, fmt="d", metric='euclidean', method='ward', cmap='seismic',
#                    xticklabels=True, yticklabels=True, row_cluster=True, 
#                    row_colors=c_cluster,col_colors=c_cluster,vmin=-1,vmax=2)

# species = pd.Series(data = c_cluster)
# lut = dict(sorted(zip(pd.Series(cluster_).unique(), species.unique())))
# handles = [Patch(facecolor=lut[Key]) for Key in lut]
# plt.legend(handles, lut, title='Module',
#             bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
# fig = g.fig
# fig.savefig(dirName+regionNameColor[0]+'_clusterHeatmap_clusterLegend_overlap.pdf',format='pdf')




