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
import NeuronProcess
from scipy.stats import stats
import Flatmap
flatenPara = Flatmap.createSurfaceGraph()
from skimage import draw, io, filters
import RenderEdges
re = RenderEdges.RenderEdges()
import scipy


def centroid(points):
    centroid=np.array([0,0,0])
    for p in points:
        centroid[0]=centroid[0]+p[0]
        centroid[1]=centroid[1]+p[1]
        centroid[2]=centroid[2]+p[2]
    centroid=centroid/len(points)
    return centroid

def distance_point(p1,p2):
    return ((p1.x-p2.x)**2+(p1.y-p2.y)**2+(p1.z-p2.z)**2)**0.5

def distance_(p1,p2):
    return ((p1[0]-p2[0])**2+(p1[1]-p2[1])**2+(p1[2]-p2[2])**2)**0.5

layer = [120, 400, 570, 850, 1200] # in micron, SS results employing ../neuronVis/LayerThickness.py
layerName = ['L1','L2/3','L4','L5','L6']

prop_='terminal'
thresholdNum = 5

# In[0-0]
pa = copy.deepcopy(pa_0)
regionNameColor = ['SSp',[1,0.5,0]]
# In[0]
dirName = '../resource/2024_Ana_1/SSp_subRegion_2_MO_20250313/'
# dirName = '../resource/2024_Ana_1/SSs_subRegion_2_MO_20240611/'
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
if not subbrList:
    subbrList.append(regionNameColor[0])
# In[0-2]
regionNameColor_t = pa.setTargetRegion('MO',color = [0.5, 0.5, 0.5])
endP_all = []; somaP_all = []; neuronList_all = []
for regionName in subbrList:
    regionNameColor_s = pa.setSourceRegion(regionName, color = [1, 0, 1])

   # # In[0-3]
    neuronList = pa.getNeuronList(checkSwc=False,side='bilateral',prop_=prop_,thresholdNum=thresholdNum)
    neuronList_all.append(neuronList)

    ## In[1] 
    endP = pa.getEndPosition()
    endP_all.append(endP)
    somaP,_ = pa.getSomaPosition()
    somaP_all.append(somaP)

# In[7] flatmap
somaP_all_ = []
flattened_soma_all = []
endP_all_ = []
flattened_end_ipsi_all = []
flattened_end_contra_all = []
ii = 0
for regionName in subbrList:
    somaP = somaP_all[ii]
    endP = endP_all[ii]
    
    pa.p2d(somaP)
    positions = pa.pointOut20
    flattened_soma = []
    somaP_ = []
    flattened_end_ipsi = []
    flattened_end_contra = []
    endP_ = []
    jj = 0
    for p in positions:
        somaP_.append(somaP[jj].xyz)
        flattened_soma.append(Flatmap.map2Flatmap(flatenPara,np.array(p)*2,findNearest=True))
        
        pa.p2d(endP[jj])
        position = pa.pointOut20
        flattened_position=[]
        endP__ = []
        # endP_contra = [];   endP_ipsi = []
        flattened_end_ipsi_ = []
        flattened_end_contra_ = []
        kk = 0
        for p in position:
            endP__.append(endP[jj][kk].xyz)
            if endP[jj][kk].xyz[2] < 5700:
                # endP[jj][kk].xyz[2] = 11400 - endP[jj][kk].xyz[2]
                # endP_contra.append(endP[jj][kk].xyz)
                flattened_end_contra_.append(Flatmap.map2Flatmap(flatenPara,np.array(p)*2,findNearest=True))
            else:
                # endP_ipsi.append(endP[jj][kk].xyz)
                flattened_end_ipsi_.append(Flatmap.map2Flatmap(flatenPara,np.array(p)*2,findNearest=True))
            kk += 1
        endP_.append(endP__)
        flattened_end_ipsi.append(flattened_end_ipsi_)
        flattened_end_contra.append(flattened_end_contra_)
        jj += 1
    somaP_all_.append(somaP_)
    flattened_soma_all.append(flattened_soma)
    endP_all_.append(endP_)
    flattened_end_ipsi_all.append(flattened_end_ipsi)
    flattened_end_contra_all.append(flattened_end_contra)
    ii += 1

with open((dirName+'subSSp_2_MO_subbrList_neuronList_all_somaP_all_endP_all.pkl'), 'wb') as f:
    pickle.dump((subbrList,neuronList_all,somaP_all_,endP_all_,flattened_soma_all,flattened_end_ipsi_all,flattened_end_contra_all), f) 

# In[7-1]
with open(('../resource/2024_Ana_1/SSp_subRegion_2_MO_20241022/subSSp_2_MO_subbrList_neuronList_all_somaP_all_endP_all.pkl'), 'rb') as f:
    subbrList,neuronList_all,somaP_all_,endP_all_,flattened_soma_all,flattened_end_ipsi_all,flattened_end_contra_all = pickle.load(f) 

c_set = [[0.7, 0.7, 0], [1, 0, 1], [0, 1, 0], [1, 0, 0], [0, 0 ,1], [0, 1, 1], [0.5, 0.5, 0.5]]
# c_set = [[1,0.5,0]]

# # In[7-1-1]
# img0 = io.imread('../resource/flatmapedge2.png')
# size_ = [5,5]
    
# img1_ipsi_ = copy.deepcopy(img0)
# img1_ipsi_[:] = 255
# img1_contra_ = copy.deepcopy(img1_ipsi_)
# ii = 0
# for regionName in subbrList:
#     a = np.array(flattened_soma_all[ii]).astype(int)
#     jj = 0
#     for p1 in a:
#         img1_ipsi_[ p1[1]-size_[1]:p1[1]+size_[1]+1,p1[0]-size_[0]:p1[0]+size_[0]+1,: ] = 255*np.array(c_set[ii])
#         b = np.array(list(filter(None,flattened_end_ipsi_all[ii][jj]))).astype(int)
#         for p2 in b:
#             img1_ipsi_[ p2[1]-size_[1]:p2[1]+size_[1]+1,p2[0]-size_[0]:p2[0]+size_[0]+1,: ] = 255*np.array(c_set[ii])
        
#         c = np.array(list(filter(None,flattened_end_contra_all[ii][jj]))).astype(int)
#         for p3 in c:
#             img1_contra_[ p3[1]-size_[1]:p3[1]+size_[1]+1,p3[0]-size_[0]:p3[0]+size_[0]+1,: ] = 255*np.array(c_set[ii])
#         jj += 1
#     ii += 1
    
# img2 = filters.gaussian(img1_ipsi_,sigma=5)
# img3 = img0 + img2*255
# img3[img3<255] = 255
# io.imsave(dirName+'subSSp2MO_soma_end_ipsi_gaussian_flatmap.png',img3)

# img2 = filters.gaussian(img1_contra_,sigma=5)
# img3 = img0 + img2*255
# img3[img3<255] = 255
# io.imsave(dirName+'subSSp2MO_end_contra_gaussian_flatmap.png',np.flip(img3,axis=1))

# In[7-1-2]
# img0 = io.imread('../resource/flatmapedge2.png')
# img0_raw = copy.deepcopy(img0)
# size_ = [3,3]
    
# img1_ipsi_ = copy.deepcopy(img0)
# img1_ipsi_[:] = 255
# img1_ipsi_raw = copy.deepcopy(img1_ipsi_)
# img1_contra_ = copy.deepcopy(img1_ipsi_)
# img1_ipsi_count = copy.deepcopy(img1_ipsi_)
# img1_ipsi_count[:] = 1
# img1_ipsi_count_raw = copy.deepcopy(img1_ipsi_count)
# img1_contra_count = copy.deepcopy(img1_ipsi_count)
# img1_contra_count_raw = copy.deepcopy(img1_ipsi_count)
# ii = 0
# for regionName in subbrList:
#     img0 = copy.deepcopy(img0_raw)
#     img1_ipsi_ = copy.deepcopy(img1_ipsi_raw)
#     img1_contra_ = copy.deepcopy(img1_ipsi_raw)
#     img1_ipsi_count = copy.deepcopy(img1_ipsi_count_raw)
#     img1_contra_count = copy.deepcopy(img1_contra_count_raw)
#     a = np.array(flattened_soma_all[ii]).astype(int)
#     jj = 0
#     for p1 in a:
#         img1_ipsi_[ p1[1]-size_[1]:p1[1]+size_[1]+1,p1[0]-size_[0]:p1[0]+size_[0]+1,: ] = 255*np.array(c_set[ii])
#         img1_ipsi_count[ p1[1]-size_[1]:p1[1]+size_[1]+1,p1[0]-size_[0]:p1[0]+size_[0]+1,: ] += 1
#         b = np.array(list(filter(None,flattened_end_ipsi_all[ii][jj]))).astype(int)
#         for p2 in b:
#             img1_ipsi_[ p2[1]-size_[1]:p2[1]+size_[1]+1,p2[0]-size_[0]:p2[0]+size_[0]+1,: ] = 255*np.array(c_set[ii])
#             img1_ipsi_count[ p2[1]-size_[1]:p2[1]+size_[1]+1,p2[0]-size_[0]:p2[0]+size_[0]+1,: ] += 1
        
#         c = np.array(list(filter(None,flattened_end_contra_all[ii][jj]))).astype(int)
#         for p3 in c:
#             img1_contra_[ p3[1]-size_[1]:p3[1]+size_[1]+1,p3[0]-size_[0]:p3[0]+size_[0]+1,: ] = 255*np.array(c_set[ii])
#             img1_contra_count[ p3[1]-size_[1]:p3[1]+size_[1]+1,p3[0]-size_[0]:p3[0]+size_[0]+1,: ] += 1
#         jj += 1
    
#     img2 = filters.gaussian(img1_ipsi_/(np.log(img1_ipsi_count)/np.log(5)+1),sigma=5)
#     img3 = img0 + img2
#     img3[img3<255] = 255
#     io.imsave(dirName+'{}2MO_soma_end_ipsi_gaussian_flatmap_density.png'.format(regionName),img3)
    
#     img2 = filters.gaussian(img1_contra_/(np.log(img1_contra_count)/np.log(5)+1),sigma=5)
#     img3 = img0 + img2
#     img3[img3<255] = 255
#     io.imsave(dirName+'{}2MO_end_contra_gaussian_flatmap_density.png'.format(regionName),np.flip(img3,axis=1))
#     ii += 1

# In[7-1-3] only bilateral
img0 = io.imread('../resource/flatmapedge2.png')
img0_raw = copy.deepcopy(img0)
size_ = [3,3]
    
img1_ipsi_ = copy.deepcopy(img0)
img1_ipsi_[:] = 255
img1_ipsi_raw = copy.deepcopy(img1_ipsi_)
img1_contra_ = copy.deepcopy(img1_ipsi_)
img1_ipsi_count = copy.deepcopy(img1_ipsi_)
img1_ipsi_count[:] = 1
img1_ipsi_count_raw = copy.deepcopy(img1_ipsi_count)
img1_contra_count = copy.deepcopy(img1_ipsi_count)
img1_contra_count_raw = copy.deepcopy(img1_ipsi_count)
ii = 0
for regionName in subbrList:
    img0 = copy.deepcopy(img0_raw)
    img1_ipsi_ = copy.deepcopy(img1_ipsi_raw)
    img1_contra_ = copy.deepcopy(img1_ipsi_raw)
    img1_ipsi_count = copy.deepcopy(img1_ipsi_count_raw)
    img1_contra_count = copy.deepcopy(img1_contra_count_raw)
    a = np.array(flattened_soma_all[ii]).astype(int)
    jj = 0;     num = 0
    for p1 in a:
        if flattened_end_contra_all[ii][jj] and flattened_end_ipsi_all[ii][jj]:
            num += 1
            c = np.array(list(filter(None,flattened_end_contra_all[ii][jj]))).astype(int)
            for p3 in c:
                img1_contra_[ p3[1]-size_[1]:p3[1]+size_[1]+1,p3[0]-size_[0]:p3[0]+size_[0]+1,: ] = 255*np.array(c_set[ii])
                img1_contra_count[ p3[1]-size_[1]:p3[1]+size_[1]+1,p3[0]-size_[0]:p3[0]+size_[0]+1,: ] += 1
            
            b = np.array(list(filter(None,flattened_end_ipsi_all[ii][jj]))).astype(int)
            for p2 in b:
                img1_ipsi_[ p2[1]-size_[1]:p2[1]+size_[1]+1,p2[0]-size_[0]:p2[0]+size_[0]+1,: ] = 255*np.array(c_set[ii])
                img1_ipsi_count[ p2[1]-size_[1]:p2[1]+size_[1]+1,p2[0]-size_[0]:p2[0]+size_[0]+1,: ] += 1
        jj += 1
    
    img2 = filters.gaussian(img1_ipsi_/(np.log(img1_ipsi_count)/np.log(5)+1),sigma=5)
    img3 = img0 + img2
    img3[img3<255] = 255
    io.imsave(dirName+'{}2MO_{}bi_end_ipsi_gaussian_flatmap_density.png'.format(regionName,num),img3)
    
    img2 = filters.gaussian(img1_contra_/(np.log(img1_contra_count)/np.log(5)+1),sigma=5)
    img3 = img0 + img2
    img3[img3<255] = 255
    io.imsave(dirName+'{}2MO_{}bi_end_contra_gaussian_flatmap_density.png'.format(regionName,num),np.flip(img3,axis=1))
    ii += 1
    
# In[7-1-4] only ipsilateral
img0 = io.imread('../resource/flatmapedge2.png')
img0_raw = copy.deepcopy(img0)
size_ = [3,3]
    
img1_ipsi_ = copy.deepcopy(img0)
img1_ipsi_[:] = 255
img1_ipsi_raw = copy.deepcopy(img1_ipsi_)
img1_contra_ = copy.deepcopy(img1_ipsi_)
img1_ipsi_count = copy.deepcopy(img1_ipsi_)
img1_ipsi_count[:] = 1
img1_ipsi_count_raw = copy.deepcopy(img1_ipsi_count)
img1_contra_count = copy.deepcopy(img1_ipsi_count)
img1_contra_count_raw = copy.deepcopy(img1_ipsi_count)
ii = 0
for regionName in subbrList:
    img0 = copy.deepcopy(img0_raw)
    img1_ipsi_ = copy.deepcopy(img1_ipsi_raw)
    img1_contra_ = copy.deepcopy(img1_ipsi_raw)
    img1_ipsi_count = copy.deepcopy(img1_ipsi_count_raw)
    img1_contra_count = copy.deepcopy(img1_contra_count_raw)
    a = np.array(flattened_soma_all[ii]).astype(int)
    jj = 0;     num = 0
    for p1 in a:
        if not flattened_end_contra_all[ii][jj]:
            num += 1
            b = np.array(list(filter(None,flattened_end_ipsi_all[ii][jj]))).astype(int)
            for p2 in b:
                img1_ipsi_[ p2[1]-size_[1]:p2[1]+size_[1]+1,p2[0]-size_[0]:p2[0]+size_[0]+1,: ] = 255*np.array(c_set[ii])
                img1_ipsi_count[ p2[1]-size_[1]:p2[1]+size_[1]+1,p2[0]-size_[0]:p2[0]+size_[0]+1,: ] += 1
        jj += 1
    
    img2 = filters.gaussian(img1_ipsi_/(np.log(img1_ipsi_count)/np.log(5)+1),sigma=5)
    img3 = img0 + img2
    img3[img3<255] = 255
    io.imsave(dirName+'{}2MO_{}onlyIpsi_end_ipsi_gaussian_flatmap_density.png'.format(regionName,num),img3)
    ii += 1
    
# In[7-1-6] pie ipsilateral vs bilateral
figsize = (2, 1.3)
xLabel = subbrList
bar_width = 0.7
fig1 = plt.figure(figsize=figsize)
ax1 = fig1.add_subplot(1, 1, 1)  
xtick=np.asarray(range(len(xLabel)))

n_bi_all = []
ii = 0
for regionName in subbrList:
    n_bi = []
    ipsi_ = 0;     bi_ = 0
    a = np.array(flattened_soma_all[ii]).astype(int)
    jj = 0
    for p1 in a:
        if not flattened_end_contra_all[ii][jj]:
            ipsi_ += 1
        elif flattened_end_contra_all[ii][jj] and flattened_end_ipsi_all[ii][jj]:
            bi_ +=1
            n_bi.append(neuronList_all[ii][jj])
        jj += 1
    n_bi_all.append(n_bi)
    # fig = plt.figure(figsize=(1, 1))
    # count_ = [bi_, ipsi_]
    # plt.pie(count_,labels=['Bilateral','Ipsilateral'],autopct='%1.1f%%',colors=[np.asanyarray(c_set[ii])/2,c_set[ii]])
    # plt.axis('equal')
    # fig.savefig(dirName+'pieGraph_{}_2_MO_bi_percentage.pdf'.format(regionName),format='pdf')
    perc_ = 100*bi_/(bi_+ipsi_)
    # ax1.bar(x=xtick[ii],width=bar_width,height=perc_,label='Bilateral',color=np.asanyarray(c_set[ii])/2)
    # ax1.bar(x=xtick[ii],width=bar_width,height=100-perc_,bottom=perc_,label='Ipsilateral',color=c_set[ii])
    ax1.bar(x=xtick[ii],width=bar_width,height=-perc_,label='Bilateral',color=np.asanyarray(c_set[ii])/2)
    ax1.bar(x=xtick[ii],width=bar_width,height=100-perc_,bottom=0,label='Ipsilateral',color=c_set[ii])
    # difference = ipsi_ - bi_
    # p_value = scipy.stats.binomtest(abs(difference),n=1,p=0.5)
    
    ii += 1

plt.xticks(xtick, xLabel,rotation=45)
plt.ylim(-50,110)
plt.yticks([-50,0,50,100])
plt.ylabel('Percentage of neurons (%)')
# plt.legend()
plt.savefig(dirName+'sub_SSp_to_MO_bi_ipsi_percentage.pdf',format='pdf')

# In[7-1-7] show bilateral projecting neuron
neuronvis = nv.neuronVis((800,600))
ii = 0
for regionName in subbrList:
    neuronvis.clear(root=False,neurons=True,regions=True)
    neuronvis.addRegion('MOs',[0,0,0])
    neuronvis.addRegion('MOp',[0,0,0])
    neuronvis.addRegion(regionName,c_set[ii])
    
    dirName1 = dirName+regionName+'/'
    if not os.path.exists(dirName1):
        os.mkdir(dirName1)
    nL_ = n_bi_all[ii]
    for n_ in nL_:
        pngName = n_['sampleid']+n_['name']
        neuronvis.addNeuronByID(n_['sampleid'], n_['name'],color=c_set[ii],somaColor=np.asanyarray(c_set[ii])/2,dendriteHide=True,mirrorToRight=True)
        neuronvis.render.setBackgroundColor([1,1,1])
        neuronvis.render.setLineWidth(4)
        re.save3View(dirName1, pngName,dist=15000,neuronvis=neuronvis)
        neuronvis.clear(root=False,neurons=True,regions=False)
    ii += 1
neuronvis.render.closeWindow()

# In[7-1-5] symmetry analysis, only bilateral
dirName1 = dirName+'symmetry/'
if not os.path.exists(dirName1):
    os.mkdir(dirName1)
    
dist_thres = 800 # in um

def centroid(points):
    centroid=np.array([0,0,0])
    n = 0
    for p in points:
        if not np.isnan(p).any():
            centroid[0]=centroid[0]+p[0]
            centroid[1]=centroid[1]+p[1]
            centroid[2]=centroid[2]+p[2]
            n += 1
    centroid=centroid/n
    return centroid

symm_all = [];      asymm_all = []
dist_all = []
ii = 0
for regionName in subbrList:
    a = np.array(flattened_soma_all[ii]).astype(int)
    jj = 0
    dist_ = []
    n_contra = []
    n_ipsi = []
    symm_ = 0
    asymm_ = 0
    nan_ = 0
    for p1 in a:
        if flattened_end_contra_all[ii][jj] and flattened_end_ipsi_all[ii][jj]:
            points = endP_all_[ii][jj]
            endP_contra = []
            endP_ipsi = []
            for p in points:
                if p[2] > 5700: #############################################################################
                    endP_contra.append(p)
                else:
                    endP_ipsi.append(p)
            centroid_contra = centroid(endP_contra)
            centroid_contra[2] = 11400 - centroid_contra[2]
            centroid_ipsi = centroid(endP_ipsi)
            d = distance_(centroid_ipsi,centroid_contra)
            if not np.isnan(d):
                dist_.append(d)
                n_contra.append(len(endP_contra))
                n_ipsi.append(len(endP_ipsi))
                if d < dist_thres:
                    symm_ += 1
                elif d >= dist_thres:
                    asymm_ += 1
            else:
                nan_ += 1
                print(regionName,nan_)
        jj += 1
    symm_all.append(symm_)
    asymm_all.append(asymm_)
    dist_all.append(dist_)
    
    fig = plt.figure(figsize=(1, 2))
    # h = plt.hist(np.array(dist_)/1000,bins=list( np.array(range(0,32,1))/10 ),color=c_set[ii],log=False)
    
    ax1 = fig.add_subplot(1, 1, 1)  
    data = pd.DataFrame(np.array(dist_)/1000, columns=['Distance'])
    ax1 = sns.kdeplot( data=data,x='Distance',shade=None,color=c_set[ii]
                      ,label=('Bilateral. ({} neurons)').format(len(dist_)) )
    ax1.legend()
    plt.title(('{} projecting to MO').format(regionName))
    plt.xlabel('Distance between bi-centroid (mm)')
    # plt.ylabel('The number of neurons')
    plt.xlim(0,3)
    # fig.savefig(dirName+'histPlot_{}_2_MO_dist.pdf'.format(regionName),format='pdf')
    fig.savefig(dirName1+'kedPlot_{}_2_MO_dist.pdf'.format(regionName),format='pdf')
    
    a = np.array(n_ipsi)
    b = np.array(n_contra)
    _, pValue = stats.ranksums(a,b)

    fig1 = plt.figure(figsize=(1,2))
    ax1 = fig1.add_subplot(1, 1, 1)  
    bar_width = 0.7
    xtick=np.asarray(range(2))
    ax1.bar(x=xtick,height=np.asanyarray([b.mean(),a.mean()]),width=bar_width,label='',color=c_set[ii])
    plt.xticks(xtick, ['Ipsi.', 'Contra.'])
    plt.ylabel('Mean terminal number')
    plt.title('p = {:.3f} (Ranksums test)'.format(pValue))
    plt.ylim(0,155)
    # plt.legend()

    plt.errorbar(x=xtick,y=np.asanyarray([b.mean(),a.mean()]),yerr=np.asanyarray([b.std()/(len(b)**0.5),a.std()/(len(a)**0.5)]),
                  fmt='+',ms=0,ecolor=c_set[ii],color=c_set[ii],elinewidth=1,capsize=10,capthick=1)

    plt.savefig(dirName1+'barGraph_end_number_{}_2_MO.pdf'.format(regionName),format='pdf')
    
    ii += 1
    
# In[7-1-5_1] symmetry analysis, only bilateral， bar plot
figsize = (2, 1.3)
xLabel = subbrList
bar_width = 0.7
fig1 = plt.figure(figsize=figsize)
ax1 = fig1.add_subplot(1, 1, 1)  
xtick=np.asarray(range(len(xLabel)))
ii = 0
for regionName in subbrList:
    symm_perc = 100*symm_all[ii]/(symm_all[ii]+asymm_all[ii])
    # ax1.bar(x=xtick[ii],width=bar_width,height=symm_perc,label='Symmetric',color=np.asanyarray(c_set[ii])/2)
    # ax1.bar(x=xtick[ii],width=bar_width,height=100-symm_perc,bottom=symm_perc,label='Asymmetric',color=c_set[ii])
    ax1.bar(x=xtick[ii],width=bar_width,height=-symm_perc,label='Symmetric',color=np.asanyarray(c_set[ii])/2)
    ax1.bar(x=xtick[ii],width=bar_width,height=100-symm_perc,bottom=0,label='Asymmetric',color=c_set[ii])
    ii += 1
plt.xticks(xtick, xLabel,rotation=45)
plt.ylim(-105,55)
plt.yticks([-100,-50,0,50])
plt.ylabel('Percentage of neurons (%)')
# plt.legend()
plt.savefig(dirName1+'sub_SSp_to_MO_symm_asymm_percentage.pdf',format='pdf')

# In[1]
# regi = regionNameColor_t[0]
# br1= br.getRegion(regi)
# br1.annotation()
# regiMask = br1.readdata.astype(np.uint8) # left mask only
# print('Region(left) mask of:',regi)

# # In[2] end vis
# neuronvis = nv.neuronVis((800,600))
# # neuronvis.addRegion(regionNameColor_s[0],regionNameColor_s[1])
# neuronvis.addRegion(regi,regionNameColor_t[1])
# ga = GeometryAdapter.GeometryAdapter()
# ga.geometry.drawModel='points'
# c_set = [[0.7, 0.7, 0], [1, 0, 1], [0, 0.7, 0], [1, 0, 0], [0, 0 ,0], [0, 1, 1], [0, 0, 0.7]]
# c_setName = ['y','m','g','r','k','c','b']
# ii = 0; jj = 0; neuronNum = []
# X = []; Y = []
# for endP in endP_all:
#     # neuronvis.addRegion(subbrList[jj],c_set[jj])
#     neuronNum.append(len(endP))
#     for points in endP:
#         for p in points:        
#             x = int(p.xyz[0]/10)
#             y = int(p.xyz[1]/10)
#             z = int(p.xyz[2]/10)
#             if p.xyz[2] > 5700:
#                 z = 1140 - z # mirror to left
#             if regiMask[x,y,z]:
#                 ga.geometry.addPoint(p.xyz,color = c_set[jj])
#                 if ii > 0:
#                     ga.geometry.addIndex(ii-1)
#                     ga.geometry.addIndex(ii)
#                 ii += 1
#                 if 1:#p.xyz[2] > 5700:
#                     X.append(p.xyz)
#                     Y.append(c_set[jj])
#     jj += 1
# neuronvis.render.addGeometry(ga.geometry)
# neuronvis.render.setPointSize(5)
# neuronvis.render.setBackgroundColor([1,1,1])
# # neuronvis.clear(root=True,neurons=False,regions=False)
# neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
# neuronvis.render.savepng(dirName+'{}EndFrom_SSp_subRegionAll_dorsal.png'.format(regi))
# neuronvis.render.setLookAt(eye=(0,0,20000),center=(0,0,0),up=(-1,0,0)) # right
# neuronvis.render.savepng(dirName+'{}EndFrom_SSp_subRegionAll_right.png'.format(regi))
# neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
# neuronvis.render.savepng(dirName+'{}EndFrom_SSp_subRegionAll_posterior.png'.format(regi))
# neuronvis.render.run()  
# neuronvis.render.savepng(dirName+'{}EndFrom_SSp_subRegionAll_.png'.format(regi))
# neuronvis.render.closeWindow()

# # In[2_1] soma vis
# neuronvis = nv.neuronVis((800,600))
# neuronvis.addRegion(regionNameColor[0],regionNameColor_t[1])
# # neuronvis.addRegion(regionNameColor_t[0],regionNameColor_t[1])
# ga = GeometryAdapter.GeometryAdapter()
# ga.geometry.drawModel='points'
# c_set = [[0.7, 0.7, 0], [1, 0, 1], [0, 0.7, 0], [1, 0, 0], [0, 0 ,0], [0, 1, 1], [0, 0, 0.7]]
# c_setName = ['y','m','g','r','k','c','b']
# ii = 0; jj = 0; neuronNum = []
# for endP in somaP_all:
#     # neuronvis.addRegion(subbrList[jj],c_set[jj])
#     neuronNum.append(len(endP))
#     for points in endP:
#         # for p in points:        
#             if points.xyz[2] < 5700:
#                 points.xyz[2] = 11400 - points.xyz[2] # mirror to right
#             ga.geometry.addPoint(points.xyz,color = c_set[jj])
#             if ii > 0:
#                 ga.geometry.addIndex(ii-1)
#                 ga.geometry.addIndex(ii)
#             ii += 1
#     jj += 1
# neuronvis.render.addGeometry(ga.geometry)
# neuronvis.render.setPointSize(5)
# neuronvis.render.setBackgroundColor([1,1,1])
# # neuronvis.clear(root=True,neurons=False,regions=False)
# neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
# neuronvis.render.savepng(dirName+'SomaFrom_SSp_subRegionAll_dorsal.png')
# neuronvis.render.setLookAt(eye=(0,0,20000),center=(0,0,0),up=(-1,0,0)) # right
# neuronvis.render.savepng(dirName+'SomaFrom_SSp_subRegionAll_right.png')
# neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
# neuronvis.render.savepng(dirName+'SomaFrom_SSp_subRegionAll_posterior.png')
# neuronvis.render.run()  
# neuronvis.render.savepng(dirName+'SomaFrom_SSp_subRegionAll_.png')
# neuronvis.render.closeWindow()

# # In[2_2] neuron vis
# neuronvis = nv.neuronVis((800,600))
# # neuronvis.addRegion('VISC',regionNameColor_t[1]) # Visceral area
# # neuronvis.addRegion('AI',regionNameColor_t[1]) # Agranular insular area
# # neuronvis.addRegion('ECT',regionNameColor_t[1]) # Ectorhinal area
# # neuronvis.addRegion('PERI',regionNameColor_t[1]) # Perirhinal area
# neuronvis.addRegion(regionNameColor[0],regionNameColor_t[1])
# neuronvis.addRegion(regionNameColor_t[0],regionNameColor_t[1])
# c_set = [[0.7, 0.7, 0], [1, 0, 1], [0, 0.7, 0], [1, 0, 0], [0, 0 ,0], [0, 1, 1], [0, 0, 0.7]]
# c_setName = ['y','m','g','r','k','c','b']
# ii = 0; jj = 0; neuronID_ex = []
# for nList in neuronList_all:
#     # neuronvis.addRegion(subbrList[jj],c_set[jj])
#     neuron = nList[0]
#     neuronID_ex.append(neuron['sampleid']+neuron['name'][:-4])
#     neuronvis.addNeuronByID(neuron['sampleid'], neuron['name'],color=c_set[jj],somaColor=np.asanyarray(c_set[jj])/2,dendriteHide=True,mirrorToRight=True)
#     jj += 1
# neuronvis.render.setBackgroundColor([1,1,1])
# neuronvis.render.setLineWidth(2)
# # neuronvis.clear(root=True,neurons=False,regions=False)
# neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
# neuronvis.render.savepng(dirName+'exampleNeuron_dorsal.png')
# neuronvis.render.setLookAt(eye=(0,0,20000),center=(0,0,0),up=(-1,0,0)) # right
# neuronvis.render.savepng(dirName+'exampleNeuron_right.png')
# neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
# neuronvis.render.savepng(dirName+'exampleNeuron_posterior.png')
# neuronvis.render.run()  
# neuronvis.render.savepng(dirName+'exampleNeuron_manual.png')
# neuronvis.render.closeWindow()

# # In[3] save color set
# df = pd.DataFrame()
# df['Region name'] = subbrList
# df['Number of neurons'] = neuronNum
# df['Color name'] = c_setName
# df['RGB value'] = c_set
# df['example ID'] = neuronID_ex
# df.to_csv(dirName+'subRegionName_neuronNum_colorSet.csv')
# # with open((dirName+'endP_somaP.pkl'), 'w') as f:
# #     pickle.dump((endP_all,somaP_all), f) 

# # In[4] machine learning
# x = tf.keras.Input(shape=(3,))
# y = tf.keras.layers.BatchNormalization()(x)
# y = tf.keras.layers.Dense(128,activation='relu')(y)
# y = tf.keras.layers.BatchNormalization()(y)
# y = tf.keras.layers.Dense(256,activation='relu')(y)
# y = tf.keras.layers.BatchNormalization()(y)
# y = tf.keras.layers.Dense(512,activation='relu')(y)
# y = tf.keras.layers.BatchNormalization()(y)
# y = tf.keras.layers.Dense(1024,activation='relu')(y)
# y = tf.keras.layers.BatchNormalization()(y)
# y = tf.keras.layers.Dense(3,activation='sigmoid')(y)
# model = tf.keras.Model(x,y)

# model.compile(optimizer="rmsprop",loss="MSE")
# epochs = 100
# X_ = (np.asarray(X)/10) # in 10 micron
# Y_ = np.asarray(Y)
# model.fit(X_,Y_,epochs=epochs,batch_size=512,validation_split=0.0,shuffle=True)

# # In[4_1] predict
# # br = BR.BrainRegion()
# # br.praseJson()
# br1 = br.getRegion(regionNameColor_t[0])
# br1.annotation()
# mask = br1.readdata.astype(np.uint8)
# X__ = []
# for ii in range(np.shape(mask)[0]):
#     for jj in range(np.shape(mask)[1]):
#         for kk in range(np.shape(mask)[2]):
#             if mask[ii,jj,kk]:
#                 X__.append([ii,jj,kk])
#                 X__.append([ii,jj,2*np.shape(mask)[2]-kk]) # mirror to right

# Y__ = model.predict(np.asanyarray(X__))

# # In[4_2] show result
# neuronvis = nv.neuronVis((800,600))
# ga = GeometryAdapter.GeometryAdapter()
# ga.geometry.drawModel='points'
# ii = 0
# for jj in range(0,len(X__),21):
#     p = np.asarray(X__[jj])*10
#     ga.geometry.addPoint(p,color = Y__[jj].tolist())
#     if ii > 0:
#         ga.geometry.addIndex(ii-1)
#         ga.geometry.addIndex(ii)
#     ii += 1
# neuronvis.render.addGeometry(ga.geometry)
# neuronvis.render.setPointSize(5)
# neuronvis.render.setBackgroundColor([1,1,1])
# neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
# neuronvis.render.savepng(dirName+'EndFittingFrom_SSp_subRegionAll_dorsal.png')
# neuronvis.render.setLookAt(eye=(0,0,20000),center=(0,0,0),up=(-1,0,0)) # right
# neuronvis.render.savepng(dirName+'EndFittingFrom_SSp_subRegionAll_right.png')
# neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
# neuronvis.render.savepng(dirName+'EndFittingFrom_SSp_subRegionAll_posterior.png')
# neuronvis.render.run()  
# neuronvis.render.savepng(dirName+'EndFittingFrom_SSp_subRegionAll_.png')
# neuronvis.render.closeWindow()

# In[5] distance
end_sub = []
for endP in tqdm(endP_all):
    end_right = []
    for points in endP:
        for p in points:
            if p.z > 5700:
                end_right.append(p)
    end_sub.append(end_right)

# In[5-1]
distanceIn = [];    distanceOut = []
distanceInMin = [];    distanceOutMin = []
jj = 0
for endP in tqdm(end_sub):
    dist_in = [];   dist_out = []
    dist_inMin = [];   dist_outMin = []
    for p1 in endP:
        d_in = [];      d_out = []
        for p2 in endP:
            d = distance_(p1, p2)
            if d > 0:
                d_in.append(d)
        ii = 0
        for endP3 in end_sub:
            if ii != jj:
                for p3 in endP3:
                    d = distance_(p1, p3)
                    d_out.append(d)
            ii += 1
        
        dist_in.extend(d_in)
        dist_out.extend(d_out)
        dist_inMin.append(np.array(d_in).min())
        dist_outMin.append(np.array(d_out).min())
    distanceIn.append(dist_in)
    distanceOut.append(dist_out)
    distanceInMin.append(dist_inMin)
    distanceOutMin.append(dist_outMin)
    jj += 1
# with open((dirName+'endP_distance.pkl'), 'wb') as f:
#     pickle.dump((len(end_sub),distanceIn,distanceOut,distanceInMin,distanceOutMin), f) 
# In[5-2]
P_ = []
for ii in tqdm(range(len(end_sub))[0:]):
    in_ = distanceIn[ii]
    out_ = distanceOut[ii]
    _, pValue = stats.ranksums(in_,out_)
    P_.append(pValue)
    
    fig1 = plt.figure(figsize=(2,3))
    ax1 = fig1.add_subplot(1, 1, 1)  
    # binNum = 25
    
    data_ = pd.DataFrame()
    data_['Distance within'] = in_
    # ax1_0 = sns.histplot(data=data_,x='Distance within',kde=True,color='deepskyblue')
    ax1_0 = sns.kdeplot(data=data_,x='Distance within',shade='fill',color=[0.5,0,1])
    
    data_ = pd.DataFrame()
    data_['Distance between'] = out_
    # ax1_1 = sns.histplot(data=data_,x='Distance between',kde=True,color='hotpink')
    ax1_1 = sns.kdeplot(data=data_,x='Distance between',shade='fill',color=[1,0.5,0])
    
    ax1.set_xlabel("Distance (mm)")
    ax1.set_ylabel("Number of terminals")
    ax1.set_xlim([-200,4200])
    ax1.set_xticks([0,2000,4000],[0,2,4])
    ax1.set_ylim([0,0.0012])
    ax1.set_title('p = {:.3f} (Ranksums test)'.format(pValue))
    plt.legend(labels=['Within','Between'])
    
    # plt.savefig((dirName+'distance_hist_within_vs_between_subBr_{}.pdf').format(subbrList[ii]),format='pdf')
    plt.savefig((dirName+'distance_kedplot_within_vs_between_subBr_{}.pdf').format(subbrList[ii]),format='pdf')

# In[5-3]
# with open((dirName+'endP_distance.pkl'), 'rb') as f:
#     len_end_sub,distanceIn,distanceOut,distanceInMin,distanceOutMin = pickle.load(f) 
in_mean = [];       out_mean = []
for ii in tqdm(range(len(end_sub))):
    in_ = distanceIn[ii]
    out_ = distanceOut[ii]
    in_mean.append( np.array(in_).mean() )
    out_mean.append( np.array(out_).mean())

with open((dirName+'distanceMean.pkl'), 'wb') as f:
    pickle.dump((in_mean,out_mean), f) 
# In[5-4]
a = np.array(in_mean)
b = np.array(out_mean)
_, pValue = stats.ranksums(a,b)

fig1 = plt.figure(figsize=(2,3))
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.7
xtick=np.asarray(range(2))
ax1.bar(x=xtick,height=np.asanyarray([b.mean(),a.mean()])/1000,width=bar_width,label='',color=regionNameColor[1])
plt.xticks(xtick, ['Between\nsubregions', 'Within\nsame\nsubregion'])
plt.ylabel('Distance between a pair\nof terminals in MO (mm)')
plt.title('p = {:.3f} (Ranksums test)'.format(pValue))
plt.ylim(0,3)
# plt.legend()

plt.errorbar(x=xtick,y=np.asanyarray([b.mean(),a.mean()])/1000,yerr=np.asanyarray([b.std()/(len(b)**0.5),a.std()/(len(a)**0.5)])/1000,
             fmt='+',ms=0,ecolor=regionNameColor[1],color=regionNameColor[1],elinewidth=1,capsize=10,capthick=1)

plt.savefig(dirName+'barGraph_end_mean_distance_from_sub_{}.pdf'.format(regionNameColor[0]),format='pdf')

# In[6] overlap
density_ = [];      points_all = []
for endP in tqdm(endP_all):
    points_ = []
    for points in endP:
        points__ = []
        for p in points:
            if p.z < 5700: # rm left
                continue
            points__.append(p.xyz)
        points_.extend(points__)
    density_.append( NeuronProcess.densityEstimation3D( np.array(points_) ) )
    points_all.extend(points_)
density_all = NeuronProcess.densityEstimation3D( np.array(points_all) )

# In[6-1]
overlap_ = [];      overlap_2all = []
jj = 0
for d1 in density_:
    overlap_2all.append(NeuronProcess.getOverlap(d1, density_all))
    ii = 0
    for d2 in density_:
        if ii != jj:
            overlap_.append(NeuronProcess.getOverlap(d1, d2))
        ii += 1    
    jj += 1

with open((dirName+'overlap.pkl'), 'wb') as f:
    pickle.dump((overlap_,overlap_2all), f) 
# In[6-2]
a = np.array(overlap_)
b = np.array(overlap_2all)
_, pValue = stats.ranksums(a,b)

fig1 = plt.figure(figsize=(2,3))
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.7
xtick=np.asarray(range(2))
ax1.bar(x=xtick,height=np.asanyarray([b.mean(),a.mean()])*100,width=bar_width,label='',color=regionNameColor[1])
plt.xticks(xtick, ['All areas', 'Each other'])
plt.ylabel('Overlap rate (%)')
plt.title('p = {:.3f} (Ranksums test)'.format(pValue))
plt.ylim(0,65)
# plt.legend()

plt.errorbar(x=xtick,y=np.asanyarray([b.mean(),a.mean()])*100,yerr=np.asanyarray([b.std()/(len(b)**0.5),a.std()/(len(a)**0.5)])*100,
             fmt='+',ms=0,ecolor=regionNameColor[1],color=regionNameColor[1],elinewidth=1,capsize=10,capthick=1)

plt.savefig(dirName+'barGraph_end_overlap rate_from_sub_{}.pdf'.format(regionNameColor[0]),format='pdf')












