# -*- coding: utf-8 -*-
"""
Created on Tue Apr 22 10:47:06 2025

@author: pc
"""
# In[0]
import sys,os,inspect,copy
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')
matplotlib.rcParams['pdf.fonttype'] = 42
import matplotlib.pyplot as plt
import json
from tqdm import tqdm
import IONData
import BrainRegion as BR 
import nrrd
from skimage import measure
#from mayavi import mlab
from sklearn.cluster import KMeans
import random
import ProjectionAna as PA
pa_0 = PA.ProjectionAna()
from tqdm import tqdm
import pickle
import RenderEdges
re = RenderEdges.RenderEdges()
import time
from scipy.cluster import hierarchy
import seaborn as sns
from matplotlib.patches import Patch
import trimesh
import Visual as nv
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats import multicomp
import math
import Flatmap
flatenPara = Flatmap.createSurfaceGraph()
import cv2
from skimage import draw, io, filters
import KDEFlatmap as KF
from scipy.stats import zscore
import NeuronProcess
from scipy.stats import mannwhitneyu
import NeuronListID as NLID
nlID = NLID.NeuronListID()


# In[0] load terminal
regionNameColor = [['PAG', [1.0,0.5,0.5]]]
br = BR.BrainRegion()
br.praseJson()
br1= br.getRegion(regionNameColor[0][0])
br1.annotation()
maskBr = br1.readdata.astype(np.uint8) # only left brain region
maskBr20 = maskBr[0::2,0::2,0::2]

iondata = IONData.IONData()
brMicron = 100 # um
maskBr100 = maskBr[0::int(brMicron/10),0::int(brMicron/10),0::int(brMicron/10)]

def distance_(p1,p2):
    return ((p1[0]-p2[0])**2+(p1[1]-p2[1])**2+(p1[2]-p2[2])**2)**0.5

regionName = 'SS_VIS_AUD'
regionNameColor_all = [ ['SS',[1,0.5,0]],['VIS',[0.2,0.8,0.2]],['AUD',[0,0.5,1]] ]

with open(('F:/xtr/neuron-vis/resource/2024_Ana_1/midbrain_overlap_files/new_PAG_terminal_points_SS.pckl'), 'rb') as f:
    dic_SS = pickle.load(f)
with open(('F:/xtr/neuron-vis/resource/2024_Ana_1/midbrain_overlap_files/new_PAG_terminal_points_VIS.pckl'), 'rb') as f:
    dic_VIS = pickle.load(f)
with open(('F:/xtr/neuron-vis/resource/2024_Ana_1/midbrain_overlap_files/new_PAG_terminal_points_AUD.pckl'), 'rb') as f:
    dic_AUD = pickle.load(f)

# In[1] terminal to xyz
xyz_ = []
for dic_ in [dic_SS, dic_VIS, dic_AUD]:
    xyz0 = []
    for n_ in dic_:
        xyz0.extend(dic_[n_])
    xyz_.append(xyz0)

# In[2] creat folder
dirName = '../resource/2024_Ana_1/'+regionNameColor[0][0]+'_overlap_20250426/'
if not os.path.exists(dirName):
    os.mkdir(dirName)

# In[3] get position
where__ = np.where(maskBr100==1)
where_ = np.array(where__)

# In[4] get overlap
dist_ = 200 # in um
overlap_ = []
density_all = []
for ii in tqdm( range(where_.shape[1]) ):
    xyz_0 = where_[:,ii]
    xyz_1 = np.array(xyz_0)*brMicron
    density_ = []
    for xyz__ in xyz_:
        mod_xyz = []
        for xyz in xyz__:            
            #x=int(xyz[0]/brMicron)
            #y=int(xyz[1]/brMicron)
            #z=int(xyz[2]/brMicron)                
            if distance_(xyz,xyz_1) < dist_:
                mod_xyz.append(xyz)
        if mod_xyz:
            offset_ = xyz_1 - 2000        
            density_.append( NeuronProcess.densityEstimation3D(np.array(mod_xyz),\
                                offset=offset_,step=75,size=(60,60,60),plot_=False) )
    if len(density_) == 3:            
        #density_all.append(density_)
        overlap_.append( NeuronProcess.getOverlap3(density_[0],density_[1],density_[2]) )
    else:
        overlap_.append(0)

with open(dirName+'overlap_dist_{}um.pkl'.format(dist_), 'wb') as f:
    pickle.dump(overlap_, f)
with open(dirName+'overlap_dist_{}um.pkl'.format(dist_), 'rb') as f:
    overlap_ = pickle.load(f)
    
# In[5] hist plot
filtered_data = [x for x in overlap_ if x != 0]
fig = plt.figure(figsize=(1, 2))
ax1 = fig.add_subplot(1, 1, 1)  
h = plt.hist(np.array(filtered_data)*100,bins=list( np.array(range(0,12,1))/0.2 ),\
             color=regionNameColor_all[2][1],log=False)

plt.xlabel('Percentage of overlap (%)')
# plt.ylabel('The number of neurons')
plt.xlim(0,60)
plt.show()
fig.savefig(dirName+'histPlot_{}_2_{}.pdf'.format(regionName,regionNameColor[0][0]),format='pdf')

# In[6] show overlap in slice
with open(dirName+'overlap_dist_{}um.pkl'.format(dist_), 'rb') as f:
    overlap_ = pickle.load(f)

mask_overlap = np.zeros(maskBr100.shape)
mask_overlap[where__] = overlap_
mask_overlap_10 = np.repeat(np.repeat(np.repeat(mask_overlap, 10, axis=0), 10, axis=1), 10, axis=2)
mask_overlap_10 = mask_overlap_10 * maskBr

nrrdContext = nrrd.read('../resource/average_template_10_8bit.nrrd')
average_template = nrrdContext[0]

# In[6-1] get sub region name
# subbrList = []
# for regiC in regionNameColor[:]:
#     regi_ = regiC[0]
#     subbr = br.getRegion(regi_).children
#     for child in subbr:
#         if not ('1' in child.name or '2' in child.name or '4' in child.name or '5' in child.name or '6' in child.name):
#             subbrList.append(child.name)
#     if not subbrList:
#         subbrList.append(regi_)

PAG_subregion,header=nrrd.read('../resource/Reslice of PAG.nrrd')
subregion_id=np.unique(PAG_subregion)
PAG_subreglon_name={1:'aPAG',
                    2:'dmPAG',
                    3:'dlPAG',
                    4:'lPAG',
                    5:'vlPAG',
                    11:'PRC',
                    12:'INC',
                    13:'ND',
                    14:'Su3'}
subbrList = list(PAG_subreglon_name.values())

# In[6-2] load mask of brain region 
regiMask_all = []
# for regi in subbrList:
    # br1= br.getRegion(regi)
    # br1.annotation()
    # regiMask0 = br1.readdata.astype(np.uint8) # left mask only
    # print('Region(left) mask of:',regi)
    # regiMask_all.append(regiMask0)

PAG_subregion_l = PAG_subregion[:,:,:570]
for dic_ in PAG_subreglon_name:
    regiMask0 = np.zeros(maskBr.shape)
    regiMask0[PAG_subregion_l==dic_] = 1
    regiMask_all.append(regiMask0.astype(np.uint8))

c_list = [(0.7,0,0),(0,0.7,0),(0,0,0.7),(0.7,0.7,0),\
            (0.7,0,0.7),(0,0.7,0.7),(0.7,0.7,0.7),\
                (0.7,0,0.3),(0,0.7,0.3)]

# In[7] show overlap in the average template slice
APList = np.asarray(range(-70,40,2))/10 # in mm
for AP in tqdm(APList):
    x = int( (-1000*AP + 5472)/10 )
    slice_ = average_template[x,:,:]
    edgeP_all = []
    r_index = 0
    for regiMask in regiMask_all:
        regiMask_ = regiMask[x,:,:].astype(np.uint8)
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
        # show template and edge
        if edgeP != []:
            if not edgeP_all:
                fig = plt.figure()
                ax = plt.imshow(slice_,cmap='gray',vmin=0,vmax=255,zorder=0)
            plt.scatter(edgeP[:,1],edgeP[:,0],s=0.01,c=c_list[r_index],zorder=2+r_index)
            edgeP_all.append(edgeP)
        # else:
        #     continue
        r_index += 1
    
    if not edgeP_all:
        continue
    slice_overlap = mask_overlap_10[x,:,:]
    slice_mask = maskBr[x,:,:]
    where_1 = np.where(slice_mask>0)
    o_ = slice_overlap[where_1]
    if np.sum(o_) > 0:
        for ii in range(0,len(where_1[0]),5):
            o__ = o_[ii]
            plt.scatter(where_1[1][ii],where_1[0][ii],s=1,\
                c=[(1-o__,1,1)],marker=',',zorder=1)            

    plt.box(on=False)
    plt.xticks(ticks=[])
    plt.yticks(ticks=[])
    plt.title('Bregma {:.2f} mm'.format(AP),fontsize=20)        
    fig.savefig(dirName+'overlap_slice_AP_{:.2f}_mm.pdf'.format(AP))
    fig.savefig(dirName+'overlap_slice_AP_{:.2f}_mm.png'.format(AP))
    plt.close()
    
# In[8] overlap in subregion
overlap_sub = []
overlap_sub_mean = []
overlap_sub_sem = []
for regiMask in regiMask_all:
    regiMask_100 = regiMask[0::int(brMicron/10),0::int(brMicron/10),0::int(brMicron/10)]
    where_2 = np.where(regiMask_100 == 1)
    maskSub_overlap = mask_overlap * regiMask_100
    o_ = maskSub_overlap[where_2]
    overlap_sub.append(o_)
    overlap_sub_mean.append(o_.mean())
    overlap_sub_sem.append(o_.std()/math.sqrt(len(o_)))

with open(dirName+'overlap_subregion.pkl', 'wb') as f:
    pickle.dump((overlap_sub,overlap_sub_mean,overlap_sub_sem,subbrList), f)

# In[9] bar plot
figsize = (4, 1)
xLabel = subbrList
fig1 = plt.figure(figsize=figsize)
ax1 = fig1.add_subplot(1, 1, 1)  
bar_width = 0.7
xtick=np.array(range(len(xLabel)))
ii = 0
for r_ in subbrList:
    ax1.bar(x=xtick[ii],height=overlap_sub_mean[ii]*100,width=bar_width,\
         label=r_,color=c_list[ii])
    plt.errorbar(x=xtick[ii],y=overlap_sub_mean[ii]*100,yerr=overlap_sub_sem[ii]*100,\
        fmt='+',ms=0,ecolor=c_list[ii],color=c_list[ii],elinewidth=1,capsize=4,capthick=1)
    ii += 1
    
plt.xticks(xtick, xLabel)
plt.ylim(0,40)
plt.ylabel('Percentage of overlap (%)')
# plt.legend()
# plt.show()
plt.savefig(dirName+'barGraph_overlap_subregion.pdf',format='pdf')
plt.close()

# In[10] anova
data = pd.DataFrame()
ii = 0
for r_ in subbrList:
    data0 = pd.DataFrame()
    data0['weight'] = overlap_sub[ii]
    data0['group'] = r_
    if data.shape[0]>0:
        data = pd.concat([data, data0],axis=0)
    else:
        data = data0
    ii += 1
model = ols('weight ~ C(group)', data=data).fit()
anova_results = sm.stats.anova_lm(model, typ=2)
mc = multicomp.MultiComparison(data['weight'],data['group'])
tukeyhsd_results = mc.tukeyhsd()
print(anova_results)
print(tukeyhsd_results)
anova_results.to_csv(dirName+'anova_results.csv')
tukeyhsd_df = pd.DataFrame(data=tukeyhsd_results._results_table)
tukeyhsd_df.to_csv(dirName+'tukeyhsd_results.csv')

# In[11] example neuron
dirName_ = dirName+'example/'
if not os.path.exists(dirName_):
    os.mkdir(dirName_)

r_id = 2
# neuronID_all = []
# for dic_ in [dic_SS, dic_VIS, dic_AUD]:
#     t_max = 0
#     for n_ in dic_:
#         t_ = 0
#         for xyz_ in (dic_[n_]):
#             x = int(xyz_[0]/10)
#             y = int(xyz_[1]/10)
#             z = int(xyz_[2]/10)
#             if z < 570:
#                 if regiMask_all[r_id][x,y,z]:
#                     t_ += 1
#         if t_ > t_max:
#             t_max = t_
#             neuronID = n_
#     neuronID_all.append(neuronID)
# neuronList = nlID.ID2List(neuronID_all,[0,6],[7,10])

regiMask_100 = regiMask_all[r_id][0::int(brMicron/10),0::int(brMicron/10),0::int(brMicron/10)]
where_2 = np.where(regiMask_100 == 1)
maskSub_overlap = mask_overlap * regiMask_100
o_ = maskSub_overlap[where_2]
w_ = np.where(maskSub_overlap == o_.max())
xyz_0 = np.array(w_)*100

neuronID_all = []
for dic_ in [dic_SS, dic_VIS, dic_AUD]:
    t_max = 0
    for n_ in dic_:
        t_ = 0
        for xyz_ in (dic_[n_]):
            x = int(xyz_[0]/10)
            y = int(xyz_[1]/10)
            z = int(xyz_[2]/10)
            if z < 570:
                # if regiMask_all[r_id][x,y,z]:
                    if distance_(xyz_,xyz_0) < dist_:
                        t_ += 1
        if t_ > t_max:
            t_max = t_
            neuronID = n_
    print(t_max)
    neuronID_all.append(neuronID)
neuronList = nlID.ID2List(neuronID_all,[0,6],[7,10])
with open(dirName_+subbrList[r_id]+'_ex_neuronID_all.pkl', 'wb') as f:
    pickle.dump(neuronID_all, f)

# In[12] show example neuron
# creat obj of subregion
# verts,faces,_,_ = measure.marching_cubes(regiMask_all[r_id],0,method='lorensen',spacing=(10,10,10))
# mesh = trimesh.Trimesh(vertices=verts*1,faces=faces) # *2: up sample
# mesh.export((dirName_+'{}.obj').format(subbrList[r_id])) # 10 um

neuronvis = nv.neuronVis((1200,900),renderModel=0)
neuronvis.addRegion(regionNameColor[0][0],[0,0,0])
# neuronvis.addRegion(subbrList[r_id],c_list[r_id])
neuronvis.addRegion(regionFileName=(dirName_+'{}.obj').format(subbrList[r_id]),color=c_list[r_id])
neuronvis.render.setBackgroundColor([1,1,1])
re.allBr = maskBr
ii = 0
pngName = [subbrList[r_id]]
for neuron0 in neuronList:
    tree = iondata.getNeuronTreeByID(neuron0['sampleid'], neuron0['name'])
    edges = re.tree2edges(tree,side='ipsi',mirrorSomaTo='left')
    if edges:   
        re.buildTree(edges,somaHide=True)
        neuronvis = re.renderTree(lineWidth=2,color=regionNameColor_all[ii][1],\
                                  somaColor=[1,1,1],backgroundColor=[1,1,1],\
                                  clearRoot=True,clearRegion=False,\
                                  neuronvis=neuronvis,clip=[0,0,-1,5700.0])
    pngName[0] = pngName[0] +'_' + neuronID_all[ii][:-4]
    ii += 1

re.save3View(dirName_,pngName[0],dist=15000,neuronvis=neuronvis)
re.addAxis()
neuronvis.render.run()
neuronvis.render.savepng(dirName_+'manual_'+pngName[0]+'.png')
neuronvis.render.closeWindow()





# %%
