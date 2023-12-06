4# -*- coding: utf-8 -*-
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
import GeometryAdapter
import RenderEdges
re = RenderEdges.RenderEdges()


# In[0-0]
pa = copy.deepcopy(pa_0)
thresholdNum = 5
color_ = 'b'
regionNameColor_s = pa.setSourceRegion('ORB',color = [(1, 0, 1)])
radius = 500 # in um

# In[0-1]
# dirName = '../resource/zyj_'+regionNameColor_s[0]+'_20230906/'
dirName = '../resource/zyj_'+regionNameColor_s[0]+'_20230922/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
dirName0 = dirName
prop_ = 'project'
dirName = dirName0 + prop_+'/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
# In[1]
targetRegion = ['MOs', 'VISp', 'BLA', 'CP', 'VTA']
pa.getParentbr(targetRegion)

# AP2x[-1000*float(p['B'])+5472], DV2y[1000*float(p['D'])], ML2z[float(p['L'])*1000+5700]
# [[0,0,0],[13200,8000,11400]]
def injectSite2position(injectSite_):
    AP = injectSite_[0]
    DV = injectSite_[1]
    ML = injectSite_[2]
    x = -1000*float(AP)+5472
    y = 1000*float(DV)
    z = 1000*float(ML)+5700
    return [x,y,z]
    
# injectSite = {'MOs':[1.34,1.5,0.7], 'VISp':[-3.5,1,2.4], 'BLA':[-1.22,4.75,2.75],
#               'CP':[0.1,2.75,1.8], 'VTA':[-3.3,4.5,0.5]}

injectP = {'MOs':[3970,2020,6860], 'VISp':[8480,1200,8240], 'BLA':[6810,5820,8920],
              'CP':[5100,3410,7350], 'VTA':[8190,5210,6380]}

def dist_(p1,p2):
    return ((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2 + (p1[2]-p2[2])**2)**0.5

# In[]
ii_ = 1
neuronvis = nv.neuronVis((800,600))
neuronvis.addRegion(targetRegion[ii_],[(0, 1, 0)])
ga = GeometryAdapter.GeometryAdapter()
ga.geometry.addPoint(injectP[targetRegion[ii_]],[(1, 0, 1)])
ga.geometry.addIndex(0)
ga.geometry.drawModel='points'
neuronvis.render.setPointSize(10)
neuronvis.render.addGeometry(ga.geometry)
neuronvis.render.setBackgroundColor([1,1,1])
neuronvis.render.run()
neuronvis.render.closeWindow()

# In[1-1] load template
nrrdContext = nrrd.read('../resource/average_template_10_8bit.nrrd')
average_template = nrrdContext[0]
# In[]
regiMask_all = []
br1= br.getRegion(targetRegion[ii_])
br1.annotation()
regiMask = br1.readdata.astype(np.uint8) # left mask only
print('Region(left) mask of:',targetRegion[ii_])
regiMask_all.append(regiMask)

x = int(injectP[targetRegion[ii_]][0]/10)
slice_ = average_template[x,:,:]
fig = plt.figure()
ax = plt.imshow(slice_,cmap='gray',vmin=0,vmax=255,zorder=0)
for regiMask in regiMask_all:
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
        plt.scatter(edgeP[:,1],edgeP[:,0],s=0.01,c=[(1,1,1)],zorder=2)

plt.scatter(1140-injectP[targetRegion[ii_]][2]/10,injectP[targetRegion[ii_]][1]/10,s=5,c=[1,0,1],marker=',',zorder=1)

# In[2]
jj = 0
for target_ in tqdm(targetRegion[0:]):
    regionNameColor_t = pa.setTargetRegion(target_,color = [(0, 1, 0)])
    nL_ = pa.getNeuronList(thresholdNum=thresholdNum,prop_=prop_,exclude='0')
    endPosition = pa.getEndPosition()
    end_num = [];   nL_new = [];    ii = 0
    for end_ in endPosition:
        end_n = 0
        for end in end_:
            if dist_(injectP[target_],end.xyz) < radius:
                end_n += 1
        if end_n > thresholdNum:
            end_num.append(end_n)
            nL_new.append(nL_[ii])
        ii += 1
    if nL_new:
        end_num_df = pd.DataFrame()
        end_num_df[target_] = end_num
7        for target_2 in targetRegion[:]:
            if target_2 != target_:
                pa.getEndPosition(regionName=target_2,neuronList=nL_new)
                endPosition = pa.endPosition_all
                end_num = []
                for end_ in endPosition:
                    end_n = 0
                    for end in end_:
                        # if end.z > 5700:
                        if dist_(injectP[target_2],end.xyz) < radius:
                            end_n += 1
                    end_num.append(end_n)
                end_num_df[target_2] = end_num
        end_num_df = end_num_df.set_index(pd.Index(nlID.list2ID(nL_new)))
        end_num_df.to_csv( (dirName+'{}_{}_num'+'.csv').format(target_,prop_) )
        # df_ = pa.getTargetProperty(neuronList=nL_new,prop_=prop_)
        # df_i = df_[0:int(df_.shape[0]/2)]
        # df_c = df_[int(df_.shape[0]/2):df_.shape[0]]
        
        # df_i = df_i.set_index(pd.Index(pa.regionList_))
        # df_c = df_c.set_index(pd.Index(pa.regionList_))
        # property_i = df_i.T[target_]
        # # property_i = property_i[property_i != 0]
        # ipsi_mean = np.mean(property_i)
        # ipsi_sem = np.std(property_i)/(property_i.shape[0]**0.5)
        # property_c = df_c.T[target_]
        # # property_c = property_c[property_c != 0]
        # contra_mean = np.mean(property_c)
        # contra_sem = np.std(property_c)/(property_c.shape[0]**0.5)
        
        # figsize = (1.5, 2)
        # fig1 = plt.figure(figsize=figsize)
        # ax1 = fig1.add_subplot(1, 1, 1)  
        # bar_width = 0.7
        # xtick=np.asarray(range(2))
        # ax1.bar(x=xtick,height=np.asarray([ipsi_mean,contra_mean])/1000,width=bar_width,label=[],color=color_)
        # plt.xticks(xtick, ['Ipsi.'+'\n{}'.format(property_i.shape[0]), 'Contra.'+'\n{}'.format(property_c.shape[0])])
        # # plt.ylabel('Axon length (mm)')
        # # plt.ylim([0,14]) #________project_____________________________________________
        # plt.ylabel('Number of terminals')
        # plt.ylim([0,30]) #________terminal_____________________________________________
        # plt.errorbar(x=xtick,y=np.asarray([ipsi_mean,contra_mean])/1000,yerr=np.asarray([ipsi_sem,contra_sem])/1000,
        #              fmt='+',ms=0,ecolor=color_,color=color_,elinewidth=1,capsize=7,capthick=1)
        # # t,p = stats.ranksums(property_i,property_c)
        # # plt.title(target_+'\nRanksums: {:.4f}'.format(p))
        # res = stats.wilcoxon(property_i,property_c) # signed rank test (paired)
        # plt.title(target_+'\nSignedRank: {:.4f}'.format(res.pvalue))
        # plt.savefig( (dirName+'{}_{}_barGraph_i_c'+'.pdf').format(target_,prop_),format='pdf' )
    
        # df = df_i + df_c
        df = end_num_df.T
        mean_ = [];     num_ = [];      sem_ = []
        xlabel_ = [];       nlID_ = []
        data = pd.DataFrame()
        zeroNum = 0;    kk = 0
        for regi_ in targetRegion:
            property_ = df.T[regi_]
            property_ = property_[property_ != 0]
            num_.append( property_.shape[0] )
            if property_.shape[0] == 0:
                zeroNum += 1
                mean_.append(0)
                sem_.append(0)
            else:
                mean_.append( np.mean(property_) )
                sem_.append( np.std(property_)/(property_.shape[0]**0.5) )
            xlabel_.append( regi_+'\n{}'.format(property_.shape[0]) )
            nlID_.append( set(property_.index) )
            data0 = pd.DataFrame()
            data0['weight'] = property_
            data0['group'] = regi_
            data = pd.concat([data,data0],axis=0)
            if regi_ == target_:
                mean_0 = mean_[kk]
            kk += 1
        if zeroNum >= len(targetRegion)-1:
            jj += 1
            continue
        figsize = (3, 2)
        fig1 = plt.figure(figsize=figsize)
        ax1 = fig1.add_subplot(1, 1, 1)  
        bar_width = 0.7
        xtick=np.asarray(range(len(targetRegion)))
        ax1.bar(x=xtick,height=np.asarray(mean_)/mean_0*100,width=bar_width,label=[],color=color_)
        plt.xticks(xtick, xlabel_)
        # plt.ylabel('Axon length (mm)')
        # plt.ylim([0,32]) #________project_____________________________________________
        # plt.ylabel('Number of terminals')
        plt.ylabel('Percentage of terminal numbers (%)')
        plt.ylim([0,130]) #________terminal_____________________________________________
        plt.errorbar(x=xtick,y=np.asarray(mean_)/mean_0*100,yerr=np.asarray(sem_)/mean_0*100,
                     fmt='+',ms=0,ecolor=color_,color=color_,elinewidth=1,capsize=7,capthick=1)
        plt.title(target_)
        plt.savefig( (dirName+'{}_{}_barGraph'+'.pdf').format(target_,prop_),format='pdf' )
        
        model = ols('weight ~ group', data=data).fit()
        anova_results = sm.stats.anova_lm(model, typ=2)
        mc = multicomp.MultiComparison(data['weight'],data['group'])
        tukeyhsd_results = mc.tukeyhsd()
        # print(anova_results)
        # print(tukeyhsd_results)
        anova_results.to_csv( (dirName+'{}_{}_anova'+'.csv').format(target_,prop_) )
        with open((dirName+'{}_{}_tukeyhsd'+'.csv').format(target_,prop_),'w') as fh:
            fh.write( tukeyhsd_results._results_table.as_csv() )
        
        nlID__ = nlID_[jj]
        intersection_ = [];     xlabel_ = []
        for ii in range(len(nlID_)):
            if ii != jj:
                intersection_.append( len(nlID_[ii])/len(nlID__) )
                xlabel_.append( targetRegion[ii]+'\n{}'.format(len(nlID_[ii])) )
            
        figsize = (2.5, 2)
        fig1 = plt.figure(figsize=figsize)
        ax1 = fig1.add_subplot(1, 1, 1)  
        bar_width = 0.7
        xtick=np.asarray(range(len(nlID_)-1))
        ax1.bar(x=xtick,height=np.asarray(intersection_)*100,width=bar_width,label=[],color=color_)
        plt.xticks(xtick, xlabel_)
        plt.ylabel('Percentage of co labeling neurons (%)')
        # plt.ylim([0,100]) #________project_____________________________________________
        plt.ylim([0,90]) #________terminal_____________________________________________
        plt.title(targetRegion[jj])
        plt.savefig( (dirName+'{}_{}_barGraph_coLabeling'+'.pdf').format(targetRegion[jj],prop_),format='pdf' )
    
    jj += 1

# In[2-1]
jj = 0
for target_ in tqdm(targetRegion[0:]):
    regionNameColor_s = pa.setSourceRegion('ORB',color = [(1, 0, 1)])
    regionNameColor_t = pa.setTargetRegion(target_,color = [(0, 1, 0)])
    f = ('../resource/zyj_ORB_20230922/terminal_r500um_r500um_0926/{}_terminal_num'+'.csv').format(target_)
    nL_new = nlID.ID2List(list(pd.read_csv(f).iloc[:,0]),sampleidRange=[0,-7],neuronidRange=[-7,-4])
    df_ = pa.getTargetProperty(neuronList=nL_new,prop_=prop_)
    df_.T.to_csv( (dirName+'{}_{}_length'+'.csv').format(target_,prop_) )
    df_i = df_[0:int(df_.shape[0]/2)]
    df_c = df_[int(df_.shape[0]/2):df_.shape[0]]
    
    df_i = df_i.set_index(pd.Index(pa.regionList_))
    df_c = df_c.set_index(pd.Index(pa.regionList_))
    property_i = df_i.T[target_]
    # property_i = property_i[property_i != 0]
    ipsi_mean = np.mean(property_i)
    ipsi_sem = np.std(property_i)/(property_i.shape[0]**0.5)
    property_c = df_c.T[target_]
    # property_c = property_c[property_c != 0]
    contra_mean = np.mean(property_c)
    contra_sem = np.std(property_c)/(property_c.shape[0]**0.5)
    
    figsize = (1.5, 2)
    fig1 = plt.figure(figsize=figsize)
    ax1 = fig1.add_subplot(1, 1, 1)  
    bar_width = 0.7
    xtick=np.asarray(range(2))
    ax1.bar(x=xtick,height=np.asarray([ipsi_mean,contra_mean])/1000,width=bar_width,label=[],color=color_)
    plt.xticks(xtick, ['Ipsi.'+'\n{}'.format(property_i.shape[0]), 'Contra.'+'\n{}'.format(property_c.shape[0])])
    plt.ylabel('Axon length (mm)')
    plt.ylim([0,43]) #________project_____________________________________________
    # plt.ylabel('Number of terminals')
    # plt.ylim([0,30]) #________terminal_____________________________________________
    plt.errorbar(x=xtick,y=np.asarray([ipsi_mean,contra_mean])/1000,yerr=np.asarray([ipsi_sem,contra_sem])/1000,
                  fmt='+',ms=0,ecolor=color_,color=color_,elinewidth=1,capsize=7,capthick=1)
    # t,p = stats.ranksums(property_i,property_c)
    # plt.title(target_+'\nRanksums: {:.4f}'.format(p))
    res = stats.wilcoxon(property_i,property_c) # signed rank test (paired)
    plt.title(target_+'\nSignedRank: {:.4f}'.format(res.pvalue))
    plt.savefig( (dirName+'{}_{}_barGraph_i_c'+'.pdf').format(target_,prop_),format='pdf' )
    
# In[2-2]
# targetRegion = ['MOs', 'VISp', 'BLA', 'CP', 'VTA']
neuronvis = nv.neuronVis((800,600))
neuronvis.addRegion(regionNameColor_s[0],[(0, 0.5, 0)])
# neuronvis.addRegion(targetRegion[0],[(0, 0, 0)])
# neuronvis.addRegion(targetRegion[1],[(0, 0, 0)])
# neuronvis.addRegion(targetRegion[3],[(0, 0, 0)])
# sampleid = '196549'
# neuronid = '023.swc'
neuronvis.addRegion(targetRegion[0],[(0, 0, 0)])
neuronvis.addRegion(targetRegion[3],[(0, 0, 0)])
sampleid = '195784'
neuronid = '015.swc'
pngName = sampleid+'_'+neuronid[0:3]
neuronvis.addNeuronByID(sampleid, neuronid,color = [1,0.5,1],somaColor = [0.7,0,0.7],mirrorToRight=True,dendriteHide=True)
neuronvis.render.setLineWidth(2)
neuronvis.render.setBackgroundColor([1,1,1])
re.save3View(dirName,pngName,dist=20000,neuronvis=neuronvis)
neuronvis.render.run()
neuronvis.render.savepng(dirName+pngName+'_manual.png')
neuronvis.render.closeWindow()

# In[3]
sourceRegion = ['ORBl', 'ORBm', 'ORBvl']
# pa = copy.deepcopy(pa_0)
# regionNameColor_s = pa.setSourceRegion('ORB',color = [(1, 0, 1)])
# nL_ = pa.getNeuronList(thresholdNum=thresholdNum,prop_=prop_,exclude='0')
# nL_0 = [];   nL_1 = [];   nL_2 = []
# for n in nL_:
#     if sourceRegion[0] in n['region']:
#         nL_0.append(n)
#     elif sourceRegion[1] in n['region']:
#         nL_1.append(n)
#     elif sourceRegion[2] in n['region']:
#         nL_2.append(n)

# nL_all = []
# for source_ in sourceRegion:
#     pa = copy.deepcopy(pa_0)
#     regionNameColor_s = pa.setSourceRegion(source_,color = [(1, 0, 1)])
#     nL__ = pa.getNeuronList(thresholdNum=thresholdNum,prop_=prop_,exclude='0')
#     nL_all.append(nL__)

# diff_0 = nlID.listAddRegion(nlID.ID2List(set(nlID.list2ID(nL_0)).difference(nlID.list2ID(nL_all[0]))))

# # In[]
# neuronvis = nv.neuronVis((800,600))
# neuronvis.addRegion(sourceRegion[0],regionNameColor_s[1])
# neuronvis.addRegion('ORBvl',[0,0,0])
# neuronvis.addNeuronByList(diff_0,mirrorToRight=True,
#                           dendriteHide=True,axonHide=True)
# neuronvis.render.setBackgroundColor([1,1,1])
# neuronvis.render.run()
# neuronvis.render.closeWindow()

# In[]
for target_ in tqdm(targetRegion[:]):
    pa = copy.deepcopy(pa_0)
    regionNameColor_s = pa.setSourceRegion('ORB',color = [(1, 0, 1)])
    regionNameColor_t = pa.setTargetRegion(target_,color = [(0, 1, 0)])
    nL_ = pa.getNeuronList(thresholdNum=thresholdNum,prop_=prop_,exclude='0')
    nL_0 = [];   nL_1 = [];   nL_2 = []
    for n in nL_:
        if sourceRegion[0] in n['region']:
            nL_0.append(n)
        elif sourceRegion[1] in n['region']:
            nL_1.append(n)
        elif sourceRegion[2] in n['region']:
            nL_2.append(n)
    nL__ = [nL_0, nL_1, nL_2]
    nL_all_num = [];    nL_num = [];     xlabel_ = []    
    kk = 0
    for source_ in sourceRegion[:]:
        # pa = copy.deepcopy(pa_0)
        # regionNameColor_s = pa.setSourceRegion(source_,color = [(1, 0, 1)])
        # # nL_all = pa.getNeuronList(thresholdNum=thresholdNum,prop_=prop_,exclude='0')        
        # # nL_all_num.append(len(nL_all))
        # regionNameColor_t = pa.setTargetRegion(target_,color = [(0, 1, 0)])      
        # nL_ = pa.getNeuronList(thresholdNum=thresholdNum,prop_=prop_,exclude='0')
        nL_ = nL__[kk]
        endPosition = pa.getEndPosition(neuronList=nL_)
        end_num = [];   nL_new = [];    ii = 0
        for end_ in endPosition:
            end_n = 0
            for end in end_:
                if dist_(injectP[target_],end.xyz) < radius:
                    end_n += 1
            if end_n > thresholdNum:
                end_num.append(end_n)
                nL_new.append(nL_[ii])
            ii += 1
        nL_num.append(len(nL_new))
        xlabel_.append( source_+'\n{}'.format(len(nL_new)) )
        kk += 1
    
    figsize = (2, 2)
    fig1 = plt.figure(figsize=figsize)
    ax1 = fig1.add_subplot(1, 1, 1)  
    bar_width = 0.7
    xtick=np.asarray(range(len(sourceRegion)))
    ax1.bar(x=xtick,height=np.asarray(nL_num)/np.asarray(nL_num).sum()*100,width=bar_width,label=[],color=color_)
    plt.xticks(xtick, xlabel_)
    plt.ylabel('Percentage of neurons\nprojecting to {} (%)'.format(target_))
    plt.ylim([0,100])
    plt.savefig( (dirName+'{}_{}_barGraph_subORB'+'.pdf').format(target_,prop_),format='pdf' )
    # plt.savefig( (dirName+'{}_{}_barGraph_subORB'+'.png').format(target_,prop_) )
    

# In[4]
dirName = dirName0 + prop_+'/' + 'slice_to_BLA/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
pa = copy.deepcopy(pa_0)
regionNameColor_s = pa.setSourceRegion('ORB',color = [(1, 0, 1)])
regionNameColor_t = pa.setTargetRegion('BLA',color = [(0, 1, 0)])
nL_ = pa.getNeuronList(thresholdNum=thresholdNum,prop_=prop_,exclude='0')
somaP,_ = pa.getSomaPosition()
xyzSoma = []
for p in somaP:
    mirror = False
    pXYZ = list(np.asarray(p.xyz)/10)
    if pXYZ[2] > 570:
        mirror = True
        pXYZ[2] = 1140 - pXYZ[2] # mirror to left
    xyzSoma.append(pXYZ)

# In[1-1] load template
nrrdContext = nrrd.read('../resource/average_template_10_8bit.nrrd')
average_template = nrrdContext[0]

# In[1-2] load mask of brain region 
APList = np.asarray(range(-30,44,2))/10 # in mm
regiMask_all = []
for regi in sourceRegion:
    br1= br.getRegion(regi)
    br1.annotation()
    regiMask = br1.readdata.astype(np.uint8) # left mask only
    print('Region(left) mask of:',regi)
    regiMask_all.append(regiMask)

# In[1-3] find edge of brain region 
for AP in APList:
    # y = int(1000*float(1.2)/10)
    x = int( (-1000*AP + 5472)/10 )
    slice_ = average_template[x,:,:]
    tag = True
    fig = plt.figure()
    ax = plt.imshow(slice_,cmap='gray',vmin=0,vmax=255,zorder=0)
    for regiMask in regiMask_all:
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
            tag = False
            plt.scatter(edgeP[:,1],edgeP[:,0],s=0.01,c=[(1,1,1)],zorder=2)
    # if tag:
    #     continue
    tag = True
    xyz_ = []
    for p in xyzSoma:
        if p[0]-10 < x < p[0]+10:
            # if p[2] > 570:
            #     p[2] = 1140 - p[2] # mirror to left
            xyz_.append(p)
    if xyz_ != []:
        plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor_s[1],marker=',',zorder=1)
        tag = False
              
    if tag:
        continue
    plt.box(on=False)
    plt.xticks(ticks=[])
    plt.yticks(ticks=[])
    plt.title('Bregma {:.2f} mm'.format(AP),fontsize=20)
    fig.savefig(dirName+'slice_AP_{:.2f}_mm_{:}_neurons.pdf'.format(AP,len(xyzSoma)),format='pdf' )
    fig.savefig(dirName+'slice_AP_{:.2f}_mm_{:}_neurons.png'.format(AP,len(xyzSoma)))

# In[4-1] draw somas on the flatmap
pa.p2d(somaP)
position = pa.pointOut20

flatenPara = Flatmap.createSurfaceGraph()
flattened_position=[]
for p in position:
    flattened_position.append(Flatmap.map2Flatmap(flatenPara,np.array(p)*2,findNearest=True))
# In[4-1-1]
fig1 = plt.figure()
flatmapedge=cv2.imread('../resource/flatmapedge2.png',1) # 20 um
# flatmapedge=cv2.imread('../resource/flatmapedge2.tif',1) # 10 um
# flatmap=cv2.imread('../resource/flatmap.tif',2)
# color = np.array([np.random.rand() for i in range(300)]).reshape(100,3)*255
for p in flattened_position:
    # cv2.circle(flatmapedge, (int(p[0]), int(p[1])),5,color[flatmap[int(p[1])][int(p[0])]], -1)
    cv2.circle(flatmapedge, (int(p[0]), int(p[1])),3, (255,0,255),-1)
plt.imshow(flatmapedge)
plt.box(on=False)
plt.xticks(ticks=[])
plt.yticks(ticks=[])
plt.savefig(dirName+'somas_on_flatmap.pdf',format='pdf' )
plt.savefig(dirName+'somas_on_flatmap.png')













