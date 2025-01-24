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
import IONData
iondata = IONData.IONData()
import RenderEdges
re = RenderEdges.RenderEdges()
from tqdm import tqdm
from sklearn.decomposition import PCA
import nrrd
import BrainRegion as BR 
br = BR.BrainRegion()
br.praseJson()
import cv2
import pickle
import NeuronListID as NLID
nlID = NLID.NeuronListID()
import RenderEdges
re = RenderEdges.RenderEdges()
import SankeyDiagram as sd
import plotly.express as pex
from matplotlib_venn import venn2
from skimage import draw, io, filters
import Flatmap
flatenPara = Flatmap.createSurfaceGraph()
import KDEFlatmap as KF
from scipy.stats import zscore
import Scene


clusterTag = [1,2,3]
# layer = [120, 400, 570, 850, 1200] # in micron, SS results employing ../neuronVis/LayerThickness.py
# layerName = ['L1','L2/3','L4','L5','L6']

# In[0-0]
regionNameColor_s = pa_0.setSourceRegion('ACA',color = [(1, 0, 1)])
pa1 = copy.deepcopy(pa_0)
pa2 = copy.deepcopy(pa_0)
# regionNameColor = ['SS',[0,0,1]]
regionNameColor_t1 = pa1.setTargetRegion('ORB',color = [(0, 1, 0)])
regionNameColor_t2 = pa2.setTargetRegion('CP',color = [(0, 0, 1)])
thresholdNum = 5
prop_ = 'terminal'
side = 'ip'
# color_list = ['r','g','b','c','m','y','chocolate','gold','lawngreen','dodgerblue','blueviolet','hotpink','gray']
color_list = ['darkmagenta','darkgreen','darkcyan','darkred','magenta','limegreen',
              'cyan','red','violet','lawngreen','dodgerblue','tomato']
color_list_dic = {}
colormap = []
ii = 0
for c in color_list:
    color_list_dic[c] = ii
    colormap.append(matplotlib.colors.to_rgb(c))
    ii += 1

# # AP2x[-1000*float(p['B'])+5472], DV2y[1000*float(p['D'])], ML2z[float(p['L'])*1000+5700]
# B1 = 1.6; B2 = 0 # in mm, from bregma
# x1 = (-1000*float(B1)+5472) # in um
# x2 = (-1000*float(B2)+5472)
# lim = [[x1,0,0],[x2,8000,11400]] # [[0,0,0],[13200,8000,11400]]
# In[0]
neuronList1 = pa1.getNeuronList(checkSwc=False,side=side,thresholdNum=thresholdNum,prop_=prop_,somaLim=[])
neuronList2 = pa2.getNeuronList(checkSwc=False,side=side,thresholdNum=thresholdNum,prop_=prop_,somaLim=[])

# neuronList1_1 = pa1.getNeuronList(checkSwc=False,neuronList=neuronList2,side=side,thresholdNum=thresholdNum,prop_=prop_,somaLim=[])

# In[0-1]
# dirName = '../resource/SS_2_VIS/'
dirName0 = '../resource/'+regionNameColor_s[0]+'_2_'+regionNameColor_t1[0]+'_or_'+regionNameColor_t2[0]+'_20240113/'
if not os.path.exists(dirName0):
    os.mkdir(dirName0)

# with open(('../resource/ACA_2_ORB_20240516/onlyip_234/neuronList.pkl'), 'rb') as result_file:
#     neuronList = pickle.load(result_file)
    
# dirName = dirName0+side+'_{:}/'.format(len(neuronList))
# if not os.path.exists(dirName):
#     os.mkdir(dirName)
# with open((dirName0+'neuronList1_2.pkl'), 'wb') as result_file:
#     pickle.dump((neuronList1,neuronList2), result_file) 

with open(('../resource/ACA_2_ORB_or_CP_20241106/neuronList1_2.pkl'), 'rb') as result_file:
    neuronList1,neuronList2 = pickle.load(result_file) 

neuronList1_id = nlID.list2ID(neuronList1)
neuronList2_id = nlID.list2ID(neuronList2)
neuronList_id = list( set(neuronList1_id).union(set(neuronList2_id)) )
neuronList = nlID.ID2List(neuronList_id)

# In[1] terminal num analysis
st_ = 6
pa = copy.deepcopy(pa_0)
# pa.getTargetRegion(neuronList=neuronList,add_br=['ORB'],st_level=st_,root='root',higherLevel=False)
# # pa.getParentbr(['ORB','CP'])
# df_ = pa.getTargetProperty(neuronList=neuronList,prop_=prop_,somaSide='unknown')
# df1 = copy.deepcopy(df_)

# In[1-1]
thresholdNum_ = 1 # mean threshold number
# df1_0 = copy.deepcopy(df_)
# df1['Parent'] = pa.parentbrIpsi + pa.parentbrContra
# parent_ = df1.pop('Parent')

# with open((dirName0+'df_st{}.pkl').format(st_), 'wb') as result_file:
#     pickle.dump((df_,parent_), result_file)

with open(('../resource/ACA_2_ORB_or_CP_20241111/df_st6.pkl'), 'rb') as result_file:
    df1_0,parent_ = pickle.load(result_file)

column_ = nlID.list2ID(neuronList1,index=True) # ORB only
df1_0 = df1_0[column_]

df1_mean = df1_0.mean(axis=1)
df1_0[df1_mean<thresholdNum_] = 0
df1_0_rm0 = df1_0[(df1_0.T != 0).any()]
# df1_0_rm0[df1_0_rm0<thresholdNum_] = 0
parent__ = parent_[df1_mean>=thresholdNum_]

dirName = dirName0+'cluster_ORB_only/'
if not os.path.exists(dirName):
    os.mkdir(dirName)

# In[1-2] cluster
# dfT = pd.concat([df1_0.T['ORB-ipsi'],df1_0.T['STRd-ipsi']],axis=1)
dfT = df1_0_rm0.T
dfT = zscore(dfT)

cluster_ = []
for n in neuronList1:
    region_ = n['region']
    try:
        l_ = eval(region_[-1])
        if l_ < 4:
            cluster_.append(0)
        else:
            cluster_.append(1)
    except:
        cluster_.append(2)

# cutTree = 25 # 11 for VIS
# Z = hierarchy.linkage(dfT,  method='ward',
#                       metric='euclidean', optimal_ordering=False)
# fig = plt.figure(figsize=(3.5, 1.5), dpi=300)
# ax = fig.add_subplot(1, 1, 1) 
# ax.set_ylabel("Distance") 
# hierarchy.set_link_color_palette(color_list)
# dn = hierarchy.dendrogram(Z, labels=['']*(Z.shape[0]+1),color_threshold=cutTree,
#                           above_threshold_color='k')
# fig.savefig((dirName+'dendrogram_cutTree{}.pdf').format(cutTree),format='pdf')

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
#     if color_list_dic.get(i) or color_list_dic.get(i) == 0:
#         cluster.append(color_list_dic.get(i)+1) 
#     else:
#         cluster.append(-1)
# cluster_n = []
# for c in cluster:
#     if c < 0:
#         cluster_n.append(np.asarray(cluster).max()+1)
#     else:
#         cluster_n.append(c)
# dfT['Cluster'] = cluster_n
# clusterTag = sorted(np.unique(cluster_n))
# print(clusterTag)
# cluster_ = dfT.pop("Cluster")

# In[1-3] heat map
df2T = copy.deepcopy(df1_0_rm0.T)
df2T['Cluster'] = cluster_
# df2TT = df2T.T.sort_values(by=['Cluster','ORB-ipsi','STRd-ipsi'],ascending=[True,True,True],axis = 1)
df2TT = df2T.T.sort_values(by=['Cluster','MBmot-ipsi','ORB-contra'],ascending=[True,True,True],axis = 1)
# df2T['CP'] = df2T['STRd-ipsi']//20*20
# df2TT = df2T.T.sort_values(by=['Cluster','CP','ORB-ipsi'],ascending=[True,True,True],axis = 1)
# df2TT = df2TT.drop('CP')
cluster__ = df2TT.T['Cluster']
df2TT_ = df2TT.drop('Cluster')

# rgb = sns.color_palette("tab20",len(parent__.unique()))
# rgb = sns.color_palette("tab10",1+len(parent__.unique()))
# if len(rgb) > 3:
#     rgb.pop(3)
rgb = sns.color_palette("tab20",2+len(parent__.unique()))
if len(rgb) > 7:
    rgb.pop(7)
    rgb.pop(6)
elif len(rgb) == 7:
    rgb.pop(6)
lut1 = dict(zip(parent__.unique(),rgb ))
c_parent = parent__.map(lut1)
lut2 = dict(zip(sorted(cluster__.unique()),color_list))
c_cluster = cluster__.map(lut2)
g = sns.clustermap(df2TT_, fmt="d", metric='euclidean', method='ward', cmap='Reds',vmax=100,
                    xticklabels=False, yticklabels=True, row_cluster=False,col_cluster=False,
                    row_colors=c_parent,col_colors=[c_cluster])
species = pd.Series(data = c_parent)
lut = dict(zip(pd.Series(parent__).unique(), species.unique()))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
# plt.legend(handles, lut, title='Parent',
#             bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
plt.legend(handles, lut, title='Parent',
            bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='center left')
fig = g.fig
# fig.savefig(dirName+('heatmap_layer_1_5_6_sortVIS_parentLegend_{}neurons.pdf').format(df2TT_.shape[1]),format='pdf')

# In[1-4] sort ORB
with open((dirName0+'df_st8.pkl'), 'rb') as result_file:
    df_str8 = pickle.load(result_file)
    
# dirName = dirName0+'sort/'
# if not os.path.exists(dirName):
#     os.mkdir(dirName)
    
thresholdNum_ORB = 20
thresholdNum_CP = 60
df2T = copy.deepcopy(df1_0_rm0.T)

df2T['ORB'] = df_str8.T['ORB-ipsi']//thresholdNum_ORB*thresholdNum_ORB
df2T['Cluster'] = 1
df2T['Cluster'][df2T['ORB']<thresholdNum_ORB] = 2
df2T = df2T.T.drop('ORB').T
df2T_ORB = df2T[df2T['Cluster'] == 1]

df2T['CP'] = df_str8.T['CP-ipsi']//thresholdNum_CP*thresholdNum_CP
df2T['Cluster'] = 2
df2T['Cluster'][df2T['CP']<thresholdNum_CP] = 1
df2T = df2T.T.drop('CP').T
df2T_CP = df2T[df2T['Cluster'] == 2]


df2TT =pd.concat([df2T_ORB,df2T_CP],axis=0).T
cluster__ = df2TT.T['Cluster']
df2TT_ = df2TT.drop('Cluster')

# rgb = sns.color_palette("tab20",len(parent__.unique()))
# rgb = sns.color_palette("tab10",1+len(parent__.unique()))
# if len(rgb) > 3:
#     rgb.pop(3)
rgb = sns.color_palette("tab20",2+len(parent__.unique()))
if len(rgb) > 7:
    rgb.pop(7)
    rgb.pop(6)
elif len(rgb) == 7:
    rgb.pop(6)
lut1 = dict(zip(parent__.unique(),rgb ))
c_parent = parent__.map(lut1)
lut2 = dict(zip(sorted(cluster__.unique()),color_list))
c_cluster = cluster__.map(lut2)
g = sns.clustermap(df2TT_, fmt="d", metric='euclidean', method='ward', cmap='Reds',vmax=100,
                    xticklabels=False, yticklabels=True, row_cluster=False,col_cluster=False,
                    row_colors=c_parent,col_colors=[c_cluster])
species = pd.Series(data = c_parent)
lut = dict(zip(pd.Series(parent__).unique(), species.unique()))
handles = [Patch(facecolor=lut[Key]) for Key in lut]
# plt.legend(handles, lut, title='Parent',
#             bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='best')
plt.legend(handles, lut, title='Parent',
            bbox_to_anchor=(1, 1), bbox_transform=plt.gcf().transFigure, loc='center left')
fig = g.fig
fig.savefig(dirName+('heatmap_parentLegend_{}neurons.pdf').format(df2TT_.shape[1]),format='pdf')


# In[2] show neuron
clusterTag = sorted(np.unique(cluster__))
clusterSorted = cluster__.sort_values()
clusterSortedDf=pd.DataFrame(clusterSorted)
clusterSortedDf.reset_index(inplace=True)
neuronvis = nv.neuronVis((800,600))
colorIndex = 0
jj = 0
cellNum = []
for tag in clusterTag:
    print('cluster:',tag)
    clusterNeuronList =[]
    for ii in range(jj,len(clusterSorted)):
        # print(ii)
        if clusterSortedDf['Cluster'][ii] == tag:
            print(ii)
            # sampleid, name = clusterSorted.index[ii].split('-')
            # temp = {}
            # temp['sampleid'] = sampleid
            # temp['name'] = name
            clusterNeuronList.append(nlID.ID2List( [clusterSortedDf['index'][ii]],sampleidRange=[0,6],neuronidRange=[7,10] )[0])
            jj = ii
            if ii == len(clusterSorted)-1:
                with open((dirName+'neuronList_cluster_{:0>3d}_{:0>3d}cells.json').\
                          format(tag,len(clusterNeuronList)), 'w') as result_file:
                    json.dump(clusterNeuronList, result_file) 
                neuronvis.addNeuronByList(clusterNeuronList,mirrorToRight=True,
                                          color=colormap[colorIndex],somaColor=[(0.3,0.3,0.3)],dendriteHide=True)                
                colorIndex = (colorIndex+1) % len(colormap)
                neuronvis.addRegion(regionNameColor_s[0],regionNameColor_s[1])
                neuronvis.addRegion(regionNameColor_t1[0],regionNameColor_t1[1])
                neuronvis.addRegion(regionNameColor_t2[0],regionNameColor_t2[1])
                neuronvis.render.setLineWidth(1)
                neuronvis.render.setBackgroundColor([1,1,1])
                pngName = 'cluster_{:0>3d}_{:0>3d}cellsl_{}'.\
                            format(tag,len(clusterNeuronList),color_list[colorIndex])
                re.save3View(dirName,pngName,dist=15000,neuronvis=neuronvis)
                neuronvis.clear() 
                cellNum.append(len(clusterNeuronList))
        else:
            with open((dirName+'neuronList_cluster_{:0>3d}_{:0>3d}cells.json').\
                      format(tag,len(clusterNeuronList)), 'w') as result_file:
                json.dump(clusterNeuronList, result_file)   
            neuronvis.addNeuronByList(clusterNeuronList,mirrorToRight=True,
                                      color=colormap[colorIndex],somaColor=[(0.3,0.3,0.3)],dendriteHide=True)                
            colorIndex = (colorIndex+1) % len(colormap)
            neuronvis.addRegion(regionNameColor_s[0],regionNameColor_s[1])
            neuronvis.addRegion(regionNameColor_t1[0],regionNameColor_t1[1])
            neuronvis.addRegion(regionNameColor_t2[0],regionNameColor_t2[1])
            neuronvis.render.setLineWidth(1)
            neuronvis.render.setBackgroundColor([1,1,1])
            pngName = 'cluster_{:0>3d}_{:0>3d}cellsl_{}'.\
                        format(tag,len(clusterNeuronList),color_list[colorIndex])
            re.save3View(dirName,pngName,dist=15000,neuronvis=neuronvis)
            neuronvis.clear() 
            cellNum.append(len(clusterNeuronList))
            jj += 1
            break
neuronvis.render.closeWindow()

# In[2-1] 
with open((dirName+'neuronList_cluster_002_127cells.json'), 'r') as result_file:
    clusterNeuronList = json.load(result_file)
scenelist=[]
for file_ in clusterNeuronList:
    dic={}
    dic['sampleid']=file_['sampleid']
    dic['name']=file_['name']
    dic['mirror']=0
    scenelist.append(dic)
neuronarray = np.array(scenelist)
Scene.createScene(neuronarray, dirName+'neuronList_cluster_002_127cells.nv')

# In[3] sankey
df3 = copy.deepcopy(df2TT_)
df3[df3>0] = 1

df1_0_rm0_all = []
parent___all = []
ii = 1
ind = 0
column__ = []
nL_cluster = []
nL_id_cluster = []
for nID in df3.T.index:
    try:
        cluster__[ii]
        if cluster__[ii] == cluster__[ii-1]:
            column__.append(nID)
        else:
            column__.append(nID)
            # df1_0_rm0_clusterModality = df3[column__]
            df1_0_rm0_clusterModality = df3.iloc[:,ind:ii]
            ind = ii
            
            df_rm0 = df1_0_rm0_clusterModality[(df1_0_rm0_clusterModality.T != 0).any()]
            parent___ = parent__[(df1_0_rm0_clusterModality.T != 0).any()]
            
            df1_0_rm0_all.append(df_rm0)
            parent___all.append(parent___)
            column__ = []
    except:
        column__.append(nID)
        # df1_0_rm0_clusterModality = df3[column__]
        df1_0_rm0_clusterModality = df3.iloc[:,ind:ii]
        ind = ii
        
        df_rm0 = df1_0_rm0_clusterModality[(df1_0_rm0_clusterModality.T != 0).any()]
        parent___ = parent__[(df1_0_rm0_clusterModality.T != 0).any()]
        
        df1_0_rm0_all.append(df_rm0)
        parent___all.append(parent___)
        column__ = []
    ii += 1
    
    if not column__:
        c_ = cluster__[ii-2]
        num_ser = df_rm0.T.sum()
        num_ser = num_ser/num_ser.max()*100
        dataSum = pd.DataFrame(num_ser)
        dataSumT = dataSum.T
        dataSumT.set_index(pd.Index(['Percentage (%)']),inplace=True)
        dataSum = dataSumT.T
        dataSum['Parent area'] = parent__
        dataSum['Brain area'] = dataSum.index
        dataSum['Soma area'] = regionNameColor_s[0]
        dataSum = dataSum[dataSum['Percentage (%)']>=10]
        dataSum = dataSum.sort_values(by=['Percentage (%)','Parent area','Brain area'],ascending=False,axis = 0)
        
        fig = pex.parallel_categories(dataSum,dimensions=['Soma area','Parent area', 'Brain area'],
                        color="Percentage (%)", color_continuous_scale=pex.colors.sequential.Inferno)
        fig.write_image(dirName+'cluster{}'.format(c_)+\
                   '_st{}_{}neurons_projection_percentage_sankey.pdf'.format(st_,df_rm0.shape[1]),format='pdf')
        
        SD = sd.SankeyDiagram()
        SD.getNodes(dataSum,notValue=[3,2,1])
        SD.getLinkes(notValue=[3,1,2],value=0)
        pic = SD.pic(title='({} neurons)'.format(df_rm0.shape[1]))
        pic.render(dirName+'cluster{}'.format(c_)+\
                   '_st{}_{}neurons_projection_percentage_sankey.html'.format(st_,df_rm0.shape[1]))
        nL_id = df_rm0.T.index
        nL_ = nlID.ID2List(nL_id,sampleidRange=[0,6],neuronidRange=[7,10])
        nL_cluster.append(nL_)
        nL_id_cluster.append(nL_id)

# In[4] venn
fig1 = plt.figure(figsize=(4,3))
v = venn2( [set(nL_id_cluster[0]), set(nL_id_cluster[1])],
          set_labels = ('Cluster 1','Cluster 2'),
          set_colors=(color_list[0],color_list[1]),alpha=1.0 )
# plt.title('p = {:.3f} (Fisher exact test)'.format(p0))
plt.savefig(dirName+'venn_projection_percentage.pdf',format='pdf')

# In[5] show soma in flatmap
dirName1 = dirName+'soma_analysis/'
if not os.path.exists(dirName1):
    os.mkdir(dirName1)
    
img0 = io.imread('../resource/flatmapedge2.png')
flatmapedge = copy.deepcopy(img0)

fig = plt.figure(figsize=(1, 3))
ax1 = fig.add_subplot(1, 1, 1)

for ii in list(range(len(clusterTag)))[::-1]:
    nL_= nL_cluster[ii]
    pa.getSomaPosition(neuronList = nL_)
    somaDepth = pa.getSomaDepth()
    somaPosition = pa.somaPosition
    somaRegion = pa.somaRegion
    somaOut = pa.pointOut20    
    nList_ = pa.nList
    
    somaP_ = [];    somaP_flattened = []
    jj = 0
    for p in somaOut:
        somaP_.append(somaPosition[jj].xyz)
        somaP_flattened.append(Flatmap.map2Flatmap(flatenPara,np.array(p)*2,findNearest=True))
        jj += 1
            
    # with open((dirName1+'cluster{}_somaP_flattened.pkl').format(ii+1), 'rb') as f:
    #     somaP_, somaP_flattened, somaDepth, nList_, somaRegion, somaOut = pickle.load(f)
    for p in somaP_flattened:
         if p:
            cv2.circle(flatmapedge, (int(p[0]), int(p[1])),5,np.array(colormap[ii])*255,-1)
        
    with open((dirName1+'cluster{}_somaP_flattened.pkl').format(ii+1), 'wb') as f:
        pickle.dump((somaP_, somaP_flattened, somaDepth, nList_, somaRegion, somaOut), f)
          
    data = pd.DataFrame(somaDepth, columns=['Depth'])
    ax1 = sns.kdeplot( data=data,y='Depth',shade=None,color=colormap[ii]
                      ,label=('Cluster {} ({} neurons)').format(ii+1,len(somaDepth)) )
    # plt.scatter(-0.0008*np.ones(len(somaD_ipsi)), somaD_ipsi,c=regionColor_all_vs[ii][0],s=1)
ax1.set_ylabel("Depth ($\mu$m)")  
ax1.set_ylim([0,1250])
ax1.invert_yaxis()    
# ax1.set_xlim([-0.001,0.008])
# ax1.set_title(regionNameColor_all[ii][0]+' projecting to '+regionNameColor_t[0])
ax1.legend()
fig.savefig(dirName1+'kdeplot_soma_depth.pdf',format='pdf')
    
# fig1 = plt.figure()
# plt.imshow(flatmapedge)
plt.figure(figsize=(7.5,7.5),dpi=100,constrained_layout=False) # min(screen resolution) > 800
plt.subplots_adjust(left=0,bottom=0,right=1,top=1,wspace=1,hspace=1)
plt.imshow(flatmapedge,zorder=1)
plt.box(on=False)
plt.xticks(ticks=[])
plt.yticks(ticks=[])
plt.savefig((dirName1+'soma_flatmap.pdf'),format='pdf' )

# plt.savefig(dirName1+'soma_flatmap.png')
io.imsave(dirName1+'soma_flatmap.png',flatmapedge)
kf = KF.KDEFlatmap()
mask_ = kf.getMask(label=kf.ACA_label)
# img2 = io.imread(dirName1+'soma_flatmap.png')
# img3 = cv2.resize(img2[:750,:750,:3],[1500,1500])
img3 = copy.deepcopy(flatmapedge)
mask = copy.deepcopy(img3)
for jj in range(img3.shape[2]):
    mask[:,:,jj] = mask_
img3 = img3*mask
io.imsave(dirName1+'soma_flatmap_1.png',img3)
img4 = copy.deepcopy(img3)
mask__ = copy.deepcopy(img0)
for jj in range(img0.shape[2]):
    mask__[:,:,jj] = mask_
img4 = img4 + img0*(1-mask__)
img4[img0 == 0] = 0
io.imsave(dirName1+'soma_flatmap_2.png',img4)

# In[5-1] AP ked
fig = plt.figure(figsize=(6, 2))
ax1 = fig.add_subplot(1, 1, 1)
for ii in list(range(len(clusterTag)))[::-1]:
    with open((dirName1+'cluster{}_somaP_flattened.pkl').format(ii+1), 'rb') as f:
        somaP_, somaP_flattened, somaDepth, nList_, somaRegion, somaOut = pickle.load(f)
    data = pd.DataFrame((5472-np.array(somaP_)[:,0]), columns=['Depth'])
    ax1 = sns.kdeplot( data=data,x='Depth',shade=None,color=colormap[ii]
                      ,label=('Cluster {} ({} neurons)').format(ii+1,len(somaP_)) )
    # plt.hist(data['Depth'],bins=30)
ax1.set_xlabel("A-P ($\mu$m)")  
ax1.set_xlim([-500,2500])
ax1.invert_xaxis()    
# ax1.set_xlim([-0.001,0.008])
# ax1.set_title(regionNameColor_all[ii][0]+' projecting to '+regionNameColor_t[0])
ax1.legend()
fig.savefig(dirName1+'kdeplot_soma_AP_1.pdf',format='pdf')

# In[6] terminal in ACA_contra
dirName3 = dirName+'ACA_contra_terminal_analysis/'
if not os.path.exists(dirName3):
    os.mkdir(dirName3)
pa = copy.deepcopy(pa_0)

data = pd.DataFrame()
for ii in list(range(len(clusterTag)))[::-1]:
    with open((dirName1+'cluster{}_somaP_flattened.pkl').format(ii+1), 'rb') as f:
        somaP_, somaP_flattened, somaDepth, nList_, somaRegion, somaOut = pickle.load(f)
    endPosition = pa.getEndPosition(regionName='ACA',neuronList=nList_,side='contralateral',thresholdNum=0,mirrorToRight=True)
    end_layer = [];     layer_all = []
    for positions in endPosition:
        _, layer_ = pa.getRegionNameLayer(positions,st_level=[])
        end_layer.append(layer_)
        layer_all.extend(layer_)
    data_ = pd.DataFrame()
    data_['Layer'] = layer_all
    data_['Cluster'] = int(ii + 1)
    data = pd.concat([data,data_])

# In[6-1]
# colors_ = sns.color_palette("hsv",15)
# colors = []
# jj = 0
# for c in colors_:
#     if jj%3 == 0:
#         colors.append(c)
#     jj += 1
# jj = 0
# for c in colors_:
#     if jj%3 == 1:
#         colors.append(c)
#     jj += 1
# jj = 0
# for c in colors_:
#     if jj%3 == 2:
#         colors.append(c)
#     jj += 1

data_pct = data.groupby('Cluster')['Layer'].value_counts(normalize=True).mul(100).rename('Percent').reset_index()
data_pct = data_pct.T.sort_values(by=['Cluster','Layer'],ascending=True,axis = 1).T

layer__ = sorted(set(list(data_pct['Layer'])))
nomber = []
for L in layer__:
    nomber.append(eval(L[-1]))

colors = sns.color_palette("hsv",len(nomber))
fig1 = plt.figure(figsize=(2,3))
bottom = np.zeros(3)
for ii in data_pct.index:
    ser_ = data_pct.loc[ii]
    colorInd = nomber.index( eval(ser_['Layer'][-1]) )
    plt.bar(ser_['Cluster']-1,ser_['Percent'],bottom=bottom[int(ser_['Cluster'])-1],color=colors[colorInd],label=ser_['Layer'])
    bottom[int(ser_['Cluster'])-1] += ser_['Percent']
    
plt.legend(title='Layer')
plt.ylabel("Percentage (%)")
plt.xticks(ticks=[0,1,2],labels=["Cluster 1","Cluster 2","Cluster 3"])
fig1.savefig(dirName3+'Cluster_layer_precentage_1.pdf',format='pdf')


# In[2-1] soma slice
nrrdContext = nrrd.read('../resource/average_template_10_8bit.nrrd')
average_template = nrrdContext[0]

# In[6] load mask of brain region 
pa = copy.deepcopy(pa_0)
APList = np.asarray(range(-30,40,2))/10 # in mm

regi = regionNameColor_s[0]
br1= br.getRegion(regi)
br1.annotation()
regiMask0 = br1.readdata.astype(np.uint8) # left mask only
print('Region(left) mask of:',regi)

regi = regionNameColor_t1[0]
br1= br.getRegion(regi)
br1.annotation()
regiMask1 = br1.readdata.astype(np.uint8) # left mask only
print('Region(left) mask of:',regi)

regi = regionNameColor_t2[0]
br1= br.getRegion(regi)
br1.annotation()
regiMask2 = br1.readdata.astype(np.uint8) # left mask only
print('Region(left) mask of:',regi)

# In[6-1]
for kk in list(range(len(clusterTag)))[:]:
        
    dirName2 = dirName+'slice_soma_terminal_cluster{}/'.format(kk+1)
    if not os.path.exists(dirName2):
        os.mkdir(dirName2)
    
    with open((dirName1+'cluster{}_somaP_flattened.pkl').format(kk+1), 'rb') as f:
        somaP_, somaP_flattened, somaDepth, nList_, somaRegion, somaOut = pickle.load(f)
        
    # endP = pa.getEndPosition(regionName=[regionNameColor_t1[0],regionNameColor_t2[0]],neuronList=nList_)
    
    # xyz = []
    # for p in somaP_:
    #     if p[2] > 5700:
    #         p[2] = 11400 - p[2]
    #     xyz.append(list(np.asarray(p)/10))
    # endP_ = []
    # for points in endP:
    #     endP__ = []
    #     for p in points:
    #         endP__.append(p.xyz)
    #         p.xyz_ = copy.deepcopy(p.xyz)
    #         p.xyz_[2] = 11400 - p.xyz_[2]
    #         xyz.append(list(np.asarray(p.xyz_)/10))
    #     endP_.append(endP__)
        
    # with open((dirName2+'cluster{}_endP.pkl').format(kk+1), 'wb') as f:
    #     pickle.dump(endP_, f)
    with open((dirName2+'cluster{}_endP.pkl').format(kk+1), 'rb') as f:
        endP_ = pickle.load(f)
    
    xyz = []
    for p in somaP_:
        if p[2] > 5700:
            p[2] = 11400 - p[2]
        xyz.append(list(np.asarray(p)/10))    
    for points in endP_:
        endP__ = []
        for p in points:
            p[2] = 11400 - p[2]
            xyz.append(list(np.asarray(p)/10))
        
    # # In[6-2]
    for AP in APList:
        x = int( (-1000*AP + 5472)/10 )
        slice_ = average_template[x,:,:]
        edgeP_all = []
        c_list = [(1,1,1),(1,0.5,1),(0.5,1,0.5)]
        r_index = 0
        for regiMask in [regiMask0, regiMask1, regiMask2]:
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
            
        xyz_ = []
        for p in xyz:
            if p[0]-10 < x < p[0]+10:
                # if p[2] > 570:
                #     p[2] = 1140 - p[2]
                xyz_.append(p)
               
        if xyz_ != []:
            plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=color_list[kk],marker=',',zorder=1)
            
        # xyz_ = []
        # for p in xyz1:
        #     if p[0]-10 < x < p[0]+10:
        #         # if p[2] < 570:
        #         p[2] = 1140 - p[2]
        #         xyz_.append(p)
               
        # if xyz_ != []:
        #     # plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=regionNameColor_s[1],marker=',',zorder=1)
        #     plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=[1,1,0],marker=',',zorder=1)
        plt.box(on=False)
        plt.xticks(ticks=[])
        plt.yticks(ticks=[])
        plt.title('Bregma {:.2f} mm'.format(AP),fontsize=20)        
        fig.savefig(dirName2+regionNameColor_s[0]+'2{}_{}_soma_terminal_slice_AP_{:.2f}_mm_{}neurons.pdf'.\
                    format(regionNameColor_t1[0],regionNameColor_t2[0],AP,len(nList_)))
        fig.savefig(dirName2+regionNameColor_s[0]+'2{}_{}_soma_terminal_slice_AP_{:.2f}_mm_{}neurons.png'.\
                    format(regionNameColor_t1[0],regionNameColor_t2[0],AP,len(nList_)))
        
# In[7] load mask of brain region 
pa = copy.deepcopy(pa_0)
APList = np.asarray(range(-60,40,2))/10 # in mm

regi = regionNameColor_s[0]
br1= br.getRegion(regi)
br1.annotation()
regiMask0 = br1.readdata.astype(np.uint8) # left mask only
print('Region(left) mask of:',regi)

regi1 = 'MBmot' # for cluster 1
br1= br.getRegion(regi1)
br1.annotation()
regiMask1 = br1.readdata.astype(np.uint8) # left mask only
print('Region(left) mask of:',regi1)

regi2 = 'VIS' # for cluster 3
br1= br.getRegion(regi2)
br1.annotation()
regiMask2 = br1.readdata.astype(np.uint8) # left mask only
print('Region(left) mask of:',regi2)

# In[7-1]
kk = 1 # cluster kk+1 #_____________________________
regiMask_all = [regiMask0, regiMask2] #_____________________________
dirName2 = dirName+'slice_soma_terminalIn{}_cluster{}/'.format(regi2,kk+1) #_____________________________

if not os.path.exists(dirName2):
    os.mkdir(dirName2)

with open((dirName1+'cluster{}_somaP_flattened.pkl').format(kk+1), 'rb') as f:
    somaP_, somaP_flattened, somaDepth, nList_, somaRegion, somaOut = pickle.load(f)
    
endP = pa.getEndPosition(regionName=[regi2],neuronList=nList_) #_____________________________

xyz = []
for p in somaP_:
    if p[2] > 5700:
        p[2] = 11400 - p[2]
    xyz.append(list(np.asarray(p)/10))
endP_ = []
for points in endP:
    endP__ = []
    for p in points:
        endP__.append(p.xyz)
        p.xyz_ = copy.deepcopy(p.xyz)
        p.xyz_[2] = 11400 - p.xyz_[2]
        xyz.append(list(np.asarray(p.xyz_)/10))
    endP_.append(endP__)
    
with open((dirName2+'cluster{}_endP.pkl').format(kk+1), 'wb') as f:
    pickle.dump(endP_, f)
# with open((dirName2+'cluster{}_endP.pkl').format(kk+1), 'rb') as f:
#     endP_ = pickle.load(f)

# xyz = []
# for p in somaP_:
#     if p[2] > 5700:
#         p[2] = 11400 - p[2]
#     xyz.append(list(np.asarray(p)/10))    
# for points in endP_:
#     endP__ = []
#     for p in points:
#         p[2] = 11400 - p[2]
#         xyz.append(list(np.asarray(p)/10))

# # In[6-2]
for AP in APList:
    x = int( (-1000*AP + 5472)/10 )
    slice_ = average_template[x,:,:]
    edgeP_all = []
    c_list = [(1,1,1),(1,0.5,1),(0.5,1,0.5)]
    r_index = 0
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
        
    xyz_ = []
    for p in xyz:
        if p[0]-10 < x < p[0]+10:
            # if p[2] > 570:
            #     p[2] = 1140 - p[2]
            xyz_.append(p)
           
    if xyz_ != []:
        plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=color_list[kk],marker=',',zorder=1)
        
    plt.box(on=False)
    plt.xticks(ticks=[])
    plt.yticks(ticks=[])
    plt.title('Bregma {:.2f} mm'.format(AP),fontsize=20)        
    fig.savefig(dirName2+regionNameColor_s[0]+'2{}_{}_soma_terminal_slice_AP_{:.2f}_mm_{}neurons.pdf'.\
                format(regionNameColor_t1[0],regionNameColor_t2[0],AP,len(nList_)))
    fig.savefig(dirName2+regionNameColor_s[0]+'2{}_{}_soma_terminal_slice_AP_{:.2f}_mm_{}neurons.png'.\
                format(regionNameColor_t1[0],regionNameColor_t2[0],AP,len(nList_)))

# In[8] load mask of brain region 
nrrdContext = nrrd.read('../resource/edge_annotation_10_2017.nrrd')
edge_template = np.transpose( nrrdContext[0],axes=[2,1,0] )

pa = copy.deepcopy(pa_0)
APList = np.asarray(range(-60,40,2))/10 # in mm

regi = regionNameColor_s[0]
br1= br.getRegion(regi)
br1.annotation()
regiMask0 = br1.readdata.astype(np.uint8) # left mask only
print('Region(left) mask of:',regi)

regi1 = 'MBmot' # for cluster 1
br1= br.getRegion(regi1)
br1.annotation()
regiMask1 = br1.readdata.astype(np.uint8) # left mask only
print('Region(left) mask of:',regi1)

regi2 = 'VIS' # for cluster 3
br1= br.getRegion(regi2)
br1.annotation()
regiMask2 = br1.readdata.astype(np.uint8) # left mask only
print('Region(left) mask of:',regi2)

# In[8-1]
kk = 0 # cluster kk+1 #_____________________________
regiMask_all = [regiMask0, regiMask1] #_____________________________
dirName2 = dirName+'edge_soma_terminalIn{}_cluster{}/'.format(regi1,kk+1) #_____________________________

if not os.path.exists(dirName2):
    os.mkdir(dirName2)

with open((dirName1+'cluster{}_somaP_flattened.pkl').format(kk+1), 'rb') as f:
    somaP_, somaP_flattened, somaDepth, nList_, somaRegion, somaOut = pickle.load(f)
    
# endP = pa.getEndPosition(regionName=[regi1],neuronList=nList_) #_____________________________

# xyz = []
# for p in somaP_:
#     if p[2] > 5700:
#         p[2] = 11400 - p[2]
#     xyz.append(list(np.asarray(p)/10))
# endP_ = []
# for points in endP:
#     endP__ = []
#     for p in points:
#         endP__.append(p.xyz)
#         p.xyz_ = copy.deepcopy(p.xyz)
#         p.xyz_[2] = 11400 - p.xyz_[2]
#         xyz.append(list(np.asarray(p.xyz_)/10))
#     endP_.append(endP__)
    
# with open((dirName2+'cluster{}_endP.pkl').format(kk+1), 'wb') as f:
#     pickle.dump(endP_, f)
with open((dirName2+'cluster{}_endP.pkl').format(kk+1), 'rb') as f:
    endP_ = pickle.load(f)

xyz = []
for p in somaP_:
    if p[2] > 5700:
        p[2] = 11400 - p[2]
    xyz.append(list(np.asarray(p)/10))    
for points in endP_:
    endP__ = []
    for p in points:
        p[2] = 11400 - p[2]
        xyz.append(list(np.asarray(p)/10))

# # In[6-2]
for AP in APList:
    x = int( (-1000*AP + 5472)/10 )
    slice_ = edge_template[x,:,:]
    slice_ = 255 - slice_
    edgeP_all = []
    c_list = [(0.5,0.5,1),(1,0.5,1),(0.5,1,0.5)]
    r_index = 0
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
        
    xyz_ = []
    for p in xyz:
        if p[0]-10 < x < p[0]+10:
            # if p[2] > 570:
            #     p[2] = 1140 - p[2]
            xyz_.append(p)
           
    if xyz_ != []:
        plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=color_list[kk],marker=',',zorder=1)
        
    plt.box(on=False)
    plt.xticks(ticks=[])
    plt.yticks(ticks=[])
    plt.title('Bregma {:.2f} mm'.format(AP),fontsize=20)        
    fig.savefig(dirName2+regionNameColor_s[0]+'2{}_{}_soma_terminal_slice_AP_{:.2f}_mm_{}neurons.pdf'.\
                format(regionNameColor_t1[0],regionNameColor_t2[0],AP,len(nList_)))
    fig.savefig(dirName2+regionNameColor_s[0]+'2{}_{}_soma_terminal_slice_AP_{:.2f}_mm_{}neurons.png'.\
                format(regionNameColor_t1[0],regionNameColor_t2[0],AP,len(nList_)))


