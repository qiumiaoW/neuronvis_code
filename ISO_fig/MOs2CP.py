# -*- coding: utf-8 -*-
"""
Created on Fri Oct 14 15:50:02 2022

@author: trxie
"""

import sys,os,inspect
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")
import ProjectionAna as PA
import numpy as np
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
import seaborn as sns
import matplotlib.pyplot as plt
import Visual as nv
import nrrd


pa = PA.ProjectionAna()

regionNameColor_s = pa.setSourceRegion('MOs',color = [1, 0, 1])
regionNameColor_t = pa.setTargetRegion('CP',color = [0, 1, 0])
prop_='project'
thres_length = 0

dirName = '../resource/'+regionNameColor_s[0]+'_2_'+regionNameColor_t[0]+'/'
if not os.path.exists(dirName):
    os.mkdir(dirName)

# In[0]
# AP2x[-1000*float(p['B'])+5472], DV2y[1000*float(p['D'])], ML2z[float(p['L'])*1000+5700]
B1 = 1.7; B2 = 1.0; L1 = -1.2; L2 = 1.2; # in mm, from bregma
x1 = (-1000*float(B1)+5472) # in um
x2 = (-1000*float(B2)+5472)
z1 = (float(L1)*1000+5700)
z2 = (float(L2)*1000+5700)
lim = [[x1,0,z1],[x2,8000,z2]] # [[0,0,0],[13200,8000,11400]]
neuronList = pa.getNeuronList(prop_=prop_,checkSwc=False,side='ipsi',thresholdNum=0,somaLim=lim)

# In[1]
subbrUnique,parentbrUnique = pa.getTargetRegion(neuronList=neuronList,st_level=6,root='root',higherLevel=False)
df = pa.getTargetProperty(neuronList=neuronList, prop_=prop_)  

# In[1-1]
parent_ = pa.parent_
parent__ = parent_.loc[~(df<=thres_length).all(axis=1)]
ndf = df.loc[~(df<=thres_length).all(axis=1),:]
ndf = (np.log2(ndf+1))
neuronIDList = list(ndf)

# In[1-2]
g = sns.clustermap(ndf, fmt="d", metric='euclidean', method='ward', cmap='plasma',
                   xticklabels=False, yticklabels=True, row_cluster=False, col_cluster=True)
fig = g.fig
fig.savefig(dirName+'cluster_heatmap.pdf',format='pdf')
fig.savefig(dirName+'cluster_heatmap.png')

# In[2] show neuron
neuronvis = nv.neuronVis((800,600))
neuronvis.addNeuronByList(neuronList,mirrorToRight=True,somaColor=[(1,1,1)],somaHide=False,dendriteHide=True)
neuronvis.render.setLineWidth(1)
neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
neuronvis.render.savepng((dirName+regionNameColor_s[0]+'_num{:0>3d}_dorsal.png').format(len(neuronList)))
neuronvis.render.setLookAt(eye=(0,0,20000),center=(0,0,0),up=(-1,0,0)) # left
neuronvis.render.savepng((dirName+regionNameColor_s[0]+'_num{:0>3d}_right.png').format(len(neuronList)))
neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
neuronvis.render.savepng((dirName+regionNameColor_s[0]+'_num{:0>3d}_posterior.png').format(len(neuronList)))
neuronvis.clear()
neuronvis.addNeuronByList(neuronList,mirrorToRight=True,somaHide=False,dendriteHide=True,axonHide=True)
neuronvis.addRegion(regionNameColor_s[0],regionNameColor_s[1])
neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
neuronvis.render.savepng((dirName+regionNameColor_s[0]+'_soma_num{:0>3d}_dorsal.png').format(len(neuronList)))
neuronvis.render.setLookAt(eye=(0,0,20000),center=(0,0,0),up=(-1,0,0)) # left
neuronvis.render.savepng((dirName+regionNameColor_s[0]+'_soma_num{:0>3d}_right.png').format(len(neuronList)))
neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
neuronvis.render.savepng((dirName+regionNameColor_s[0]+'_soma_num{:0>3d}_posterior.png').format(len(neuronList)))
neuronvis.render.closeWindow()

# In[3] soma depth
somaP,_ = pa.getSomaPosition(neuronList)
somaD = pa.getSomaDepth()
endP = pa.getEndPosition(regionName='root',neuronList=neuronList)

# In[3-1]
fig1 = plt.figure()
ax1 = fig1.add_subplot(1, 1, 1)  
# ax1 = sns.kdeplot(data=data,x='Volume')
ax1 = sns.histplot(y=somaD,bins=15,kde=True,shrink=1)
ax1.set_ylabel("Depth ($\mu$m)")  
ax1.set_ylim([0,1400])
ax1.invert_yaxis()    

# In[3] layer shade
layer = [125, 388, 870, 1390] # in micron, MOs results employing ../neuronVis/LayerThickness.py
layerName = ['L1','L2/3','L5','L6']
fontsize = 10
ii = 0
ymin = 0
tx1 = ax1.get_xlim()[1]*(1.05)
# tx2 = ax2.get_xlim()[1]*(1.05)

for ln in layerName:
    ymax = layer[ii]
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

plt.savefig(dirName+regionNameColor_s[0]+'_soma_depth.pdf',format='pdf')
plt.savefig(dirName+regionNameColor_s[0]+'_soma_depth.png')

# In[4]
nrrdContext = nrrd.read('../resource/average_template_10_8bit.nrrd')
average_template = nrrdContext[0]

# In[8-1]
xyz = []
for points in endP:
    for p in points:
        xyz.append(list(np.asarray(p.xyz)/10))
# APList = [-0.58, -0.70, -0.94, -1.22, -1.46, -1.7, -1.94, -2.18, -2.3] # in mm
APList = np.asarray(range(-15,8))*0.5# in mm
# fig = plt.figure(figsize=(1.5, 3), dpi=300)
ii = 1
for AP in APList:
    x = int( (-1000*AP + 5472)/10 )
    slice_ = average_template[x,:,:]
    xyz_ = []
    for p in xyz:
        if p[0]-10 < x < p[0]+10:
            # if p[2] < 570:
            #     p[2] = 1140 - p[2]
            xyz_.append(p)
       
    fig = plt.figure()
    # ax = fig.add_subplot(4, 2, ii) 
    ax = plt.imshow(slice_,cmap='gray',vmin=0,vmax=255,zorder=0)
    if xyz_ != []:
        plt.scatter(np.asarray(xyz_)[:,2],np.asarray(xyz_)[:,1],s=2,c=[(1,0,1)],marker=',',zorder=1)
    plt.box(on=False)
    plt.xticks(ticks=[])
    plt.yticks(ticks=[])
    plt.title('Bregma {:.2f} mm'.format(AP),fontsize=20)
    ii += 1
    fig.savefig(dirName+regionNameColor_s[0]+'_slice_AP_{:.2f}_mm_2.pdf'.format(AP))
    fig.savefig(dirName+regionNameColor_s[0]+'_slice_AP_{:.2f}_mm_2.png'.format(AP))


