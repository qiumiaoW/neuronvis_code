# -*- coding: utf-8 -*-
"""
Created on Thu Mar  7 10:49:54 2024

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
import Visual as nv
import GeometryAdapter
import BrainRegion as BR 
br = BR.BrainRegion()
br.praseJson()
br.annotation()
annot = br.readdata
import cv2
import tifffile as tiff


def find_str(text, char):
    positions = []
    for i in range(len(text)):
        if text[i] == char:
            positions.append(i)
    return positions

def dist_2(p1,p2):
    return ( (p1[0]-p2[0])**2 + (p1[1]-p2[1])**2 )**0.5
# In[0] load csv
f = "F:/xtr/input/233771-MOUSE-008/ch1/cellsall.csv"
data0Ch1 = pd.read_csv(f)
f = "F:/xtr/input/233771-MOUSE-008/ch1/trans_axisall.csv"
dataCh1 = pd.read_csv(f)

dataCh1['size'] = 0
for ii in data0Ch1.index:
    text_ = data0Ch1.iloc[ii,0]
    p_ = find_str(text_,'#')
    size = float(text_[p_[2]+1:p_[3]])
    dataCh1['size'][ii] = size

f = "F:/xtr/input/233771-MOUSE-008/ch2/cellsall.csv"
data0Ch2 = pd.read_csv(f)
f = "F:/xtr/input/233771-MOUSE-008/ch2/trans_axis.csv"
dataCh2 = pd.read_csv(f)

dataCh2['size'] = 0
for ii in data0Ch2.index:
    text_ = data0Ch2.iloc[ii,0]
    p_ = find_str(text_,'#')
    size = float(text_[p_[2]+1:p_[3]])
    dataCh2['size'][ii] = size
# In[0-1] threshold size
size_thres = [10, 10000000]
mid_z = 570
resolution = 20
dist_thres = 20

dataCh1T = dataCh1.T
dataCh1T.set_index(pd.Index(['z','y','x','size']),inplace=True, drop=True)
dataCh1 = dataCh1T.T

data1Ch1 = dataCh1[ dataCh1['size']>size_thres[0] ]
data2Ch1 = data1Ch1[ data1Ch1['size']<size_thres[1] ]

data2Ch1['x'] = data2Ch1['x']*25
data2Ch1['y'] = data2Ch1['y']*25
data2Ch1['z'] = data2Ch1['z']*25

dataCh2T = dataCh2.T
dataCh2T.set_index(pd.Index(['z','y','x','size']),inplace=True, drop=True)
dataCh2 = dataCh2T.T

data1Ch2 = dataCh2[ dataCh2['size']>size_thres[0] ]
data2Ch2 = data1Ch2[ data1Ch2['size']<size_thres[1] ]

data2Ch2['x'] = data2Ch2['x']*25
data2Ch2['y'] = data2Ch2['y']*25
data2Ch2['z'] = data2Ch2['z']*25

# In[1] show CH1 cells in 3D brain
point_color = [0,0.5,0]
neuronvis = nv.neuronVis((800,600))
neuronvis.addRegion('TH',[0,0,0])
neuronvis.addRegion('VISa',[0,0,0])
neuronvis.addRegion('VISrl',[0,0,0])
neuronvis.addRegion('SS',[1,0.5,1])
neuronvis.addRegion('VIS',[0.5,1,0.5])
neuronvis.addRegion('AUD',[0.5,0.5,1])
ga = GeometryAdapter.GeometryAdapter()
ga.geometry.drawModel='points'
count = 0
pCh1 = []
indCh1 = []
pResampleCh1 = []
for ii in data2Ch1.index:
    p = [int(data2Ch1['x'][ii]),int(data2Ch1['y'][ii]),int(data2Ch1['z'][ii])]
    p10 = [int(p[0]/10),int(p[1]/10),int(p[2]/10)]
    if p10[2] > mid_z:
        p10[2] = mid_z*2 - p10[2]
    if p10[0] < annot.shape[0] and p10[1] < annot.shape[1] and p10[2] < annot.shape[2] \
        and p10[0] > 0 and p10[1] > 0 and p10[2] > 0:
        if annot[p10[0],p10[1],p10[2]]:
            ga.geometry.addPoint( p, point_color )
            ga.geometry.addIndex(count)
            count += 1
            pCh1.append(p)
            indCh1.append(ii)
            pResampleCh1.append([int(p[0]/resolution),int(p[1]/resolution),int(p[2]/resolution)])

neuronvis.render.addGeometry(ga.geometry)
neuronvis.render.setPointSize(2)
neuronvis.render.setBackgroundColor([1,1,1])
neuronvis.render.run()
neuronvis.render.closeWindow()

# In[2] show CH2 cells in 3D brain
idList = pa_0.getSubRegionId('PTLp')
point_color = [0.5,0,0.5]
neuronvis = nv.neuronVis((800,600))
neuronvis.addRegion('VISa',[0,0,0])
neuronvis.addRegion('VISrl',[0,0,0])
neuronvis.addRegion('SS',[1,0.5,1])
neuronvis.addRegion('VIS',[0.5,1,0.5])
neuronvis.addRegion('AUD',[0.5,0.5,1])
ga = GeometryAdapter.GeometryAdapter()
ga.geometry.drawModel='points'
count = 0
pCh2 = []
indCh2 = []
for ii in data2Ch2.index:
    p = [int(data2Ch2['x'][ii]),int(data2Ch2['y'][ii]),int(data2Ch2['z'][ii])]
    p10 = [int(p[0]/10),int(p[1]/10),int(p[2]/10)]
    if p10[2] > mid_z:
        p10[2] = mid_z*2 - p10[2]
    if p10[0] < annot.shape[0] and p10[1] < annot.shape[1] and p10[2] < annot.shape[2] \
        and p10[0] > 0 and p10[1] > 0 and p10[2] > 0:
        if annot[p10[0],p10[1],p10[2]] in idList:
            pResample = [int(p[0]/resolution),int(p[1]/resolution),int(p[2]/resolution)]
            if pResample in pResampleCh1:
                ga.geometry.addPoint( p, point_color )
                ga.geometry.addIndex(count)
                count += 1
                pCh2.append(p)
                indCh2.append(ii)

neuronvis.render.addGeometry(ga.geometry)
neuronvis.render.setPointSize(2)
neuronvis.render.setBackgroundColor([1,1,1])
neuronvis.render.run()
neuronvis.render.closeWindow()

# In[3] show CH1 cells in raw slice
path_ch1 = 'F:/xtr/input/233771-MOUSE-008-images/CH1_resample/resample_1um/'
path_ch2 = 'F:/xtr/input/233771-MOUSE-008-images/CH2_resample/resample_1um/'
dfCh1 = pd.DataFrame(pCh1)
dfCh1.set_index(pd.Index(indCh1),inplace=True, drop=True)
dfCh1['x0'] = 0
dfCh1['y0'] = 0
dfCh1['slice'] = 0
for ii in indCh1:
    text_ = data0Ch1.iloc[ii,0]
    p_ = find_str(text_,'#')
    x0 = int(text_[0:p_[0]])
    dfCh1['x0'][ii] = x0
    y0 = int(text_[p_[0]+1:p_[1]])
    dfCh1['y0'][ii] = y0
    slice_ = int(text_[p_[1]+1:p_[2]])
    dfCh1['slice'][ii] = slice_

dfCh1T = dfCh1.T
dfCh1T.set_index(pd.Index(['x','y','z','x0','y0','slice']),inplace=True, drop=True)
dfCh1 = dfCh1T.T

dfCh1 = dfCh1.sort_values(by='slice')

# # In[3-1]
# slice_set = dfCh1['slice'].unique()

# ii_all = []
# pResample_this = []
# ii_this = []
# jj = 1
# for slice_ in slice_set[1:]:
#     ind_before = dfCh1.loc[dfCh1['slice']==slice_set[jj-1]].index
#     ind_ = dfCh1.loc[dfCh1['slice']==slice_set[jj]].index
#     if pResample_this:
#         pResample_before = pResample_this
#         ii_before = ii_this
#     else:
#         pResample_before = []
#         ii_before = []
#         for ii in ind_before:
#             p = [dfCh1['x0'][ii],dfCh1['y0'][ii]]
#             pResample = [int(p[0]/resolution),int(p[1]/resolution)]
#             if pResample not in pResample_before:
#                 pResample_before.append(pResample)
#                 ii_before.append(ii)
#         ii_all.extend(ii_before)
#     pResample_this = []
#     ii_this = []
#     for ii in ind_:
#         p = [dfCh1['x0'][ii],dfCh1['y0'][ii]]
#         pResample = [int(p[0]/resolution),int(p[1]/resolution)]
#         if pResample not in pResample_before and pResample not in pResample_this:
#             pResample_this.append(pResample)
#             ii_this.append(ii)
#     ii_all.extend(ii_this)
#     jj += 1

# dfCh1_1 = dfCh1.loc[ii_all]

# In[3-1]
slice_set = dfCh1['slice'].unique()

tag_ = 0
ii_all = []
jj = 1
for slice_ in slice_set[1:]:
    ind_this = dfCh1.loc[dfCh1['slice']==slice_set[jj]].index
    ind_before = dfCh1.loc[dfCh1['slice']==slice_set[jj-1]].index
    p_this = []
    ii_this = []
    for ii in ind_this:
        p = [dfCh1['x0'][ii],dfCh1['y0'][ii]]
        if p_this:
            for p0 in p_this:
                if dist_2(p0, p) < dist_thres:
                    tag_ = 1
                    break
        if tag_ == 0:
            p_this.append(p)
            ii_this.append(ii)
        else:
            tag_ = 0
            
    p_before = p_this
    ii_before = []
    for ii in ind_before:
        p = [dfCh1['x0'][ii],dfCh1['y0'][ii]]
        if p_before:
            for p0 in p_before:
                if dist_2(p0, p) < dist_thres:
                    tag_ = 1
                    break
        if tag_ == 0:
            p_before.append(p)
            ii_before.append(ii)
        else:
            tag_ = 0
    ii_all.extend(ii_before)    
    jj += 1

dfCh1_1 = dfCh1.loc[ii_all]
# In[3-2]
dfCh1_1 = copy.deepcopy(dfCh1)
for slice_ in dfCh1_1['slice'].unique():
    tifName = path_ch1+'233771_{:0>5d}_CH1_resample.tif'.format(slice_)
    tif_this = tiff.imread(tifName)
    
    tifName = path_ch1+'233771_{:0>5d}_CH1_resample.tif'.format(slice_-1)
    tif_before = tiff.imread(tifName)
    tifName = path_ch1+'233771_{:0>5d}_CH1_resample.tif'.format(slice_+1)
    tif_after = tiff.imread(tifName)
    
    tif_ = np.max(np.array([tif_before,tif_this,tif_after]),axis=0)
    
    # slice_ = 657
    ind_ = dfCh1_1.loc[dfCh1_1['slice']==slice_].index
    fig1 = plt.figure()
    plt.imshow(tif_,cmap='gray',vmin=5,vmax=100,zorder=0)
    plt.scatter(dfCh1['x0'][ind_],dfCh1['y0'][ind_],s=10,c=[(0,1,0)],zorder=2)
    
    ind_ = dfCh1_1.loc[dfCh1_1['slice']==slice_-1].index
    plt.scatter(dfCh1['x0'][ind_],dfCh1['y0'][ind_],s=10,c=[(1,0,1)],zorder=1)
    ind_ = dfCh1_1.loc[dfCh1_1['slice']==slice_+1].index
    plt.scatter(dfCh1['x0'][ind_],dfCh1['y0'][ind_],s=10,c=[(0,1,1)],zorder=3)
    
    # ind_ = dfCh1_1.loc[dfCh1_1['slice']==slice_-2].index
    # plt.scatter(dfCh1['x0'][ind_],dfCh1['y0'][ind_],s=10,c=[(1,0,1)],zorder=1)
    # ind_ = dfCh1_1.loc[dfCh1_1['slice']==slice_+2].index
    # plt.scatter(dfCh1['x0'][ind_],dfCh1['y0'][ind_],s=10,c=[(0,1,1)],zorder=3)
    
    plt.box(on=False)
    plt.xticks(ticks=[])
    plt.yticks(ticks=[])















