# -*- coding: utf-8 -*-
"""
Created on Wed Jul  6 20:54:18 2022

@author: Xie
"""

import sys,copy,os,inspect
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")
import BrainRegion as BR 
import RegionProcess
import IONData
import nrrd
import numpy as np
import Flatmap
import BoundLaplace
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import json


# iondata=IONData.IONData()
# res,filepath = iondata.getAnnotation()
# annotation, option = nrrd.read(filepath)
# index = np.where(annotation == br1.ID)
# regionList = ['SSp-n', 'SSp-bfd', 'SSp-ll', 'SSp-m', 'SSp-ul', 'SSp-tr', 'SSp-un', 'SSs']
regionList = ['MOs']
dirName = "../resource/layerThickness/MOs/"
if not os.path.exists(dirName):
    os.mkdir(dirName)
# In[1] get intersection face
fileName1 =  '1'
fileName2 =  '2/3'
# fileName =  fileName1+'_2_'+fileName2
fileName =  fileName1+'_2_'+'2and3'
br = BR.BrainRegion()
br.praseJson()
points = []
for region in regionList:    
    br1= br.getRegion(region+fileName1)
    # br1.annotation()
    br2= br.getRegion(region+fileName2)
    point = RegionProcess.getIntersectionFacePoints(br1, br2)
    points.append(point)
    
# In[1-1]
# image_br = np.zeros([132, 80, 57])
# for p in points[0]:
#     p = [int(i) for i in np.divide(p, 100)]
#     image_br[p[0]][p[1]][p[2]] = 1
    
# nrrd.write('../resource/SSs6bintersectionFace_100.nrrd',image_br)
# In[2] get depth of the intersection face   
pointDepth_all = []
for jj in range(len(points)):
    point =[]
    for p in points[jj]:
        z =float(p[2])/20
        if z > 285:
            z = 570 - z
        point.append([float(p[0])/20,float(p[1])/20,z])
    
    flatenPara=Flatmap.createSurfaceGraph()
    iondata = IONData.IONData()
    
    res,gridpath = iondata.getFileFromServer("boundlaplace20.nrrd")
    grid,header = nrrd.read(gridpath)
    
    resRelaxation,RelaxationPath=iondata.getFileFromServer('boundlaplaceout20.nrrd')
    relaxation,relaxationheader = nrrd.read(RelaxationPath)
    
    resdv0,dv0Path=iondata.getFileFromServer('dv0.nrrd')
    dv0,dv0header = nrrd.read(dv0Path)
    resdv1,dv1Path=iondata.getFileFromServer('dv1.nrrd')
    dv1,dv1header = nrrd.read(dv1Path)
    resdv2,dv2Path=iondata.getFileFromServer('dv2.nrrd')
    dv2,dv2header = nrrd.read(dv2Path)
    
    dv0=dv0.astype(np.float32)/1000-1
    dv1=dv1.astype(np.float32)/1000-1
    dv2=dv2.astype(np.float32)/1000-1
    
    out=BoundLaplace.ComputeStreamlines(grid,dv0,dv1,dv2,point)
    
    pointDepth = []
    ii = 0
    for p in out:
        pointDepth.append(out[ii][0]*20)
        ii += 1
    pointDepth_all.append(pointDepth)
    # deapth_ = np.mean(np.array(pointDepth))
with open(dirName+fileName+'.json', 'w') as result_file:
    json.dump(pointDepth_all,result_file)
# In[3] histogram of pointDepth   
with open(dirName+fileName+'.json', 'r') as result_file:
    pointDepth_all = json.load(result_file)
    
fig = plt.figure()
ax = fig.add_subplot(1,1,1)
for pointDepth in pointDepth_all:
    pointDepth_ = []
    for item_ in pointDepth:
        if item_ != 0:
            pointDepth_.append(item_) 
    data = pd.DataFrame(pointDepth_, columns=['Depth'])
    ax = sns.kdeplot(data=data,y='Depth',legend=True)
ax.invert_yaxis() 
ax.legend(regionList)

fig.savefig(dirName+fileName+'.png')

with open(dirName+fileName+'.json', 'w') as result_file:
    json.dump(pointDepth_all, result_file)

depthMean = {}
depth_ = []
ii = 0
for pointDepth in pointDepth_all:
    pointDepth_ = []
    for item_ in pointDepth:
        if item_ != 0:
            pointDepth_.append(item_)
    depth_.append(np.mean(np.array(pointDepth_)))
    depthMean[regionList[ii]+'_'+fileName[:]] = depth_[ii]
    ii += 1
depthMean[fileName+'_all'] = (np.mean(np.array(depth_)))
    
with open(dirName+fileName+'_mean.json', 'w') as result_file:
    json.dump(depthMean, result_file)   
    
# # In[]
# import json
# dirName = "../resource/layerThickness/SS/"
# fileName =  'SS1_2_mean'   

# with open(dirName+fileName+'.json', 'r') as result_file:
#     depthMean = json.load(result_file)
    
print('depthMean:',depthMean)
    
    
    
    
    
    
    
    