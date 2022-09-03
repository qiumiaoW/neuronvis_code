# -*- coding: utf-8 -*-
"""
Created on Thu Jul  7 09:09:48 2022

@author: Xie
"""

import sys
import copy
import os
sys.path.append(os.getcwd()+"/../neuronVis")
import json
import IONData
import Flatmap
import BoundLaplace
import nrrd
import numpy as np
import matplotlib.pyplot as plt
from NeuronProcess import UpSampleFromNeuronTree as US


layer = [120, 400, 570, 850, 1200] # in micron, SS results employing ../neuronVis/LayerThickness.py
layerName = ['L1','L2/3','L4','L5','L6']

iondata = IONData.IONData()

flatenPara=Flatmap.createSurfaceGraph()

res,gridpath = iondata.getFileFromServer("boundlaplace20.nrrd")
grid,header = nrrd.read(gridpath)

# resRelaxation,RelaxationPath=iondata.getFileFromServer('boundlaplaceout20.nrrd')
# relaxation,relaxationheader = nrrd.read(RelaxationPath)

resdv0,dv0Path=iondata.getFileFromServer('dv0.nrrd')
dv0,dv0header = nrrd.read(dv0Path)
resdv1,dv1Path=iondata.getFileFromServer('dv1.nrrd')
dv1,dv1header = nrrd.read(dv1Path)
resdv2,dv2Path=iondata.getFileFromServer('dv2.nrrd')
dv2,dv2header = nrrd.read(dv2Path)

dv0=dv0.astype(np.float32)/1000-1
dv1=dv1.astype(np.float32)/1000-1
dv2=dv2.astype(np.float32)/1000-1

# In[0]
fnameList = ['cluster_000','cluster_001','cluster_002','cluster_003','cluster_004',
             'cluster_005','cluster_006','cluster_007','cluster_008','cluster_009',
             'cluster_010','cluster_011']
for fname in [fnameList[0]]:
    with open('../resource/SS_clusterEuclidean/SS_neuronList_'+fname+'.json', 'r') as result_file:
        neuronList = json.load(result_file)
    neuron1 = neuronList[0]
    # In[1] get point in axon
    tree = iondata.getNeuronTreeByID(neuron1['sampleid'],neuron1['name'])
    # newTree = US(tree,20)
    fig = plt.figure()
    ax = plt.axes()
    soma = []
    for edge in tree.edges:
        point = []
        for ii in range(0,len(edge.data),10):
            p = edge.data[ii]
            z =float(p.z)/20
            if z > 285:
                z = 570 - z
            point.append([float(p.x)/20, float(p.y)/20, z])
        
        # In[2] depth of point
            
        out=BoundLaplace.ComputeStreamlines(copy.deepcopy(grid),copy.deepcopy(dv0),copy.deepcopy(dv1),
                                            copy.deepcopy(dv2),copy.deepcopy(point))
        
        newPoint = []
        ii = 0
        for p in out:
            depth = p[0]*20
            if depth != 0:
                newPoint.append([point[ii][0],depth,point[ii][2]])
            ii += 1
        if newPoint == []:
            if soma == []:
                break
            else:
                continue
        # In[3] 2D plot of neuron in isocortex
        ax.plot(np.array(newPoint)[:,0],np.array(newPoint)[:,1],ls='-',c='k',zorder=0)
        if soma == []:
            soma = newPoint[0]
    if soma ==[]:
        continue
    ax.scatter(np.array(soma)[0],np.array(soma)[1],s=50,c='r',alpha=0.6,zorder=1)
    ax.invert_yaxis() 
    plt.xticks(ticks=[])
    plt.yticks(ticks=[])
    # plt.yticks(layer,layerName)
    # ax.set_yticks(layer)
    # ax.set_yticlabels(layerName)
    plt.box(on=False)
    plt.show()
    
    # In[4] layer shade
    fontsize = 10
    ii = 0
    ymin = 0
    tx = ax.get_xlim()[0]*1.04 + ax.get_xlim()[1]*(-0.04)
    
    for ln in layerName:
        ymax = layer[ii]
        ymean = (ymin + ymax) / 2    
        if (ii % 2) == 0:
            ax.axhspan(ymin, ymax, color='grey', alpha=0.4, linewidth=0)
        else:
            ax.axhspan(ymin, ymax, color='grey', alpha=0.1, linewidth=0)
        if fontsize>0:
            ax.text(tx, ymean, ln, fontdict={'va':'center', 'ha':'right', 'fontsize':fontsize})    
        ymin = ymax
        ii += 1
    # In[5] save fig
    # fig.savefig('../resource/SS_clusterEuclidean/'+fname+'demoNeuron_2.pdf')
    # print(fname)

# In[5] 
# fig = plt.figure()
# ax = plt.axes()
# soma = False
# pp = []
# for edge in tree.edges:
#     point = []
#     for p in edge:
#         point.append([p.x, p.y, p.z])
#         if soma == False:
#             ax.scatter(p.x,p.y,s=50,c='r',alpha=0.6,zorder=1)
#             soma = True
#             soma = [p.x, p.y, p.z]        
#         pp.append([p.x, p.y, p.z])
        
#     ax.plot(np.array(point)[:,0],np.array(point)[:,1],ls='-',c='k',zorder=0)
# plt.xticks(ticks=[])
# plt.yticks(ticks=[])
# plt.box(on=False)    
# ax.invert_yaxis() 
# plt.show()
# # fig.savefig('../resource/SS_clusterEuclidean/'+fname+'demoNeuron_rawXY.pdf')

# In[]
# pp = []
# for xx in range(4000,6000,10):
#     pp.append([float(xx)/20,200,float(xx)/60])
    
# out=BoundLaplace.ComputeStreamlines(copy.deepcopy(grid),copy.deepcopy(dv0),copy.deepcopy(dv1),
#                                     copy.deepcopy(dv2),copy.deepcopy(pp))

# newPoint = []
# oldPoint = []
# ii = 0
# for p in out:
#     depth = p[0]
#     if depth != 0:
#         newPoint.append([pp[ii][0],depth,pp[ii][2]])
#         oldPoint.append([pp[ii][0],pp[ii][1],pp[ii][2]])
#     ii += 1
    
# fig = plt.figure()
# ax = plt.axes()    
# ax.plot(np.array(newPoint)[:,0],np.array(newPoint)[:,1],ls='-',c='k',zorder=0)   
# ax.plot(np.array(oldPoint)[:,0],np.array(oldPoint)[:,1],ls='-',c='r',zorder=1)      
# ax.invert_yaxis()     

# fig.savefig('../resource/SS_clusterEuclidean/'+'testLine.pdf') 

# In[]
# import numpy as np
# from scipy.interpolate import interpn
# arr = np.random.random((3,3,3))
# x1 = np.array([0, 1, 2])
# x2 = np.array([0, 10, 20])
# x3 = np.array([0, 10, 20])
# points = (x1, x2, x3)

# xi = (0.1, 9, 19)
# result = interpn(points, arr, xi)

# # In[]
# import numpy as np 
# from scipy.interpolate import griddata

# def func(x, y, z):
#     return x*(1-x)*np.cos(4*np.pi*x) * (np.sin(4*np.pi*y**2)**2)*z

# points = np.random.rand(10, 3)#实际点坐标
# values = func(points[:,0], points[:,1],points[:,2])#实际点的值

# xi = np.array([2, 3, 4])
# grid_z0 = griddata(points, values, xi, method='nearest')#插值计算，计算出插值点的值