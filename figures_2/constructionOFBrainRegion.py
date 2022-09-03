# -*- coding: utf-8 -*-
"""
Created on Wed Jul 27 13:37:33 2022

@author: Xie
"""
import sys
import os
sys.path.append(os.getcwd()+"/../neuronVis")
import IONData
import BrainRegion as BR 
import numpy as np
import nrrd
from skimage import measure
from mayavi import mlab
# from scipy.spatial.distance import pdist
# from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt


# In[0] Load brain region mask and isocortex boundary
regionNameColor = ['VIS', [1.0,0.5,0.5]]
pieceNum = 20
dirName = '../resource/'+regionNameColor[0]+'_construction/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
br = BR.BrainRegion()
br.praseJson()
br1= br.getRegion('VIS')
br1.annotation()
maskBr = br1.readdata.astype(np.uint8) 

iondata = IONData.IONData()
_,boundaryPath=iondata.getFileFromServer('isocortex_boundary_10.nrrd')
boundary,_ = nrrd.read(boundaryPath,index_order='F')

# In[1] Get superficial part from the surface
maskUp = maskBr + boundary[:,:,0:570].astype(np.uint8)
maskUp[np.where(maskUp==1)] = 0
maskUp[np.where(maskUp==2)] = 1
maskUp[np.where(maskUp>1)] = 0
maskUp20 = maskUp[0::2,0::2,0::2]
x,y,z = np.where(maskUp20==1)
A =  np.hstack((x.reshape(-1,1),y.reshape(-1,1),z.reshape(-1,1)))

vertsUp, facesUp, _, _ = measure.marching_cubes(maskUp20, 0,method='lorensen')
mlab.triangular_mesh([vert[0] for vert in vertsUp],
                        [vert[1] for vert in vertsUp],
                        [vert[2] for vert in vertsUp],
                        facesUp,color = (1,0,0))

# # In[2] Distance matrix
# distA=pdist(A,metric='euclidean')
# distB = squareform(distA)

# In[3] Kmeans cluster
kmeans = KMeans(n_clusters = pieceNum).fit(A)
clusterLabel = kmeans.labels_
clusterLabel_ = sorted(set(clusterLabel))

# In[4] show cluster
fig = plt.figure()
ax = fig.add_subplot(111, projection = '3d')
for c in clusterLabel_:
    cluster_ = A[clusterLabel==c]
    # pieceMask = np.zeros(maskUp20.shape).astype(np.uint8)
    # pieceMask[cluster_] = 1
    # verts, faces, _, _ = measure.marching_cubes(pieceMask, 0,method='lorensen')
    # mlab.triangular_mesh([vert[0] for vert in verts],
    #                         [vert[1] for vert in verts],
    #                         [vert[2] for vert in verts],
    #                         faces,color = (1,0,0))
    ax.scatter(cluster_[:,0],cluster_[:,1],cluster_[:,2],',')
ax.axis('off')
# fig.savefig(dirName+regionNameColor[0]+'_10pieces.pdf')

