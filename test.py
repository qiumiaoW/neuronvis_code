import sys
sys.path.append(r"D:/project/python/neuronVis/neuronVis")
sys.path.append(r"/Users/wxf/project/neuron-vis/neuronVis")


from neuronVis import IONData as IONData 
from neuronVis.Cluster import Cluster
import numpy as np
from scipy.spatial import Delaunay
import matplotlib.pyplot as plt

iondata =IONData.IONData()
neuronlist=iondata.getNeuronListBySomaRegion('STN')

cluster= Cluster()
cluster.fcluster(neuronlist)
cluster.cluster
plt.xticks(fontsize=6,rotation = 30, ha = 'right')
plt.show()

