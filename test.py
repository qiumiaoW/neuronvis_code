import sys
sys.path.append(r"D:/project/python/neuronVis/neuronVis")
sys.path.append(r"/Users/wxf/project/neuron-vis/neuronVis")


from neuronVis import IONData as IONData 
from neuronVis.Cluster import Cluster
from neuronVis import Visual as nv

import numpy as np
from scipy.spatial import Delaunay
import matplotlib.pyplot as plt



iondata =IONData.IONData()
neuronlist=iondata.getNeuronListBySomaRegion('STN')
print(neuronlist)
neuronvis = nv.neuronVis()
neuronvis.addNeuronByList(neuronlist[1:5])
# neuronvis.render.setView('posterior')
neuronvis.render.setLookAt((-10000,-10000,-10000),(0,0,0),(0,-1,0))
neuronvis.render
neuronvis.render.savepng('./resource/test2.png')


cluster= Cluster()
cluster.fcluster(neuronlist)
cluster.cluster
plt.xticks(fontsize=6,rotation = 30, ha = 'right')
plt.show()

