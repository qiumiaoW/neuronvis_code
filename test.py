import sys,os
# sys.path.append(r"G:\\workspace\\neuron-vis/neuronVis")
# sys.path.append(r"/Users/wxf/project/neuron-vis/neuronVis")
sys.path.append(os.getcwd()+"/neuronVis")
sys.path.append('G:/DATA/spinal_projection_neurons/gitee/neuron-vis/neuronVis')


import IONData as IONData 
import Cluster
import Visual as nv
import SwcLoader
import numpy as np
from scipy.spatial import Delaunay
import matplotlib.pyplot as plt


iondata =IONData.IONData()
neuronlist=iondata.getNeuronListBySampleID('sample')
iondata.getNeuronByID(neuronlist[100]['sampleid'],neuronlist[100]['name'])
# print(neuronlist)
neuronvis = nv.neuronVis()
neuronvis.addNeuron('./resource/033.swc')
neuronvis.addNeuronByID('sample','AA0101.swc')
neuronvis.addNeuronByList(neuronlist[1:100])
neuronvis.addNeuronByID(neuronlist[100]['sampleid'],neuronlist[100]['name'])
# neuronvis.render.setView('posterior')
neuronvis.render.setLookAt((-10000,-10000,-10000),(0,0,0),(0,1,0))
neuronvis.render

# neuronvis.render.savepng('./resource/test2.png')
nv.app.run()
print("test merge")
# cluster= Cluster()
# cluster.fcluster(neuronlist)
# cluster.cluster
# plt.xticks(fontsize=6,rotation = 30, ha = 'right')
# plt.show()

