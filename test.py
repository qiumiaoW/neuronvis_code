import sys,os,inspect

if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)

sys.path.append(CURRENT_FILE_PATH+"/neuronVis")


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
# neuronvis.addNeuron('./resource/033.swc')
neuronvis.addNeuronByID('sample','AA0002.swc')
# neuronvis.addNeuronByList(neuronlist[1:100])
# neuronvis.addNeuronByID(neuronlist[100]['sampleid'],neuronlist[100]['name'])
neuronvis.render.setView('posterior')
# neuronvis.render.setLookAt((-10000,-10000,-10000),(0,0,0),(0,1,0))

# ne
# uronvis.render.savepng('./resource/test2.png')
neuronvis.render.run()
# print("test merge")
# cluster= Cluster()
# cluster.fcluster(neuronlist)
# cluster.cluster
# plt.xticks(fontsize=6,rotation = 30, ha = 'right')
# plt.show()

