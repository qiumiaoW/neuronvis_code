import sys
sys.path.append(r"D:/project/python/neuronVis/neuronVis")
sys.path.append(r"/Users/wxf/project/neuron-vis/neuronVis")
import json

from neuronVis import IONData as IONData 
from neuronVis.Cluster import Cluster
from neuronVis import Visual as nv

import numpy as np
from scipy.spatial import Delaunay
import matplotlib.pyplot as plt


f=open('./resource/paper1figure5list.json', encoding='gbk')
paper1figure5list=[]
paper1figure5list = json.load(f)
print(paper1figure5list)

iondata =IONData.IONData()
for neuron in paper1figure5list:
	iondata.getNeuronByID(neuron['sampleid'],neuron['name'])
# print((neuronlist))
neuronvis = nv.neuronVis()
neuronvis.addNeuronByList(paper1figure5list[1:10])
# neuronvis.addNeuronByID(paper1figure5list[100]['sampleid'],paper1figure5list[100]['name'])
# neuronvis.render.setView('posterior')
neuronvis.render.setLookAt((-10000,-10000,-10000),(0,0,0),(0,1,0))
neuronvis.render

# neuronvis.render.savepng('./resource/test2.png')
nv.app.run()
