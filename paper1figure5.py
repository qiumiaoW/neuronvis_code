import sys,copy
sys.path.append(r"D:/project/python/neuronVis/neuronVis")
sys.path.append(r"/Users/wxf/project/neuron-vis/neuronVis")
import json

from neuronVis import IONData as IONData 
from neuronVis import BrainRegion as BR 
from neuronVis.Cluster import Cluster
from neuronVis import Visual as nv

import numpy as np
from scipy.spatial import Delaunay
import matplotlib.pyplot as plt


f=open('./resource/paper1figure5list.json', encoding='gbk')
paper1figure5list=[]
paper1figure5list = json.load(f)
# print(paper1figure5list)

layer2_3list=[]
layer5list=[]
layer6list=[]
for neuron in paper1figure5list:
	if '2/3' in neuron['region']:
		layer2_3list.append(neuron)
	if '5' in neuron['region']:
		layer5list.append(neuron)
	if '6' in neuron['region']:
		layer6list.append(neuron)

print((layer2_3list))
print((layer5list))
print((layer6list))

br = BR.BrainRegion()
br.praseJson()
brproperty=BR.RegionProperty(copy.deepcopy(br))

iondata=IONData.IONData()
for neuron in layer6list[1:3]:
	property = iondata.getNeuronPropertyByID(neuron['sampleid'], neuron['name'])
	brproperty.setProperty(property['projectregion'])
	# print(property['projectregion'])
	if 'AId1' in property['projectregion']:
		# brproperty.getRegion('CTX').print()
		print(brproperty.getRegionPropertyList('CTX'))

# neuronvis = nv.neuronVis()
# neuronvis.addNeuronByList(layer2_3list)
# # neuronvis.addNeuronByID(paper1figure5list[100]['sampleid'],paper1figure5list[100]['name'])
# # neuronvis.render.setView('posterior')
# neuronvis.render.setLookAt((-10000,-10000,-10000),(0,0,0),(0,1,0))
# neuronvis.render

# # neuronvis.render.savepng('./resource/test2.png')
# nv.app.run()
