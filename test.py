import sys,os,inspect

if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)

sys.path.append(r'E:/project/neuron-vis/neuronVis')


import IONData as IONData 
import Cluster
import Visual as nv
import SwcLoader
import numpy as np
from scipy.spatial import Delaunay
import matplotlib.pyplot as plt
  

iondata =IONData.IONData()
# neuronlist=iondata.getNeuronListBySampleID('sample')
# iondata.getNeuronByID(neuronlist[100]['sampleid'],neuronlist[100]['name'])
# # print(neuronlist)
# neuronvis = nv.neuronVis()
# # neuronvis.addNeuron('./resource/033.swc')
# neuronvis.addNeuronByID('sample','AA0002.swc')
# # neuronvis.addNeuronByList(neuronlist[1:100])
# # neuronvis.addNeuronByID(neuronlist[100]['sampleid'],neuronlist[100]['name'])
# neuronvis.render.setView('posterior')
# # neuronvis.render.setLookAt((-10000,-10000,-10000),(0,0,0),(0,1,0))

# # neuronvis.render.savepng('./resource/test2.png')
# neuronvis.render.run()
# # print("test merge")
# # cluster= Cluster()
# # cluster.fcluster(neuronlist)
# # cluster.cluster
# # plt.xticks(fontsize=6,rotation = 30, ha = 'right')
# # plt.show()
#HYNeuronlist=iondata.getNeuronListBySomaRegion('HY')
import glob
import json
import Scene
# jsonpath = r'E:/nv_test/resource/json'

# jsonlist = glob.glob(r'E:/nv_test/resource/json/**/*.*', recursive=True)
# errorlist = []
# for json_id in jsonlist:
#     #print(json_id)
#     with open(json_id, "r",encoding="utf-8") as f:  
#         json_data = json.load(f)
#         # json_data = f.read()
#         if json_data['dendritelength'] == 0 and json_data['somaChildren'] > 1:
#             errorlist.append(json_id)
# print(errorlist)



import os

path=r'Y:/swc/newswc/HY'

filelist=os.listdir(path)
errorlist=[]
for i in filelist:
    print(i)
    neuronlist=iondata.getNeuronListBySampleID(i)
    for neuron in neuronlist:
        json_data = iondata.getNeuronPropertyByID(neuron['sampleid'],neuron['name'])
        if json_data['dendritelength'] == 0 and json_data['somaChildren'] > 1:
            errorlist.append(neuron)
print(errorlist)

Scene.createScene(errorlist,"../resource/test.nv")


