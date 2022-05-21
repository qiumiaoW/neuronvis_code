import sys,copy,os
sys.path.append(os.getcwd()+"/../neuronVis")
import json

import IONData as IONData 
import BrainRegion as BR 
import Cluster
import Visual as nv

import numpy as np
from scipy.spatial import Delaunay
import matplotlib.pyplot as plt
import pandas as pd
import seaborn	as sns
f=open('../resource/paper1figure7list.json', encoding='gbk')
paper1figure7list=[]
paper1figure7list = json.load(f)
print(paper1figure7list)


# render
neuronvis = nv.neuronVis()
neuronvis.addNeuronByList(paper1figure7list)
# neuronvis.addNeuronByID(paper1figure5list[100]['sampleid'],paper1figure5list[100]['name'])
# neuronvis.render.setView('posterior')
neuronvis.render.setLookAt((-10000,-10000,-10000),(0,0,0),(0,1,0))
neuronvis.render

# # neuronvis.render.savepng('./resource/test2.png')
nv.app.run()
