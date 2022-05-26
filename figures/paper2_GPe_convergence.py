# -*- coding: utf-8 -*-
"""
Created on Tue May 24 22:30:45 2022

@author: Sun_lab
"""
import sys
sys.path.append('G:/DATA/spinal_projection_neurons/gitee/neuron-vis/neuronVis')
from NeuronProcess import densityEstimation3D as densityEstimation3D
from NeuronProcess import getOverlap as getOverlap

import IONData
import SwcLoader
import Render

import GeometryAdapter
import BrainRegion
from vispy import app
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import sklearn
import seaborn as sns
# br = BrainRegion.BrainRegion()
# br.praseJson()
# SSbr= br.getRegion('SS')
   	
iondata=IONData.IONData()
   	
swc = iondata.getNeuronByID('sample', 'AA0348.swc')
swc349 = iondata.getNeuronByID('sample', 'AA0349.swc')
   
neuron = SwcLoader.NeuronTree()
neuron.readSWC(swc)
neuron349 = SwcLoader.NeuronTree()
neuron349.readSWC(swc349)
   
p = np.array(neuron.xyz)
rangemin=np.array([np.min(p[:,0]),np.min(p[:,1]),np.min(p[:,2])])-50
rangemax=np.array([np.max(p[:,0]),np.max(p[:,1]),np.max(p[:,2])])+50
width=rangemax-rangemin
step=np.max(width)/30
size=(int(width[0]/step),int(width[1]/step),int(width[2]/step))



density = densityEstimation3D(neuron,rangemin.tolist(),step,size)
density349 = densityEstimation3D(neuron349,rangemin.tolist(),step,size)
overlap = getOverlap(density,density349)

fig, ax = plt.subplots(1,1, figsize=(7,7))
ax.imshow(np.transpose(np.max(density349, axis=2)), origin='lower', cmap='Blues', alpha=0.75, aspect='equal')
ax.imshow(np.transpose(np.max(density, axis=2)), origin='lower', cmap='Reds', alpha=0.5, aspect='equal')
plt.show()

   	# newneuron=UpSampleFromNeuronTree(neuron)
   	# centroid = getCentroid(neuron,SSbr)

#_________________
neuron_list_all=iondata.getNeuronListBySampleID('000002')
neuron_list_CP=[i['name'] for i in neuron_list_all if i['region']=='CP']

CP_soma_GPe_ter={}
for name in neuron_list_CP:
    property=iondata.getNeuronPropertyByID('000002',name)
    if 'GPe' in property['terminalregion'].keys():
        CP_soma_GPe_ter[name]= property['terminalregion']['GPe']
    else:
        CP_soma_GPe_ter[name]= 0
        
neuron_list_ter_in_CP=[i[0] for i in sorted(CP_soma_GPe_ter.items(), key=lambda d:d[1], reverse = True)[0:15]]
overlap_df=pd.DataFrame(index=[str(i) for i in list(range(0,len(neuron_list_ter_in_CP)))],columns=[str(i) for i in list(range(0,len(neuron_list_ter_in_CP)))])
        
for i in range(0,len(neuron_list_ter_in_CP)):
    neuron1=neuron_list_ter_in_CP[i]
    for j in range(0,len(neuron_list_ter_in_CP)):
        neuron2=neuron_list_ter_in_CP[j]
        
        swc = iondata.getNeuronByID('000002', neuron1)
        swc2 = iondata.getNeuronByID('000002', neuron2)
        
        neuron = SwcLoader.NeuronTree()
        neuron.readSWC(swc)
        neuron2 = SwcLoader.NeuronTree()
        neuron2.readSWC(swc2)
        
        p = np.array(neuron.xyz)
        rangemin=np.array([np.min(p[:,0]),np.min(p[:,1]),np.min(p[:,2])])-50
        rangemax=np.array([np.max(p[:,0]),np.max(p[:,1]),np.max(p[:,2])])+50
        width=rangemax-rangemin
        step=np.max(width)/30
        size=(int(width[0]/step),int(width[1]/step),int(width[2]/step))
        
        density = densityEstimation3D(neuron,rangemin.tolist(),step,size)
        density2 = densityEstimation3D(neuron2,rangemin.tolist(),step,size)
        overlap = getOverlap(density,density2)
        overlap_df.loc[str(i),str(j)]=overlap

soma_xyz=[]
for name in neuron_list_ter_in_CP:
    property=iondata.getNeuronPropertyByID('000002',name)
    soma_xyz.append(property['somapoint'])        

iu = np.triu_indices(len(neuron_list_ter_in_CP[:]), 1)
soma_dist = sklearn.metrics.pairwise_distances(soma_xyz)[iu].reshape(-1,1)/1000
axon_over=np.array(overlap_df)[iu].reshape(-1,1)

df = pd.DataFrame({'Soma_distance (mm)':soma_dist[:,0], 
                   'Axon_overlap':axon_over[:,0],
                   'Neuron_1':[neuron_list_ter_in_CP[i] for i in iu[0]],
                   'Neuron_2':[neuron_list_ter_in_CP[i] for i in iu[1]],
                  }
                 )
df = df.astype({'Soma_distance (mm)':float, 
                   'Axon_overlap':float,
                   'Neuron_1':str,
                   'Neuron_2':str,
                  }
              )


fig, ax = plt.subplots(1,1, figsize=(3,3))
ax.tick_params(length=4, width=1, color='k')
for axis in ['top','bottom','left','right']:
    ax.spines[axis].set_linewidth(0.5)

g = sns.regplot("Soma_distance (mm)", "Axon_overlap",
                data=df, 
                x_bins=10,
                order=1, 
                logx=True,
                truncate=True,
                ax=ax,
                color='darkblue',
                line_kws={'lw':0.5},
                scatter_kws={'s':15})
ax.set_ylim((-0.02, ax.get_ylim()[1]))
ax.set_xlim((0.0,3))
xlim = ax.get_xlim()
xr = (xlim[1]-xlim[0])
ylim = ax.get_ylim()
yr = (ylim[1]-ylim[0])
txlim = xlim[0] + xr*0.05

lm = sklearn.linear_model.LinearRegression()
ind = df[((df['Soma_distance (mm)']>xlim[0]) & (df['Soma_distance (mm)']<xlim[1]))].index.tolist()
lm.fit(np.exp(-df.loc[ind, ['Soma_distance (mm)']]), 
       df.loc[ind, ['Axon_overlap']])
c1 = lm.coef_
c2 = lm.intercept_
# r2 = lm.score(np.exp(-df.loc[ind, ['Soma_distance (mm)']]), 
#               df.loc[ind, ['Axon_overlap']])  # coefficient of determination
# ax.text(txlim, ylim[0] + yr*0.95, "R^2 = %.2f" % (r2), fontdict={'ha':'left', 'va':'top'})
# ax.text(txlim, ylim[0] + yr*0.87, "R = %.2f" % (r), fontdict={'ha':'left', 'va':'top'})
ax.text(txlim, ylim[0] + yr*0.95, "y = %.2fexp(-x) + %.2f" % (c1, c2), fontdict={'ha':'left', 'va':'top', 'fontsize':12})


#pickle.dump([df], open("Soma_axon_overlap_GPe_v2.pickle", 'wb'))