# -*- coding: utf-8 -*-
"""
Created on Wed May 25 22:48:37 2022

@author: Sun_lab
"""
#________________________________________________
#download mesoscale data from Allen
#https://allensdk.readthedocs.io/en/latest/connectivity.html
from allensdk.core.mouse_connectivity_cache import MouseConnectivityCache
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
mcc = MouseConnectivityCache()
# grab the StructureTree instance
structure_tree = mcc.get_structure_tree()

meso_list=['VPL',
  'VPM',
  'LGd',
  'MG',
  'VAL',
  'PO',
  'VM',
  'LP',
  'AM',
  'LD',
  'RE',
  'CM',
  'MD']

# meso_list=['VPL',
#   'VPM',
#   'LGd']
meso_matrix=pd.DataFrame(columns=['region'])
for br in meso_list:
    th = structure_tree.get_structures_by_acronym([br])[0]
    th_experiments = mcc.get_experiments(cre=True, 
                                           injection_structure_ids=[th['id']])
    
    th_experiment_ids = [ e['id'] for e in th_experiments ]
    
    isocortex = structure_tree.get_structures_by_name(['Isocortex'])[0]
    ctx_children = structure_tree.child_ids( [isocortex['id']] )[0]
    
    pm = mcc.get_projection_matrix(experiment_ids = th_experiment_ids[0:], 
                                   projection_structure_ids = ctx_children,
                                   hemisphere_ids= [2], # right hemisphere, ipsilateral
                                   parameter = 'projection_density')

    row_labels = pm['rows'] # these are just experiment ids
    column_labels = [ c['label'] for c in pm['columns'] ] 
    matrix = pm['matrix']
    for i in range(0,len(row_labels)):
        meso_matrix.loc[row_labels[i],'region']=br
        for j in range(0,len(column_labels)):
            meso_matrix.loc[row_labels[i],column_labels[j]]=matrix[i,j]
           

fig, ax = plt.subplots(figsize=(15,15))
heatmap = ax.pcolor(meso_matrix.iloc[:,1:], cmap=plt.cm.afmhot)

# put the major ticks at the middle of each cell
ax.set_xticks(np.arange(meso_matrix.shape[1]-1)+0.5, minor=False)
ax.set_yticks(np.arange(meso_matrix.shape[0])+0.5, minor=False)

# ax.set_xlim([0, meso_matrix.shape[1]])
# ax.set_ylim([0, meso_matrix.shape[0]])          

# want a more natural, table-like display
ax.invert_yaxis()
ax.xaxis.tick_top()

ax.set_xticklabels(meso_matrix.columns[1:], minor=False)
ax.set_yticklabels(meso_matrix['region'], minor=False)
plt.show()


#meso_matrix.to_csv('G:/DATA/spinal_projection_neurons/gitee/neuron-vis/resource/th_mesoscale_isocortex.csv')

#_________________________________________________________________________________
from matplotlib import patches
import seaborn as sns
import sys
sys.path.append('G:/DATA/spinal_projection_neurons/gitee/')
import neuro_morpho_toolbox as nmt
sys.path.append('G:/DATA/spinal_projection_neurons/gitee/neuron-vis/neuronVis')
import IONData
import BrainRegion
import json
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt 

iondata=IONData.IONData()
br=BrainRegion.BrainRegion()
thres_single = 1
thres_meso_log = 0.2
group_list=['VPL',
  'VPM',
  'LGd',
  'MG',
  'VAL',
  'PO',
  'VM',
  'LP']
#region_list=meso_matrix.columns[1:].to_list()
region_list=['FRP',
 'MO',
 'SS',
 'GU',
 'VISC',
 'AUD',
 'VIS',
 'ACA',
 'PL',
 'ILA',
 'ORB',
 'AI',
 'RSP',
 'PTLp',
 'TEa',
 'PERI',
 'ECT']

meso_matrix=pd.read_csv('G:/DATA/spinal_projection_neurons/gitee/neuron-vis/resource/th_mesoscale_isocortex.csv')
meso_matrix.index=meso_matrix['Unnamed: 0']
del meso_matrix['Unnamed: 0']


#get single neuron data
single_matrix=pd.DataFrame(columns=['region'])
for r in group_list:
    list_th=[i['name'] for i in iondata.getNeuronListBySomaRegion(r) if i['sampleid']=='000002'][:30]
    for name in list_th:
        property=iondata.getNeuronPropertyByID('000002',name)
        for l in property['terminalrightregion'].keys():
            single_matrix.loc[name,l+'-R']=property['terminalrightregion'][l]
        for l in property['terminalleftregion'].keys():
            single_matrix.loc[name,l+'-L']=property['terminalleftregion'][l]
        single_matrix.loc[name,'region']=r
single_matrix=single_matrix.fillna(0)



def get_region_integration_data(neurondata,region_list):
    oraginal_regions=neurondata.columns.to_list()
    region_integration_data=pd.DataFrame(columns=['region']+region_list)
    for r in region_list:
        br.praseJson()
        child_region_list=br.getRegionList(r)
        child_region_list=[i[0] for i in child_region_list]
        screen_list=[i for i in oraginal_regions if i[:-2] in child_region_list]
        region_integration_data[r]=neurondata[screen_list].apply(lambda x: x.sum(), axis=1)
    region_integration_data['region']=neurondata['region']
    return region_integration_data
        
single_matrix_integration=get_region_integration_data(single_matrix,region_list)        
meso_matrix_integration=get_region_integration_data(meso_matrix,region_list)    
    

def get_group_df(group_name, region_list=None):

    # Get dataframe
    mdf = meso_matrix_integration[meso_matrix_integration['region']==group_name].iloc[:,1:].copy()
    mdf = np.log(mdf*100+1)
    mdf = (mdf>thres_meso_log).mean(axis=0)
    sdf = single_matrix_integration[single_matrix_integration['region']==group_name].iloc[:,1:].copy()
    sdf = (sdf>thres_single).mean(axis=0)
    return sdf, mdf

fig, ax = plt.subplots(1,1, figsize=(0.8*len(group_list), 0.16*len(region_list)))
n_region = len(region_list)
n_group = len(group_list)
for i,cgroup in enumerate(group_list):
    step = 5
    x1 = [step*i]*n_region
    x2 = step*i+1
    x3 = [step*i+2]*n_region
    ys = np.linspace(n_region-1,0,num=n_region)
    # step = 5
    # x1 = [step*len(group_list)]*len(region_list)
    # x2 = step*len(group_list)+1
    # x3 = [step*len(group_list)+2]*len(region_list)
    #ys = np.linspace(len(region_list)-1,0,num=len(region_list))
    vmin=-2
    vmax=2
    
    sdf,mdf=get_group_df(cgroup)
    sdf = np.log10(sdf*100+1)
    mdf = np.log10(mdf*100+1)
    col=sdf-mdf
    
    for j,cregion in enumerate(region_list):
        ax.plot([x1[0]+0.5, x2], [ys[j]]*2, linewidth=1, c='grey', alpha=0.5)                 
        axs = ax.scatter(x1[j], ys[j], c=[col[j]], s=75, linewidths=0, vmin=vmin, vmax=vmax, cmap='coolwarm')
        ax.plot([x2, x3[0]-0.5], [ys[j]]*2, linewidth=1, c='grey', alpha=0.5)                 
        axs = ax.scatter(x3[j], ys[j], c=[col[j]], s=75, linewidths=0, vmin=vmin, vmax=vmax, cmap='coolwarm')
    
    ax.vlines(x2, n_region-1, 20, linewidth=3, color='grey', alpha=0.5)
    
