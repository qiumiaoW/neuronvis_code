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

iondata=IONData.IONData()
brainregion=BrainRegion.BrainRegion()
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
region_list=['FRP-R',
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
        single_matrix['region']=r
single_matrix.fillna(0)

path_json ="G:/DATA/spinal_projection_neurons/fmost analysis/course/1.json"
with open(path_json,"r") as f:
    region_json = json.load(f)


def All_region_list(region_dict= None):
    
    region_dict=region_json['msg'][0] if region_dict ==  None else region_dict
    for child in region_dict["children"]:
        all_lists.append((child['id'],child['acronym'],child['name'],child['color_hex_triplet'],child['st_level'],child['parent_structure_id']))
        if "children" in child.keys():
            All_region_list(region_dict=child)
        else:
            pass
    return all_lists 

def get_child_list(high_region):
    all_lists=[(997,'root','root')]
    region_list=All_region_list(region_dict= None)  
    for i in region_list:
        i[5]
        
    
    
    
    


def get_region_integration_data(neurondata,region_list):
    oraginal_regions=neurondata.columns.to_list()
    a=brainregion.getRegion('root')



def get_group_df(group_name, region_list=None):
   
    
    # Get dataframe
    mdf = meso_matrix[meso_matrix['region']==group_name].iloc[:,1:].copy()
    mdf = np.log(mdf*100+1)
    mdf = (mdf>thres_meso_log).mean(axis=0)
    sdf = singlecell_axon_matrix.loc[slist].copy()
    sdf = (sdf>thres_single).mean(axis=0)
    
    r1 = [i+'-ipsi' for i in region_list]
    r2 = [i+'-contra' for i in region_list]
    
    sdf = pd.DataFrame({'ipsi':sdf.loc[r1].tolist(),
                        'contra':sdf.loc[r2].tolist()
                       }, index=region_list)
    mdf = pd.DataFrame({'ipsi':mdf.loc[r1].tolist(),
                        'contra':mdf.loc[r2].tolist()
                       }, index=region_list)
    
    return sdf, mdf


