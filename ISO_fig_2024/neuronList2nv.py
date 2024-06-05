# -*- coding: utf-8 -*-
"""
Created on Fri May 31 09:59:34 2024

@author: pc
"""
import sys,os,inspect,copy
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")
import pickle
import Scene
import numpy as np
import NeuronListID as NLID
nlID = NLID.NeuronListID()

def nL2nv(nL,nvName):
    scenelist=[]
    for neuron in nL:
        dic={}
        dic['sampleid']=neuron['sampleid']
        dic['name']=neuron['name']
        dic['mirror']=0
        scenelist.append(dic)
    neuronarray = np.array(scenelist)
    Scene.createScene(neuronarray,nvName)


# In[0] 2 nv file for check
fileName = 'PT_delete_extra_neuronlist_76.pckl'
pPos = fileName.rindex('.')

with open(('../resource/2024_Ana_1/'+fileName), 'rb') as result_file:
    neuronListID = pickle.load(result_file) 

neuronList = nlID.ID2List(neuronListID,sampleidRange=[0,6],neuronidRange=[6,9])
neuronList = nlID.listAddInfo(neuronList)

scenelist=[]
ii = 0
jj = 0
for neuron in neuronList:
    dic={}
    dic['sampleid']=neuron['sampleid']
    dic['name']=neuron['name']
    dic['mirror']=0
    scenelist.append(dic)
    if ii >= 99:
        neuronarray = np.array(scenelist)
        Scene.createScene(neuronarray, '../resource/2024_Ana_1/'+fileName[:pPos]+'_{}.nv'.format(jj))
        scenelist=[]
        ii = -1
        jj += 1
    ii += 1
neuronarray = np.array(scenelist)
Scene.createScene(neuronarray, '../resource/2024_Ana_1/'+fileName[:pPos]+'_{}.nv'.format(jj))

# In[0-1] redefine type
CT_delete = neuronList[0:19]
IT_delete = neuronList[19:19+27]
CT_delete.append(neuronList[19+27])
IT_delete.extend(neuronList[19+27+1:19+27+1+5])
CT_delete.append(neuronList[19+27+1+5])
IT_delete.append(neuronList[19+27+1+5+1])
UN_delete = neuronList[19+27+1+5+1+1:19+27+1+5+1+1+2]
PT_delete = neuronList[19+27+1+5+1+2:19+27+1+5+1+1+2+8]
UN_delete.extend(neuronList[19+27+1+5+1+1+2+8:19+27+1+5+1+1+2+8+2])
PT_delete.extend(neuronList[19+27+1+5+1+1+2+8+2:-2])
UN_delete.append(neuronList[-1])

nL2nv(UN_delete,'../resource/2024_Ana_1/undenifined_{}.nv'.format(len(UN_delete)))
with open('../resource/2024_Ana_1/undenifined_{}.pkl'.format(len(UN_delete)), 'wb') as result_file:
    pickle.dump(UN_delete,result_file)

with open(('../resource/2024_Ana_1/'+fileName[:pPos]+'_type.pkl'), 'wb') as result_file:
    pickle.dump((CT_delete,PT_delete,IT_delete,UN_delete),result_file) 

# In[1] CT
with open(('../resource/2024_Ana_1/PT_delete_extra_neuronlist_76_type.pkl'), 'rb') as result_file:
    CT_delete,PT_delete,IT_delete,UN_delete = pickle.load(result_file) 

fileName = 'neuronList_CT_deleted_final_719.pckl'
pPos = fileName.rindex('.')

with open(('../resource/2024_Ana_1/'+fileName), 'rb') as result_file:
    CT_list = pickle.load(result_file) 

CT_list.extend(CT_delete)

CT_list = nlID.listAddInfo(CT_list,neuronType='CT')

with open(('../resource/2024_Ana_1/'+'CT_list_{}.pkl'.format(len(CT_list))), 'wb') as result_file:
    pickle.dump(CT_list,result_file)
# In[2] PT
fileName = 'neuronList_PT_deleted_final_769.pckl'
pPos = fileName.rindex('.')

with open(('../resource/2024_Ana_1/'+fileName), 'rb') as result_file:
    PT_list = pickle.load(result_file) 

PT_list.extend(PT_delete)

PT_list = nlID.listAddInfo(PT_list,neuronType='CT')

with open(('../resource/2024_Ana_1/'+'PT_list_{}.pkl'.format(len(PT_list))), 'wb') as result_file:
    pickle.dump(PT_list,result_file)

# In[3] check
neuron = {}
neuron['sampleid'] = '220237'
neuron['name'] = '018.swc'
nL2nv([neuron],'check001.nv')













