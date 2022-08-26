# -*- coding: utf-8 -*-
"""
Created on Mon Aug 22 15:28:23 2022

@author: pc
"""
import os,sys,inspect
sys.path.append(os.getcwd()+"/../neuronVis")
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
import TransLongSeparator as TLS
import time
import numpy as np
import copy
# import pickle
# import pandas as pd 


tls = TLS.TransLongSeparator()
routeFile = 'all_files/all_CA3_df_21_points.pkl'
dirName, routes, somaInd, terminalRegion, neuronId = tls.loadRoute(routeFile)
targList0 = np.array(np.where(np.asarray(terminalRegion)=='CA3'))
targList1 = np.array(np.where(np.asarray(terminalRegion)=='CA1'))
targList2 = np.array(np.where(np.asarray(terminalRegion)=='CA2'))
targList = np.concatenate((targList0, targList1, targList2),axis=1)
routes_ = list(np.asarray(routes)[targList])
somaInd_ = list(np.asarray(somaInd)[targList])
neuronId_ = list(np.asarray(neuronId)[targList])
# routes_ = list(np.asarray(routes)[np.where(np.asarray(terminalRegion)=='CA3')])
# somaInd_ = list(np.asarray(somaInd)[np.where(np.asarray(terminalRegion)=='CA3')])
# neuronId_ = list(np.asarray(neuronId)[np.where(np.asarray(terminalRegion)=='CA3')])
# routes__ = list(np.asarray(routes_)[np.where(np.asarray(somaInd_)<50)])
# neuronId__ = list(np.asarray(neuronId_)[np.where(np.asarray(somaInd_)<50)])
routes__ = routes_[0]; neuronId__ = neuronId_[0]
# routes___ = list(np.asarray(routes__)[np.where(np.asarray(neuronId__)==neuronId__[100])])

# In[0]
neuronSet = sorted(set(neuronId__))
for nId in neuronSet[:]:
    routes___ = list(np.asarray(routes__)[np.where(np.asarray(neuronId__)==nId)])

    ## In[1]
    startT = time.time()
    edges0, edges1, edges0_, edges1_, ang_, _, lines0, lines1, _, _ = tls.seperateRoute(routes___)
    endT0 = time.time()
    print('Route num:',len(ang_),'='*5,'Time:',endT0 - startT,'s')
    # tls.saveResult()
    
    ## In[1-1]
    # with open(dirName + routeFile + '_ang_len_lines0_And_lines1_.pkl','rb') as f: 
    #     ang_, len_, lines0, lines1, lines0_, lines1_ = pickle.load(f)
    # # In[2]
    # # l0 = np.array(lines0_)[:]; l1 = np.array(lines1_)[:]
    # randInd0 = np.random.randint(0,len(lines0_),3000)
    # randInd1 = np.random.randint(0,len(lines1_),3000)
    # with open(dirName + routeFile + '_randInd0_And_randInd1.pkl','wb') as f: 
    #     pickle.dump([randInd0,randInd1],f)
    # l0 = np.array(lines0_)[randInd0]; l1 = np.array(lines1_)[randInd1]
    # endT0 = time.time()
    # neuronvis = tls.renderLines(l0,l1)
    # endT1 = time.time()
    # print('Route num:',len(l0)+len(l1),'='*5,'Time:',endT1 - endT0,'s')
    
    # if len(l0)+len(l1) <= 7000:
    #     neuronvis.render.run()
    #     neuronvis.render.savepng(dirName+routeFile+'_.png')
    # neuronvis.render.closeWindow()
    
    ## In[2-1]
    randInd0 = np.random.randint(0,len(edges0_),3000)
    randInd1 = np.random.randint(0,len(edges1_),3000)
    e0 = list(np.array(edges0_)[randInd0])
    e1 = list(np.array(edges1_)[randInd1])
    neuronvis = tls.renderEdges(edges0 = edges0, edges1 = edges1,\
                                pngName = nId, lineWidth = 2, axis_ = False)
    # neuronvis.render.run()
    # neuronvis.render.savepng(dirName+routeFile+'_/'+nId+'_.png')
    neuronvis.render.closeWindow()
