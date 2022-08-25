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
import pickle


tls = TLS.TransLongSeparator()
routeFile = 'all_files/all_CA3_df_21_points.pkl'
dirName, routes = tls.loadRoute(routeFile)
# In[1]
startT = time.time()
edges0, edges1, edges0_, edges1_, ang_, _, lines0, lines1, _, _ = tls.seperateRoute(routes[:])
endT0 = time.time()
print('Route num:',len(ang_),'='*5,'Time:',endT0 - startT,'s')
tls.saveResult()

# In[1-1]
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

# In[2-1]
neuronvis = tls.renderEdges(edges0,edges1)
neuronvis.render.run()
neuronvis.render.savepng(dirName+routeFile+'_.png')
neuronvis.render.closeWindow()
