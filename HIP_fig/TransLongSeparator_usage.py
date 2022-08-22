# -*- coding: utf-8 -*-
"""
Created on Mon Aug 22 15:28:23 2022

@author: pc
"""
import os,sys,json,inspect
sys.path.append(os.getcwd()+"/../neuronVis")
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
import TransLongSeparator as TLS
import time
import numpy as np


tls = TLS.TransLongSeparator()
routeFile = 'all_caudal_routes/caudal_terminal_traceback_axons_20_EqualDivides2_all_arrs.pkl'
dirName = tls.loadRoute(routeFile)
# In[1]
startT = time.time()
ang_, len_, lines0, lines1 = tls.seperateRoute()
endT0 = time.time()
print('Route num:',len(ang_),'='*5,'Time:',endT0 - startT,'s')

# In[2]
randInd0 = np.random.randint(0,len(lines0),3000)
randInd1 = np.random.randint(0,len(lines1),3000)
l0 = np.array(lines0)[randInd0]; l1 = np.array(lines1)[randInd1]
endT0 = time.time()
neuronvis = tls.renderRoute(l0,l1)
endT1 = time.time()
print('Route num:',len(l0)+len(l1),'='*5,'Time:',endT1 - endT0,'s')

if len(l0)+len(l1) <= 7000:
    neuronvis.render.run()
    neuronvis.render.savepng(dirName+routeFile+'_.png')
neuronvis.render.closeWindow()