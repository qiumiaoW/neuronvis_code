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


tls = TLS.TransLongSeparator()
routeFile = 'all_files/all_CA1_df_sample_21_points_0.pkl'
dirName = tls.loadRoute(routeFile)
# In[1]
startT = time.time()
ang_, len_, lines0, lines1 = tls.seperateRoute()
endT0 = time.time()
print('Route num:',len(ang_),'='*5,'Time:',endT0 - startT,'s')

# In[2]
endT0 = time.time()
l0 = lines0[:4000]; l1 = lines1[:4000]
neuronvis = tls.renderRoute(l0,l1)
endT1 = time.time()
print('Route num:',len(l0)+len(l1),'='*5,'Time:',endT1 - endT0,'s')

if len(l0)+len(l1) <= 7000:
    neuronvis.render.run()
    neuronvis.render.savepng(dirName+routeFile+'_.png')
neuronvis.render.closeWindow()