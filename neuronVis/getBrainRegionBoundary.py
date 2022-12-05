# -*- coding: utf-8 -*-
"""
Created on Fri Dec  2 14:39:11 2022

@author: pc
"""
import sys,os,inspect,copy
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")
import numpy as np
import BrainRegion as BR 



br = BR.BrainRegion()
br.praseJson()

regionName = 'VISal'
br1= br.getRegion(regionName)
br1.annotation()
mask1 = br1.readdata # in 10 micron

where_ = np.where(mask1)

x0 = np.min(where_[0])
x1 = np.max(where_[0])
y0 = np.min(where_[1])
y1 = np.max(where_[1])
z0 = np.min(where_[2])
z1 = np.max(where_[2])

B0 = (547-x0)/100
B1 = (547-x1)/100
D0 = y0/100
D1 = y1/100
L0 = (z0-570)/100
L1 = (z1-570)/100

print('Bragma:',B1,'to',B0,'mm')
print('Depth:',D0,'to',D1,'mm')
print('M-L:',L1,'to',L0,'mm')