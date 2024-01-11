# -*- coding: utf-8 -*-
"""
Created on Tue Sep  5 14:12:08 2023

@author: pc
"""
import sys,os,inspect,copy
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")
import ProjectionAna as PA
pa_0 = PA.ProjectionAna()
from tqdm import tqdm
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats import multicomp
from scipy import stats
import nrrd
import cv2
import BrainRegion as BR 
br = BR.BrainRegion()
br.praseJson()
import Flatmap
import NeuronListID as NLID
nlID = NLID.NeuronListID()
import Visual as nv


# In[0-0]
pa = copy.deepcopy(pa_0)
prop_ = 'terminal'
thresholdNum = 5
regionNameColor_s = pa.setSourceRegion('ORB',color = [(1, 0, 1)])
regionNameColor_t = pa.setTargetRegion('RT',color = [(0, 1, 0)])
nL_2RT = pa.getNeuronList(thresholdNum=thresholdNum,prop_=prop_,exclude='0')
# In[0-1]
dirName = '../resource/'+regionNameColor_s[0]+'2'+regionNameColor_t[0]+'_20240111/'
if not os.path.exists(dirName):
    os.mkdir(dirName)
# In[1]
regionNameColor_t = pa.setTargetRegion('MD',color = [(0, 1, 0)])
nL_2RT_2MD = pa.getNeuronList(neuronList=nL_2RT,thresholdNum=thresholdNum,prop_=prop_,exclude='0')
# In[2]













