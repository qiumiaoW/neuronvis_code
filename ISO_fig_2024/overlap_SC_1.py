# -*- coding: utf-8 -*-
"""
Created on Tue Apr 22 10:47:06 2025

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
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
import json
from tqdm import tqdm
import IONData
import BrainRegion as BR 
import nrrd
from skimage import measure
from mayavi import mlab
from sklearn.cluster import KMeans
import random
import ProjectionAna as PA
pa_0 = PA.ProjectionAna()
from tqdm import tqdm
import pickle
import RenderEdges
re = RenderEdges.RenderEdges()
import time
from scipy.cluster import hierarchy
import seaborn as sns
from matplotlib.patches import Patch
import trimesh
import Visual as nv
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats import multicomp
import math
import Flatmap
flatenPara = Flatmap.createSurfaceGraph()
import cv2
from skimage import draw, io, filters
import KDEFlatmap as KF
from scipy.stats import zscore
import NeuronProcess
from scipy.stats import mannwhitneyu


regionNameColor = ['SC', [1.0,0.5,0.5]]
br = BR.BrainRegion()
br.praseJson()
br1= br.getRegion(regionNameColor[0])
br1.annotation()
maskBr = br1.readdata.astype(np.uint8) # only left brain region
iondata = IONData.IONData()

regionName = 'SS_VIS_AUD'
regionNameColor_all = [ ['SS',[1,0.5,0]],['VIS',[0.2,0.8,0.2]],['AUD',[0,0.5,1]] ]

with open(('F:/xtr/neuron-vis/resource/2024_Ana_1/midbrain_overlap_files/new_'+regionNameColor[0]+'_terminal_points_SS.pckl'), 'rb') as f:
    dic_SS = pickle.load(f)










