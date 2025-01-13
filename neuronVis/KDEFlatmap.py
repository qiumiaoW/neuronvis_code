# -*- coding: utf-8 -*-
"""
Created on Tue Jun 18 10:29:47 2024

@author: pc
"""
import sys,os,inspect,copy
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")
from skimage import draw, io, filters
import ProjectionAna as PA
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import cv2

class KDEFlatmap:
    
    def __init__(self):
        self.mask0 = io.imread('../resource/flatmap32_1.tif',as_gray=True)
        self.SS_label = [558,981,1030,878,450,1006,182305696,873] #['SSp-n', 'SSp-bfd', 'SSp-ll', 'SSp-m', 'SSp-ul', 'SSp-tr', 'SSp-un','SSs']
        self.VIS_label = [1074,281,421,593,750,805,312782592,312782624] #['VISal', 'VISam', 'VISl', 'VISp', 'VISpl', 'VISpm', 'VISli', 'VISpor']
        self.AUD_label = [527,735,696,959] #['AUDd', 'AUDp', 'AUDpo', 'AUDv']
        self.PTLp_label = [3000]
        self.ACA_label = [588,935]
        
        self.img0 = io.imread('../resource/flatmapedge2.png')
        self.img1 = copy.deepcopy(self.img0)
        self.img1[:] = 255
    
    def getMask(self,label):    
        mask_ = copy.deepcopy(self.mask0)
        mask_[mask_ == 0] = 1
        for val_ in label:
            mask_[mask_ == val_] = 0
        mask_[mask_ > 0 ] = 1
        self.mask_ = 1 - mask_
        return self.mask_
    
    def distance_2(self,p1,p2):
        self.d2 = ((p1[0]-p2[0])**2+(p1[1]-p2[1])**2)**0.5
        return self.d2
    
    def kde_flatmap(self,flattened_position,flattened_position_total,mask_all,name,dirName,fileName='',cmap=['darkorange','limegreen','dodgerblue'],r_=10,kdeThresh=0.0005):
        print('\n!!!!!!!!!!!! min(screen resolution) > 800 !!!!!!!!!!!!!!\n')
        if len(flattened_position) > len(cmap):
            flattened_position = [flattened_position]
        
        img3_all = 0
        for ii in range(len(flattened_position))[:]:                    
            P_ = np.array(flattened_position[ii])
            plt.figure(figsize=(7.5,7.5),dpi=100,constrained_layout=False)
            plt.subplots_adjust(left=0,bottom=0,right=1,top=1,wspace=1,hspace=1)
            plt.imshow(self.img1,zorder=1)
            if flattened_position_total:
                weights = []
                for p1 in flattened_position[ii]:
                    num_ = 0
                    num_1 = 0
                    for p2 in flattened_position_total[ii]:
                        if self.distance_2(p1,p2) < r_:
                            num_ += 1
                    for p3 in flattened_position[ii]:
                        if self.distance_2(p1,p3) < r_:
                            num_1 += 1
                    if num_ > 0:
                        weights.append(num_1/num_)
                    else:
                        weights.append(0)
                sns.kdeplot(P_[:,0],P_[:,1],weights=weights,fill=True,color=cmap[ii],
                            common_norm=True,thresh=kdeThresh,cumulative=False,zorder=2)
            else:
                sns.kdeplot(P_[:,0],P_[:,1],fill=True,color=cmap[ii],
                            common_norm=True,thresh=kdeThresh,cumulative=False,zorder=2)
            plt.box(on=False)
            plt.xticks(ticks=[])
            plt.yticks(ticks=[])            
            plt.savefig(dirName+name[ii]+'_soma_density_kedplot_flatmap.png')
            img2 = io.imread(dirName+name[ii]+'_soma_density_kedplot_flatmap.png')
            img3 = cv2.resize(img2[:,:,:3],[1500,1500])
            mask = copy.deepcopy(img3)
            for jj in range(img3.shape[2]):
                mask[:,:,jj] = mask_all[ii]
            img3 = img3*mask
            io.imsave(dirName+name[ii]+'_soma_density_kedplot_flatmap_1.png',img3)
            img3_all += img3
        img4 = copy.deepcopy(img3_all)
        mask_sum = 0
        for jj in range(len(flattened_position)):
            mask_sum += mask_all[jj]
        mask_sum[mask_sum>1] = 1
        mask_ = copy.deepcopy(self.img0)
        for jj in range(self.img0.shape[2]):
            mask_[:,:,jj] = mask_sum
        img4 = img4 + self.img0*(1-mask_)
        img4[self.img0 == 0] = 0
        self.imgOut = img4
        io.imsave(dirName+fileName+'_soma_density_kedplot_flatmap.png',img4)