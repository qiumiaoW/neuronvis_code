# -*- coding: utf-8 -*-
"""
Created on Thu Aug 18 22:31:58 2022

@author: Xie
"""

import os,sys,json,inspect
sys.path.append(os.getcwd()+"/../neuronVis")
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
import pickle
import pandas as pd
import numpy as np
import Visual as nv
import GeometryAdapter

class TransLongSeparator:
    def __init__(self):
        self.regionNameColor = ['HIP', [0.5,0.5,1.0]]
        self.dirName = '../resource/Trans-Long_demo/'
              
        xls = pd.ExcelFile("../resource/Trans-Long_demo/HIP_UID1080.right.axis.xlsx")
        longAxis = pd.read_excel(xls)
        self.longAxis_ = longAxis.values.tolist()

    def distance(self, p1, p2):
        return ((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2 + (p1[2]-p2[2])**2 )**0.5
    
    def angle(self, vec1, vec2, deg=True):
        # _angle = np.arctan2(np.abs(np.cross(vec1, vec2)), np.dot(vec1, vec2)) # 3D partial angele
        ### cos_sim = vec1.dot(vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2)) # cosine similarity
        _angle = np.arccos(vec1.dot(vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2)))
        if deg:
            _angle = np.rad2deg(_angle)
        return _angle
    
    def loadRoute(self,routeFile = 'CA3_sample_df_21_points_0.pkl'):
        self.routeFile = routeFile
        with open(self.dirName + routeFile,'rb') as f: 
           self.route = pickle.load(f)
        return self.dirName 
           
    def seperateRoute(self):         
        # In[1] seperate route
        route_ = self.route['arrs']
        self.ang_ = []
        self.len_ = []
        self.lines0 = [] # < 45 degree
        self.lines1 = [] # >= 45 degree
        self.lines0_ = [] # < 30 degree
        self.lines1_ = [] # > 60 degree
        for r in route_:
            label = []
            label_ = []
            ang_ = []
            len_ = []
            for ii in range(int(len(r)/3)-1):
                p0 = r[ii*3:ii*3+3]
                p1 = r[(ii+1)*3:(ii+1)*3+3]
                dist0 = 10000
                for jj in range(np.shape(self.longAxis_)[0]):
                    p = self.longAxis_[jj]
                    dist = self.distance(p, p0)
                    if dist < dist0:
                        dist0 = dist
                        ind = jj
                        
                p2 = self.longAxis_[ind]
                if ind < np.shape(self.longAxis_)[0] - 1:
                    p3 = self.longAxis_[ind+1]
                else:
                    p3 = self.longAxis_[ind-1]
                vec1 = np.array(p1)-np.array(p0)    
                vec2 = np.array(p2)-np.array(p3) 
                ang = self.angle(vec1, vec2, deg=True)
                if ang > 90:
                    ang = 180 - ang
                ang_.append(ang)
                len_.append(self.distance(p0, p1))
                if ang < 45:
                    label.append(0)
                else:
                    label.append(1)
                    
                if ang < 30:
                    label_.append(0)
                elif ang > 60:
                    label_.append(1)
            label.append(label[-1])
            self.ang_.append(ang_)
            self.len_.append(len_)
        #    # In[1-1]
            ii = 0
            while ii < len(label)-1:
                line0 = []; line1 = []
                if ii < len(label)-1:
                    while label[ii] == 1:
                        line1.extend(r[ii*3:ii*3+3])
                        ii += 1
                        if ii > len(label)-1:
                            break
                    line1.extend(r[ii*3:ii*3+3])
                    if len(line1) > 3:
                        self.lines1.append(line1)
                if ii < len(label)-1:
                    while label[ii] == 0:
                        line0.extend(r[ii*3:ii*3+3])
                        ii += 1
                        if ii > len(label)-1:
                            break
                    line0.extend(r[ii*3:ii*3+3])
                    if len(line0) > 3:
                        self.lines0.append(line0)    
        #    # In[1-2]
            ii = 0
            while ii < len(label_)-1:
                line0 = []; line1 = []
                if ii < len(label_)-1:
                    while label_[ii] == 1:
                        line1.extend(r[ii*3:ii*3+3])
                        ii += 1
                        if ii > len(label_)-1:
                            break
                    line1.extend(r[ii*3:ii*3+3])
                    if len(line1) > 3:
                        self.lines1_.append(line1)
                if ii < len(label_)-1:
                    while label_[ii] == 0:
                        line0.extend(r[ii*3:ii*3+3])
                        ii += 1
                        if ii > len(label_)-1:
                            break
                    line0.extend(r[ii*3:ii*3+3])
                    if len(line0) > 3:
                        self.lines0_.append(line0)           
        return self.ang_, self.len_, self.lines0, self.lines1, self.lines0_, self.lines1_   
            
    def saveResult(self):
        # In[1-2] save lines
        with open(self.dirName + self.routeFile + '_ang_len_lines0_And_lines1_.pkl','wb') as f: 
            pickle.dump([self.ang_, self.len_, self.lines0, self.lines1, self.lines0_, self.lines1_],f)
    
    def renderRoute(self,lines0,lines1):
        # In[2] render  
        neuronvis = nv.neuronVis((800,600))  
        neuronvis.addRegion(self.regionNameColor[0],self.regionNameColor[1])
        for line_ in lines0:
            ga = GeometryAdapter.GeometryAdapter()
            ga.geometry.drawModel='lines'
            neuronvis.render.setLineWidth(1)
            for ii in range(int(len(line_)/3)-1):    
                ga.geometry.addPoint(line_[ii*3:ii*3+3],color = [1,0,1])    
                if ii >0 :
                    ga.geometry.addIndex(ii-1)
                    ga.geometry.addIndex(ii)
            neuronvis.render.addGeometry(ga.geometry)
        for line_ in lines1:
            ga = GeometryAdapter.GeometryAdapter()
            ga.geometry.drawModel='lines'
            neuronvis.render.setLineWidth(1)
            for ii in range(int(len(line_)/3)-1):    
                ga.geometry.addPoint(line_[ii*3:ii*3+3],color = [0,1,0])    
                if ii >0 :
                    ga.geometry.addIndex(ii-1)
                    ga.geometry.addIndex(ii)
            neuronvis.render.addGeometry(ga.geometry)
        neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
        neuronvis.render.savepng(self.dirName+self.routeFile+'_dorsal.png')
        neuronvis.render.setLookAt(eye=(0,0,-20000),center=(0,0,0),up=(-1,0,0)) # left
        neuronvis.render.savepng(self.dirName+self.routeFile+'_left.png')
        neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
        neuronvis.render.savepng(self.dirName+self.routeFile+'_posterior.png')
        # neuronvis.render.run()
        # neuronvis.render.closeWindow()
        return neuronvis
                    
