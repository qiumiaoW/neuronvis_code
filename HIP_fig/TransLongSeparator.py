# -*- coding: utf-8 -*-
"""
Created on Thu Aug 18 22:31:58 2022

@author: Xie
"""

import os,sys,inspect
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
import SwcLoader
import math

class TransLongSeparator:
    def __init__(self):
        self.regionNameColor = ['HIP', [0.5,0.5,1.0]]
        self.dirName = '../resource/Trans-Long_demo/'
              
        f = "../resource/Trans-Long_demo/HIP_UID1080.right.axis.csv"
        longAxis = pd.read_csv(f)
        # longAxis.iloc[:,2] = 5695*2 - longAxis.iloc[:,2] # mirror to contra
        self.longAxis_ = longAxis.values.tolist()[::-1]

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
        if not os.path.exists(self.dirName+routeFile+'_CA/'):
            os.mkdir(self.dirName+routeFile+'_CA/')
        self.routeFile = routeFile
        with open(self.dirName + routeFile,'rb') as f: 
           self.route = pickle.load(f)
        self.route_ = self.route['arrs']
        self.somaInd = self.route['somata_index']
        self.terminalRegion = self.route['terminal_subhip']
        self.neuronId = self.route['neuron_id']
        return self.dirName, self.route_, self.somaInd, self.terminalRegion, self.neuronId
           
    def seperateRoute(self,route_ = [],lenThres = 0):         
        # In[1] seperate route
        point = np.zeros(7); point[1] = 12
        if not route_:
            route_ = self.route_
        self.ang_ = []
        self.len_ = []
        self.lines0 = [] # < 45 degree
        self.lines1 = [] # >= 45 degree
        self.edges0 = [] # < 45 degree
        self.edges1 = [] # >= 45 degree
        self.lines0_ = [] # < 30 degree
        self.lines1_ = [] # > 60 degree
        self.edges0_ = [] # < 30 degree
        self.edges1_ = [] # > 60 degree
        self.TransComponent = []
        self.LongComponent = []
        self.axisInd = []
        for r in route_:
            label = []
            label_ = []
            ang_ = []
            len_ = []
            TransComponent = []
            LongComponent = []
            axisInd = []
            
            pNum = int(len(r)/3)
            for ii in range(pNum-1):
                p0 = r[ii*3:ii*3+3]
                p1 = r[(ii+1)*3:(ii+1)*3+3]
                dist0 = 10000
                for jj in range(np.shape(self.longAxis_)[0]):
                    p = self.longAxis_[jj]
                    dist = self.distance(p, p0)
                    if dist < dist0:
                        dist0 = dist
                        ind = jj                        
                # p2 = self.longAxis_[ind]
                # if ind < np.shape(self.longAxis_)[0] - 1:
                #     p3 = self.longAxis_[ind+1]
                # else:
                #     p3 = self.longAxis_[ind-1]
                if 0 < ind < np.shape(self.longAxis_)[0]-1:
                    p2 = self.longAxis_[ind-1]
                    p3 = self.longAxis_[ind+1]
                elif ind == 0:
                    p2 = self.longAxis_[ind]
                    p3 = self.longAxis_[ind+1]
                else:
                    p2 = self.longAxis_[ind]
                    p3 = self.longAxis_[ind-1]                    
                vec1 = np.array(p1)-np.array(p0)    
                vec2 = np.array(p2)-np.array(p3) 
                ang = self.angle(vec1, vec2, deg=True)
                if ang > 90:
                    ang = 180 - ang
                ang_.append(ang)
                dist_= self.distance(p0, p1)
                len_.append(dist_)
                TransComponent.append(dist_*abs(math.sin(np.deg2rad(ang))))
                LongComponent.append(dist_*abs(math.cos(np.deg2rad(ang))))
                axisInd.append(ind)
                if ang < 45:
                    label.append(0)
                else:
                    label.append(1)                    
                if ang < 30:
                    label_.append(0)
                elif ang > 60:
                    label_.append(1)
            if label:
                label.append(1-label[-1])
            if label_:
                label_.append(1-label_[-1])
            self.ang_.append(ang_)
            self.len_.append(len_)
            self.TransComponent.append(TransComponent)
            self.LongComponent.append(LongComponent)
            self.axisInd.append(axisInd)
            # In[1-1]
            ii = 0
            self.somaLabel = label[0]
            while ii < len(label):
                edge0 = SwcLoader.Edge()
                edge1 = SwcLoader.Edge()
                line0 = []; line1 = []
                if ii < len(label):
                    while label[ii] == 1:
                        line1.extend(r[ii*3:ii*3+3])
                        point[2:5] = r[ii*3:ii*3+3]  
                        p = SwcLoader.Point(point)                          
                        edge1.addPoint(p)
                        ii += 1
                        if ii > len(label)-1:
                            break
                        if label[ii] == 0:
                            line1.extend(r[ii*3:ii*3+3])
                            point[2:5] = r[ii*3:ii*3+3]  
                            p = SwcLoader.Point(point)                          
                            edge1.addPoint(p)                            
                    line1.extend(r[ii*3:ii*3+3])
                    if len(line1) > 3:
                        length_ = 0
                        for jj in range(int(len(line1)/3)-1):
                            p0 = line1[jj*3:jj*3+3]
                            p1 = line1[(jj+1)*3:(jj+1)*3+3]
                            length_ += self.distance(p0, p1)
                            if length_ > lenThres:
                                self.lines1.append(line1)
                                self.edges1.append(edge1)
                            else:
                                self.lines0.append(line1) 
                                self.edges0.append(edge1) 
                if ii < len(label):
                    while label[ii] == 0:
                        line0.extend(r[ii*3:ii*3+3])
                        point[2:5] = r[ii*3:ii*3+3]   
                        p = SwcLoader.Point(point)
                        edge0.addPoint(p)
                        ii += 1
                        if ii > len(label)-1:
                            break
                        if label[ii] == 1:
                            line0.extend(r[ii*3:ii*3+3])
                            point[2:5] = r[ii*3:ii*3+3]  
                            p = SwcLoader.Point(point)                          
                            edge0.addPoint(p)
                    line0.extend(r[ii*3:ii*3+3])
                    if len(line0) > 3:
                        length_ = 0
                        for jj in range(int(len(line0)/3)-1):
                            p0 = line0[jj*3:jj*3+3]
                            p1 = line0[(jj+1)*3:(jj+1)*3+3]
                            length_ += self.distance(p0, p1)
                            if length_ > lenThres:
                                self.lines0.append(line0) 
                                self.edges0.append(edge0) 
                            else:
                                self.lines1.append(line0) 
                                self.edges1.append(edge0) 
        #    # In[1-2]
            ii = 0
            while ii < len(label_):
                edge0 = SwcLoader.Edge()
                edge1 = SwcLoader.Edge()
                line0 = []; line1 = []
                if ii < len(label_):
                    while label_[ii] == 1:
                        line1.extend(r[ii*3:ii*3+3])
                        point[2:5] = r[ii*3:ii*3+3]  
                        p = SwcLoader.Point(point)                          
                        edge1.addPoint(p)
                        ii += 1
                        if ii > len(label_)-1:
                            break
                        if label[ii] == 0:
                            line1.extend(r[ii*3:ii*3+3])
                            point[2:5] = r[ii*3:ii*3+3]  
                            p = SwcLoader.Point(point)                          
                            edge1.addPoint(p)     
                    line1.extend(r[ii*3:ii*3+3])
                    if len(line1) > 3:
                        length_ = 0
                        for jj in range(int(len(line1)/3)-1):
                            p0 = line1[jj*3:jj*3+3]
                            p1 = line1[(jj+1)*3:(jj+1)*3+3]
                            length_ += self.distance(p0, p1)
                            if length_ > lenThres:
                                self.lines1_.append(line1)
                                self.edges1_.append(edge1)
                            else:
                                self.lines0.append(line1) 
                                self.edges0.append(edge1) 
                if ii < len(label_):
                    while label_[ii] == 0:
                        line0.extend(r[ii*3:ii*3+3])
                        point[2:5] = r[ii*3:ii*3+3]   
                        p = SwcLoader.Point(point)
                        edge0.addPoint(p)
                        ii += 1
                        if ii > len(label_)-1:
                            break
                        if label[ii] == 1:
                            line0.extend(r[ii*3:ii*3+3])
                            point[2:5] = r[ii*3:ii*3+3]  
                            p = SwcLoader.Point(point)                          
                            edge0.addPoint(p)
                    line0.extend(r[ii*3:ii*3+3])
                    if len(line0) > 3:
                        length_ = 0
                        for jj in range(int(len(line0)/3)-1):
                            p0 = line0[jj*3:jj*3+3]
                            p1 = line0[(jj+1)*3:(jj+1)*3+3]
                            length_ += self.distance(p0, p1)
                            if length_ > lenThres:
                                self.lines0_.append(line0)  
                                self.edges0_.append(edge0)  
                            else:
                                self.lines1.append(line0) 
                                self.edges1.append(edge0)         
        return self.edges0, self.edges1, self.edges0_, self.edges1_, self.ang_,\
            self.len_, self.lines0, self.lines1, self.lines0_, self.lines1_,\
            self.TransComponent, self.LongComponent, self.axisInd   
            
    def saveResult(self):
        # In[1-2] save lines
        with open(self.dirName + self.routeFile + '_ang_len_lines0_And_lines1_.pkl','wb') as f: 
            pickle.dump([self.ang_, self.len_, self.lines0, self.lines1, self.lines0_, self.lines1_],f)
    
    def renderLines(self,lines0,lines1):
        # In[2] render  
        neuronvis = nv.neuronVis((800,600))  
        neuronvis.addRegion(self.regionNameColor[0],self.regionNameColor[1])
        for line_ in lines0:
            ga = GeometryAdapter.GeometryAdapter()
            ga.geometry.drawModel='lines'
            neuronvis.render.setLineWidth(1)
            for ii in range(int(len(line_)/3)-1):    
                ga.geometry.addPoint(line_[ii*3:ii*3+3],color = [1,0,0])    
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
        neuronvis.render.setBackgroundColor([1,1,1])
        neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
        neuronvis.render.savepng(self.dirName+self.routeFile+'_dorsal.png')
        neuronvis.render.setLookAt(eye=(0,0,-20000),center=(0,0,0),up=(-1,0,0)) # left
        neuronvis.render.savepng(self.dirName+self.routeFile+'_left.png')
        neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
        neuronvis.render.savepng(self.dirName+self.routeFile+'_posterior.png')
        # neuronvis.render.run()
        # neuronvis.render.closeWindow()
        return neuronvis
    
    def renderEdges(self,edges0 = [],edges1 = [],pngName = '',lineWidth = 1, axis_ = True, neuronvis = []):
        # In[2] render  
        if self.somaLabel == 0:
            somaHide0 = True
            somaHide1 = False
        else:
            somaHide0 = False
            somaHide1 = True
        if not neuronvis:
            neuronvis = nv.neuronVis((800,600))  
            neuronvis.addRegion(self.regionNameColor[0],self.regionNameColor[1])
        if edges0:
            newneuron=SwcLoader.NeuronTree()
            newneuron.edges = edges0
            newneuron.rootAxonEdge = edges0[0]
            newneuron.root = edges0[0].data[0]
            neuronvis.addNeuronTree(newneuron,'temp',color=[1,0,0],somaHide=somaHide0,somaColor=[0,0,1])
        if edges1:
            newneuron=SwcLoader.NeuronTree()
            newneuron.edges = edges1
            newneuron.rootAxonEdge = edges1[0]
            newneuron.root = edges1[0].data[0]
            neuronvis.addNeuronTree(newneuron,'temp',color=[0,1,0],somaHide=somaHide1,somaColor=[0,0,1])
        neuronvis.render.setLineWidth(lineWidth)
        neuronvis.render.setBackgroundColor([1,1,1])
        
        neuronvis.clear(root=True,neurons=False,regions=False)
        if len(pngName) > 0:
            neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
            neuronvis.render.savepng(self.dirName+self.routeFile+'_CA_1/'+pngName+'_dorsal.png')
            neuronvis.render.setLookAt(eye=(0,0,-20000),center=(0,0,0),up=(-1,0,0)) # left
            neuronvis.render.savepng(self.dirName+self.routeFile+'_CA_1/'+pngName+'_left.png')
            neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
            neuronvis.render.savepng(self.dirName+self.routeFile+'_CA_1/'+pngName+'_posterior.png')
            
        if axis_:
            ga = GeometryAdapter.GeometryAdapter() # axis-x
            ga.geometry.drawModel='lines'
            ga.geometry.addPoint([2000,5000,6000],color = [1,0,0])
            ga.geometry.addPoint([3500,5000,6000],color = [1,0,0])
            ga.geometry.addIndex(0)
            ga.geometry.addIndex(1)
            neuronvis.render.addGeometry(ga.geometry)
            ga = GeometryAdapter.GeometryAdapter() # axis-y
            ga.geometry.drawModel='lines'
            ga.geometry.addPoint([2000,5000,6000],color = [0,1,0])
            ga.geometry.addPoint([2000,6500,6000],color = [0,1,0])
            ga.geometry.addIndex(0)
            ga.geometry.addIndex(1)
            neuronvis.render.addGeometry(ga.geometry)
            ga = GeometryAdapter.GeometryAdapter() # axis-z
            ga.geometry.drawModel='lines'
            ga.geometry.addPoint([2000,5000,6000],color = [0,0,1])
            ga.geometry.addPoint([2000,5000,7500],color = [0,0,1])
            ga.geometry.addIndex(0)
            ga.geometry.addIndex(1)
            neuronvis.render.addGeometry(ga.geometry)
        
        # neuronvis.render.run()
        # neuronvis.render.closeWindow()
        return neuronvis
                    
