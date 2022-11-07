# -*- coding: utf-8 -*-
"""
Created on Thu Sep 29 14:07:38 2022

@author: pc
"""

import sys,copy,os,inspect
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")
import Visual as nv
import GeometryAdapter
import SwcLoader
import BrainRegion as BR 
import numpy as np


class RenderEdges:
    
    def __init__(self):
        self.regionName = 'TH'
        self.regionColor = [1,0.5,1]
        self.br = BR.BrainRegion()
        self.br.praseJson()
        
    def setRegion(self,regionName='TH',regionColor=[1,0.5,1]):
        self.regionName = regionName
        self.regionColor = regionColor
        print('Region name:',regionName)
        
    def getRegionMask(self,regionName=[]):
        if not regionName:
            regionName = self.regionName
        self.regionName = regionName
        br1= self.br.getRegion(regionName)
        if regionName:
            br1.annotation()
            self.allBr = br1.readdata.astype(np.uint8) 
            print('Region(left) mask of:',regionName)
            return self.allBr
        else:
            print('Please give the region name.')
        
    def tree2edges(self,tree,side='bilateral'):
        self.edges = []
        mid = self.allBr.shape[2]
        for edge in tree.edges:
            if edge.data[0].type == 3:
                continue
            edge_ = SwcLoader.Edge()
            for p in edge.data:
                x = int(p.x/10); y = int(p.y/10); z = int(p.z/10)
                if 'right' in side:
                    if z > mid:
                        z = 2*mid - z
                    else:   
                        continue
                elif 'bi' in side:
                    if z > mid:
                        z = 2*mid - z
                if x >= self.allBr.shape[0] or y >= self.allBr.shape[1] or z >= self.allBr.shape[2]:
                    continue
                if self.allBr[x,y,z] == 1:
                    edge_.addPoint(p)
                else:
                    if edge_.data:
                        self.edges.append(edge_)
                    edge_ = SwcLoader.Edge()
            if edge_.data:
                self.edges.append(edge_)
        return self.edges
    
    def buildTree(self,edges=[],somaHide=True):
        if not edges:
            edges = self.edges
        self.edges = edges
        newTree = SwcLoader.NeuronTree()
        newTree.edges = edges
        newTree.rootAxonEdge = edges[0]
        newTree.root = edges[0].data[0]
        self.tree = newTree
        self.somaHide = somaHide

    def renderTree(self,tree=[],lineWidth=2,color=[0,0.5,0],somaColor=[1,1,1],backgroundColor=[1,1,1],clearRoot=True,axis_=False,neuronvis=[]):        
        if not neuronvis:
            neuronvis = nv.neuronVis((800,600))  
        if self.regionName:
            neuronvis.addRegion(self.regionName,self.regionColor)
        if not tree:
            tree = self.tree
        self.tree = tree
        
        neuronvis.addNeuronTree(tree,'temp',color=color,somaHide=self.somaHide,somaColor=somaColor)        
        neuronvis.render.setLineWidth(lineWidth)
        neuronvis.render.setBackgroundColor(backgroundColor)        
        neuronvis.clear(root=clearRoot,neurons=False,regions=False)
            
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
        
        self.neuronvis = neuronvis
        return neuronvis
    
    def render3D(self,neuronvis=[]):
        if not neuronvis:
            neuronvis = self.neuronvis
        neuronvis.render.run()
        # neuronvis.render.closeWindow()
        
    def save3View(self,dirName,pngName,neuronvis=[]):
        if not neuronvis:
            neuronvis = self.neuronvis
        neuronvis.render.setLookAt(eye=(0,-10000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
        neuronvis.render.savepng(dirName+pngName+'_dorsal.png')
        neuronvis.render.setLookAt(eye=(0,0,-10000),center=(0,0,0),up=(-1,0,0)) # left
        neuronvis.render.savepng(dirName+pngName+'_left.png')
        neuronvis.render.setLookAt(eye=(10000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
        neuronvis.render.savepng(dirName+pngName+'_posterior.png')