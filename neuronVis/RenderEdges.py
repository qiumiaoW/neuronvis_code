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


class RenderEdges:
    
    def __init__(self):
        self.regionName = 'TH'
        self.regionColor = [1, 0, 1]
    
    def buildNeuron(self,edges,somaHide=True):
        newneuron = SwcLoader.NeuronTree()
        newneuron.edges = edges
        newneuron.rootAxonEdge = edges[0]
        newneuron.root = edges[0].data[0]
        self.neuron = newneuron
        self.somaHide = somaHide
        
    def setRegion(self,regionName,regionColor):
        self.regionName = regionName
        self.regionColor = regionColor

    def renderEdges(self,lineWidth=2,color=[0,0.5,0],somaColor=[1,1,1],backgroundColor=[1,1,1],clearRoot=True,axis_=False,neuronvis=[]):        
        if not neuronvis:
            neuronvis = nv.neuronVis((800,600))  
        if self.regionName:
            neuronvis.addRegion(self.regionName,self.regionColor)
        
        neuronvis.addNeuronTree(self.neuron,'temp',color=color,somaHide=self.somaHide,somaColor=somaColor)        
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