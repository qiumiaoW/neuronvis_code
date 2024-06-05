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
import Node
import scipy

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
        
    def getRegionMask(self,regionName=[],regionID=None,dilateRadius=[],iterations=1):
        if not regionName:
            regionName = self.regionName
        self.regionName = regionName
        br1= self.br.getRegion(name=regionName,id=regionID)
        if regionName:
            br1.annotation()
            allBr_ = br1.readdata.astype(np.uint8) 
            self.allBr = allBr_
            if dilateRadius:
                dilation = scipy.ndimage.binary_dilation(allBr_, structure=np.ones(dilateRadius),iterations=iterations)
                self.allBr = dilation
            print('Region(left) mask of:',regionName)
            return self.allBr
        else:
            print('Please give the region name.')
        
    def tree2edges(self,tree,side='bilateral',mirrorSomaTo='right',brMicron=10): # side: brain region
        self.edges = []
        mid = self.allBr.shape[2]
        mirror = False
        if tree.root.z < mid*10 and 'ri' in mirrorSomaTo:
            mirror = True
        if tree.root.z > mid*10 and 'le' in mirrorSomaTo:
            mirror = True
        point = np.zeros(7); point[1] = 12
        for edge in tree.edges:
            # if edge.data[0].type == 3:
            #     continue
            edge_ = SwcLoader.Edge()
            for p in edge.data:
                xyz = p.xyz.copy()
                if mirror:
                    xyz[2] = 2*brMicron*mid - xyz[2]
                x = int(xyz[0]/brMicron); y = int(xyz[1]/brMicron); z = int(xyz[2]/brMicron)
                if 'right' in side:
                    if z > mid:
                        z = 2*mid - z # mirror to left
                    else:   
                        continue
                elif 'left' in side:
                    pass
                elif 'bi' in side:
                    if z > mid:
                        z = 2*mid - z # mirror to left
                if x >= self.allBr.shape[0] or y >= self.allBr.shape[1] or z >= self.allBr.shape[2]:
                    continue
                if self.allBr[x,y,z]:
                    point[2:5] = xyz
                    p1 = SwcLoader.Point(point)
                    edge_.addPoint(p1)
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

    def renderTree(self,tree=[],lineWidth=2,color=[0,0.5,0],somaColor=[1,1,1],backgroundColor=[1,1,1],clearRoot=False,clearRegion=False,axis_=False,neuronvis=[],clip=[]):        
        tag = False
        if not neuronvis:
            neuronvis = nv.neuronVis((1200,900),renderModel=0)  
            tag = True
        if self.regionName and tag:
            neuronvis.addRegion(self.regionName,self.regionColor)
        if not tree:
            tree = self.tree
        self.tree = tree
        
        neuronvis.addNeuronTree(tree,'temp',color=color,somaHide=self.somaHide,somaColor=somaColor)        
        neuronvis.render.setLineWidth(lineWidth)
        neuronvis.render.setBackgroundColor(backgroundColor)        
        neuronvis.clear(root=clearRoot,neurons=False,regions=clearRegion)
            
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
        if clip: # [0,0,-1,5700.0] remove right, [0,0,1,-5700.0] remove left
            neuronvis.render.setClip(enable=True,clipplane=clip)
        self.neuronvis = neuronvis
        return neuronvis
    
    def addAxis(self,neuronvis=[]):
        if not neuronvis:
            neuronvis = self.neuronvis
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
        
    def render3D(self,neuronvis=[]):
        if not neuronvis:
            neuronvis = self.neuronvis
        neuronvis.render.run()
        # neuronvis.render.closeWindow()
        
    def save3View(self,dirName,pngName,dist=15000,neuronvis=[]):
        if not neuronvis:
            neuronvis = self.neuronvis
        neuronvis.render.setLookAt(eye=(0,-1*dist,0),center=(0,0,0),up=(-1,0,0)) # dorsal
        neuronvis.render.savepng(dirName+'dorsal_'+pngName+'.png')
        neuronvis.render.setLookAt(eye=(0,0,-1*dist),center=(0,0,0),up=(-1,0,0)) # left
        neuronvis.render.savepng(dirName+'left_'+pngName+'.png')
        neuronvis.render.setLookAt(eye=(0,0,+1*dist),center=(0,0,0),up=(-1,0,0)) # right
        neuronvis.render.savepng(dirName+'right_'+pngName+'.png')
        neuronvis.render.setLookAt(eye=(1*dist,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
        neuronvis.render.savepng(dirName+'posterior_'+pngName+'.png')
        
        
    def buildDendrite(self,tree,trans=[],mirror=False,somaHide=True):
        if not trans:
            trans = tree.root.xyz
        point_ = np.zeros(7); point_[1] = 3
        dendrite = []
        for edge in tree.edges:
            dendrite_ = SwcLoader.Edge()
            if edge.data[0].type!=3:
                continue
            for index in range(len(edge.data)):
                point = edge.data[index]
                prepoint = point
                if index>0:
                    prepoint=edge.data[index-1]
                normal = [prepoint.x-point.x,prepoint.y-point.y,prepoint.z-point.z]
                if normal[0]==0 and normal[1]==0 and normal[2]==0:
                    normal=[0,0,1]

                xyz = point.xyz.copy()
                if mirror:
                    xyz[2]=11400-xyz[2]
                xyz_ = list(np.asarray(xyz)+np.asarray(trans)-np.asarray(tree.root.xyz))
                point_[2:5] = xyz_
                p1 = SwcLoader.Point(point_)
                dendrite_.addPoint(p1)
            if len(point.children)>0:
                for child in point.children:
                    xyz = child.xyz.copy()
                    if mirror:
                        xyz[2]=11400-xyz[2]
                    xyz_ = list(np.asarray(xyz)+np.asarray(trans)-np.asarray(tree.root.xyz))
                    point_[2:5] = xyz_
                    p1 = SwcLoader.Point(point_)
                    dendrite_.addPoint(p1)
            dendrite.append(dendrite_)        
        self.somaHide = somaHide
        if not dendrite:
            self.dendrite = []
            return
        dendriteTree = SwcLoader.NeuronTree()
        dendriteTree.edges = dendrite
        dendriteTree.rootAxonEdge = dendrite[0]
        dendriteTree.root = dendrite[0].data[0]
        self.dendrite = dendriteTree