import sys,os
import numpy as np
from vispy.geometry import MeshData,create_sphere
from SwcLoader import *

from IONData  import IONData
import Node

colormap=[
[1,0,0],[0,1,0],[0,0,1],
[0,1,1],[1,0,1],
[0.5,0.5,0.5],[0,0,0],
[0.5,1,0],[1,0.5,0],[1,1,0],[0,0.5,1]
]

if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
class GeometryAdapter:
	def __init__(self):
		self.geometry = Node.Geometry()
		self.mirrorToRight=False
		self.depthIntensity=False
		self.somaColor=None
		self.axonColor=None
		self.dendriteColor=None
		self.width=1
	def setMirrorToRight(self,mirrorToRight):
		self.mirrorToRight=mirrorToRight

	def readFile(self,filename,somaHide=False,axonHide=False,dendriteHide=False):
		self.geometry.name=filename
		neuron = NeuronTree()
		neuron.readFile(filename)
		neuron.somaHide = somaHide
		neuron.axonHide = axonHide
		neuron.dendriteHide = dendriteHide
		self.parse(neuron)

	def readByID(self,sampleid,neuronid,somaHide=False,axonHide=False,dendriteHide=False):
		self.geometry.name=sampleid+'-'+neuronid
		iondata =IONData()
		neuron = iondata.getNeuronTreeByID(sampleid, neuronid)
		neuron.somaHide = somaHide
		neuron.axonHide = axonHide
		neuron.dendriteHide = dendriteHide
		self.parse(neuron)
		pass

	def parse(self,neuron):
		mirror=False
		if neuron.root.z<5700 and self.mirrorToRight:
			mirror=True
		meshdata = create_sphere(radius=neuron.somaRadius)
		rootxyz = neuron.root.xyz.copy()
		if mirror:
			rootxyz[2]=11400-rootxyz[2]
		self.geometry.vertex=(meshdata.get_vertices()+rootxyz)
		self.geometry.index=meshdata.get_faces()
		self.geometry.normal=meshdata.get_vertex_normals()
		self.geometry.drawModel='triangles'
		self.geometry.type=0
		self.geometry.hide = neuron.somaHide
		self.geometry.width = neuron.width
		if self.somaColor is not None:
			self.geometry.uniformColor = self.somaColor

		axon = Node.Geometry()
		axon.drawModel='lines'
		axon.hide = neuron.axonHide
		axon.type=1
		axon.width = neuron.width
		if self.axonColor is not None:
			axon.uniformColor=self.axonColor
		self.geometry.addChild(axon)
		dendrite = Node.Geometry()
		dendrite.drawModel='lines'
		dendrite.hide = neuron.dendriteHide
		dendrite.type=1
		dendrite.width = neuron.width

		if self.dendriteColor is not None:
			dendrite.uniformColor=self.dendriteColor
		self.geometry.addChild(dendrite)
		self.createAxon(axon,neuron,mirror,self.depthIntensity)
		self.createDendrite(dendrite,neuron,mirror)

	def createDendrite(self,dendrite,neuron,mirror):
		start=0

		for edge in neuron.edges:
			edgestart=0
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
				dendrite.addPoint(xyz)
				dendrite.addNormal(normal)
				if edgestart>0:
					dendrite.addIndex(start-1)
					dendrite.addIndex(start)
				start=start+1
				edgestart=edgestart+1
			if len(point.children)>0:
				for child in point.children:
					xyz = child.xyz.copy()
					if mirror:
						xyz[2]=11400-xyz[2]
					dendrite.addPoint(xyz)
					dendrite.addIndex(start-1)
					dendrite.addIndex(start)
					start=start+1

	def createAxon(self,axon,neuron,mirror,depthIntensity=False):
		if neuron.rootAxonEdge is None:
			return
		start=0

		for edge in neuron.edges:
			edgestart=0
			if edge.data[0].type!=1 and edge.data[0].type!=2 and edge.data[0].type!=0 and edge.data[0].type!=12 and edge.data[0].type!=10 and edge.data[0].type!=11:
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
					xyz[2]=11400-xyz[2];
				if depthIntensity:
					intensity = float(edge.maxDepth)/neuron.rootAxonEdge.maxDepth
					# axon.addPoint(xyz,color=[intensity,intensity,intensity])
					axon.addPoint(xyz,color=colormap[edge.maxDepth%11])
				else:
					axon.addPoint(xyz)
				axon.addNormal(normal)
				if edgestart>0:
					axon.addIndex(start-1)
					axon.addIndex(start)
				start=start+1
				edgestart=edgestart+1
			if len(point.children)>0:
				for child in point.children:
					xyz = child.xyz.copy()
					if mirror:
						xyz[2]=11400-xyz[2]
					if depthIntensity:
						intensity = float(edge.maxDepth)/neuron.rootAxonEdge.maxDepth
						# axon.addPoint(xyz,color=[intensity,intensity,intensity])
						axon.addPoint(xyz,color=colormap[edge.maxDepth%11])
					else:
						axon.addPoint(xyz)
					axon.addIndex(start-1)
					axon.addIndex(start)
					start=start+1

if __name__=="__main__":
	geo = GeometryAdapter()
	geo.readFile(CURRENT_FILE_PATH+"/../resource/033.swc")
	geo.readByID('192106','012.swc')

	pass