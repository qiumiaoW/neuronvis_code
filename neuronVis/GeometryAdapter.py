import sys,os
import numpy as np
from vispy.geometry import MeshData,create_sphere
from SwcLoader import *

from IONData  import IONData
import Node
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
class GeometryAdapter:
	def __init__(self):
		self.geometry = Node.Geometry()


	def readFile(self,filename):
		self.geometry.name=filename
		neuron = NeuronTree()
		neuron.readFile(filename)
		self.parse(neuron)

	def readByID(self,sampleid,neuronid):
		self.geometry.name=sampleid+'-'+neuronid
		iondata =IONData()
		swc = iondata.getNeuronByID(sampleid, neuronid)
		neuron = NeuronTree()
		neuron.readSWC(swc)
		self.parse(neuron)
		pass

	def parse(self,neuron):
		
		meshdata = create_sphere(radius=100.0)
		self.geometry.vertex=(meshdata.get_vertices()+neuron.root.xyz)
		self.geometry.index=meshdata.get_faces()
		self.geometry.normal=meshdata.get_vertex_normals()
		self.geometry.drawModel='triangles'
		self.geometry.type=0
		axon = Node.Geometry()
		axon.drawModel='lines'
		axon.type=1
		self.geometry.addChild(axon)
		start=0
		for edge in neuron.edges:
			edgestart=0
			for point in edge:
				axon.addPoint(point.xyz)
				if edgestart>0:
					axon.addIndex(start-1)
					axon.addIndex(start)
				start=start+1
				edgestart=edgestart+1
			if len(point.children)>0:
				for child in point.children:
					axon.addPoint(child.xyz)
					axon.addIndex(start-1)
					axon.addIndex(start)
					start=start+1
				# if len(point.children)>1:
				# 	print(point.children[1].xyz)
if __name__=="__main__":
	geo = GeometryAdapter()
	geo.readFile(CURRENT_FILE_PATH+"/../resource/033.swc")
	geo.readByID('192106','012.swc')

	pass
