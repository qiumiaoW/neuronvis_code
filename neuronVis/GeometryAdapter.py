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
		self.mirrorToRight=False
		
	def setMirrorToRight(self,mirrorToRight):
		self.mirrorToRight=mirrorToRight

	def readFile(self,filename,somaHide=False,axonHide=False):
		self.geometry.name=filename
		neuron = NeuronTree()
		neuron.readFile(filename)
		neuron.somaHide = somaHide
		neuron.axonHide = axonHide
		self.parse(neuron)

	def readByID(self,sampleid,neuronid,somaHide=False,axonHide=False):
		self.geometry.name=sampleid+'-'+neuronid
		iondata =IONData()
		neuron = iondata.getNeuronTreeByID(sampleid, neuronid)
		neuron.somaHide = somaHide
		neuron.axonHide = axonHide
		self.parse(neuron)
		pass

	def parse(self,neuron):
		mirror=False
		if neuron.root.z<5700 and self.mirrorToRight:
			mirror=True
# <<<<<<< Updated upstream
		meshdata = create_sphere(radius=neuron.somaRadius)
# =======
# 		meshdata = create_sphere(radius=100.0)
# >>>>>>> Stashed changes
		rootxyz = neuron.root.xyz.copy()
		if mirror:
			rootxyz[2]=11400-rootxyz[2]
		self.geometry.vertex=(meshdata.get_vertices()+rootxyz)
		self.geometry.index=meshdata.get_faces()
		self.geometry.normal=meshdata.get_vertex_normals()
		self.geometry.drawModel='triangles'
		self.geometry.type=0
		self.geometry.hide = neuron.somaHide

		axon = Node.Geometry()
		axon.drawModel='lines'
		axon.hide = neuron.axonHide
		axon.type=1
		self.geometry.addChild(axon)
		start=0

		for edge in neuron.edges:
			edgestart=0
			for point in edge:
				if point.type != 3: # excluding dendrite (type=3)
					xyz = point.xyz.copy()
					if mirror:
						xyz[2]=11400-xyz[2]
					axon.addPoint(xyz)
					if edgestart>0:
						axon.addIndex(start-1)
						axon.addIndex(start)
					start=start+1
					edgestart=edgestart+1
			if len(point.children)>0:
				for child in point.children:
					if point.type != 3: # excluding dendrite (type=3)
						xyz = child.xyz.copy()
						if mirror:
							xyz[2]=11400-xyz[2]
						axon.addPoint(xyz)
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