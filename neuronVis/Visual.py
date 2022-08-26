import os,sys ,random
import platform as pf
from Render import *
from RenderGL import *
from vispy import app,gloo,io
from SwcLoader import *
from GeometryAdapter import GeometryAdapter 
from IONData import IONData
import NeuronProcess
if hasattr(sys.modules[__name__], '__file__'):
	_file_name = __file__
else:
	_file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)



class neuronVis:
	def __init__(self,size=(800,600),renderModel=0):
		if pf.system()=='Windows' or pf.system()=='Linux':
			self.render = RenderGL(size=size,renderModel=renderModel)
		elif pf.system()=='Darwin':
			self.render = Render(size=size)

		self.regionID2Name={}
		self.regionName2ID={}
		self.Region()
		self.neurons={}
		self.regions={}
		self.regions['root']=self.render.rootMesh
		self.colorIndex = 0
		self.colormap = [
			[1, 0, 0], [0, 1, 0], [0, 0, 1],
			[1, 1, 0], [0, 1, 1], [1, 0, 1]
		]
		
	def addNeuronByList(self,neurons,color=None,somaColor=None,axonColor=None,dendriteColor=None,mirrorToRight=False,somaHide=False,axonHide=False,dendriteHide=False):
		colorTag = False
		for neuron in neurons:
# 			color=[random.random(),random.random(),random.random()]
			if color is None or colorTag:
				colorTag = True
				color = self.colormap[self.colorIndex]
				self.colorIndex = (self.colorIndex+1) % len(self.colormap)
			self.addNeuronByID(neuron['sampleid'],neuron['name'],color,somaColor,axonColor,dendriteColor,mirrorToRight,somaHide,axonHide,dendriteHide)

	def addNeuronByID(self,sampleid,neuronid,color=[1.0,1.0,1.0],somaColor=None,axonColor=None,dendriteColor=None,mirrorToRight=False,somaHide=False,axonHide=False,dendriteHide=False):
		ga = GeometryAdapter()
		ga.axonColor = axonColor
		ga.dendriteColor = dendriteColor
		ga.somaColor=somaColor
		ga.setMirrorToRight(mirrorToRight)
		ga.readByID(sampleid,neuronid,somaHide,axonHide,dendriteHide)
		ga.geometry.name=sampleid+'-'+neuronid
		self.neurons[ga.geometry.name]=ga.geometry
		self.render.addGeometry(ga.geometry,color)
	
	def addNeuron(self,name='name',color=[1.0,1.0,1.0],somaColor=None,axonColor=None,dendriteColor=None,mirrorToRight=False):
		ga = GeometryAdapter()
		ga.axonColor = axonColor
		ga.dendriteColor = dendriteColor
		ga.somaColor=somaColor
		ga.setMirrorToRight(mirrorToRight)
		ga.readFile(name)
		ga.geometry.name=name
		ga.geometry.color=color
		self.neurons[name]=ga.geometry
		self.render.addGeometry(ga.geometry,color)
	def addNeuronTree(self,neuronTree,name='name',color=[1.0,1.0,1.0],somaColor=None,axonColor=None,dendriteColor=None,mirrorToRight=False,depthIntensity=False,somaHide=False):
		ga = GeometryAdapter()
		ga.axonColor = axonColor
		ga.dendriteColor = dendriteColor
		ga.somaColor=somaColor
		ga.setMirrorToRight(mirrorToRight)
		ga.depthIntensity=depthIntensity
		neuronTree.somaHide = somaHide
		ga.parse(neuronTree)
		ga.geometry.name=name
		ga.geometry.color=color
		self.neurons[name]=ga.geometry
		self.render.addGeometry(ga.geometry,color)

	def addRegion(self,name='name',color=[1.0,1.0,1.0]):
		iondata = IONData()
		regionFileName=iondata.getFileFromServer('allobj/'+str(self.regionName2ID[name][0])+'.obj')
		# regionFileName = CURRENT_FILE_PATH+'/../resource/allobj/'+str(self.regionName2ID[name][0])+'.obj'
		geo  = self.render.loadGeometry(regionFileName[1])
		geo.name=name
		self.regions[name]=geo
		self.render.addGeometry(geo,color)
		pass
	def clear(self,root=False,neurons=True,regions=True):
		if root:
			self.regions['root'].Geometry.setHide(True)
		if neurons:
			# del self.neurons
			removeneuron=[]
			for neuronhandle in self.render.geometries:
				if neuronhandle.Geometry.type!=-1:
					removeneuron.append(neuronhandle)
			for neuron in removeneuron:
				self.render.geometries.remove(neuron)
			removeneuron=[]
			# for name,neuron in self.neurons.items():
			# 	del neuron
		if regions:
			for name,region in self.regions.items():
				if name!='root':
					region.setHide(True)


	def Region(self):
		if len(self.regionID2Name)==0:
			lines=[]
			iondata = IONData()
			regionFileName=iondata.getFileFromServer('annot.txt')
			with open(regionFileName[1], 'r') as file_to_read:
			#   while True:
				lines = file_to_read.readlines()
			for line in lines:
				linetmp=line[:-1].split(":")
				self.regionID2Name[int(linetmp[0])]=[linetmp[1],linetmp[2]]
				self.regionName2ID[linetmp[2]]=[int(linetmp[0]),linetmp[1]]




if __name__=="__main__":
	import Visual as nv
	import json
	neuronvis = nv.neuronVis(size=(1600,1200),renderModel=1)

	neuronvis.render.setBackgroundColor((0.0,0.20,0.5,1.0))
	# neuronvis.addRegion('CA1',[0.5,1.0,0.5])
	iondata = IONData()
	# f=open('../resource/pfcsubtype60.json', encoding='gbk')
	# neurons=[]
	# neurons = json.load(f)
	neurons=iondata.getNeuronListBySampleID('211985')
	
	neuronvis.render.setLookAt((5000,0,15000),(5000,0,0),(0,-1,0))
	for neuron in neurons[36:37]:
		neuronT = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
		# NeuronProcess.CalculateBranchMaxDepth(neuronT)
		neuronvis.addNeuronTree(neuronT,'200313-083.swc',somaColor=[1,0,0],axonColor=[0,1,0],dendriteColor=[0,0,1])
		# neuronvis.addNeuronByID('200313','083.swc',color=[1,0,0],somaHide=False,axonHide=False,dendriteHide=False)
		# neuronvis.render.setView('left')
		neuronvis.render.savepng('../resource/'+neuron['sampleid']+ neuron['name']+'.png')
		# neuronvis.clear()
	# neuronvis.render.setView('dorsal')
	# neuronvis.render.savepng('../resource/test4.png')
	# neuronvis.clear()
	# neuronvis.render.setBackgroundColor([1.0,1.0,1.0])
	# neuronvis.render.savepng('../resource/test4.png')

	neuronvis.render.run()

	pass