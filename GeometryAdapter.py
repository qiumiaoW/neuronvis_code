from vispy.geometry import MeshData
import swcloader
import iondata as IONdata
class GeometryAdapter:
	def __init__(self):
		self.xyz =[]
		self.index=[]

	def readFile(self,filename):
		neuron = swcloader.NeuronTree()
		neuron.readFile(filename)
		self.parse(neuron)

	def readByID(self,sampleid,neuronid):
		iondata =IONdata.IONData()
		swc = iondata.getNeuronByID(sampleid, neuronid)
		neuron = swcloader.NeuronTree()
		neuron.readSWC(swc)
		self.parse(neuron)
		pass
	def parse(self,neuron):
		start=0

		for edge in neuron.edges:
			edgestart=0
			for point in edge:
				self.xyz.append(point.xyz)
				if edgestart>0:
					self.index.append(start-1)
					self.index.append(start)
				start=start+1
				edgestart=edgestart+1

if __name__=="__main__":
	geo = GeometryAdapter()
	geo.readFile('./resource/033.swc')
	geo.readByID('192106','012.swc')
	pass