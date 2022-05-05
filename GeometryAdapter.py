from vispy.geometry import MeshData
import swcloader

class GeometryAdapter:
	def __init__(self,filename):
		neuron = swcloader.NeuronTree(filename)

		# print(neuron.xyz)
		self.xyz =[]
		self.index=[]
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
	geo = GeometryAdapter('./resource/033.swc')
	pass