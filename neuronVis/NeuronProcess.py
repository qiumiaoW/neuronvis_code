import SwcLoader
import numpy as np
class NeuronProcess:
	def __init__(self):
		pass
	def UpSampleFromNeuronTree(self,neuronTree,space=1.0):
		neuron=SwcLoader.NeuronTree()
		maxindex=0
		for p in neuronTree.points:
			if maxindex<p.index:
				maxindex=p.index
		print('maxindex:',maxindex)
		sum=0
		for edge in neuronTree.edges:
			newEdge=None

			start =np.array(edge[0].xyz)
			count=0
			# edgelength=0
			for point in edge:

				end=np.array(point.xyz)
				if start.tolist()!=end.tolist():
					sl=end-start
					pd = np.sqrt(np.sum(np.square(sl)))
					# edgelength=edgelength+pd
					sp = np.arange(0.001,pd,space)
					sp=np.append(sp,values=np.array(pd))/pd
					updata = np.transpose([sp])*sl
					updata=(updata+np.transpose(np.repeat(np.transpose([start]),len(sp),1)))
					# print(updata)
					if newEdge is None:
						newEdge=updata[:len(updata)]
					else:
						newEdge=np.concatenate((newEdge,updata[:len(updata)-2]))
					# print('newEdge',newEdge)
					start=updata[len(updata)-2]
					# break

			if newEdge is not None:

				start = SwcLoader.Point([edge[0].index,edge[0].type,newEdge[0][0],newEdge[0][1],newEdge[0][2],edge[0].ratio,edge[0].parentIndex])
				if start.parentIndex==-1:
					neuron.root=start
					
				edgep=[start]
				for p in newEdge[1:len(newEdge)-1]:
					maxindex=maxindex+1
					point=SwcLoader.Point([maxindex,edge[0].type,p[0],p[1],p[2],edge[0].ratio,edgep[len(edgep)-1].index])
					edgep[len(edgep)-1].children.append(point)
					edgep.append(point)
				tile = SwcLoader.Point([edge[len(edge)-1].index,edge[len(edge)-1].type,newEdge[len(newEdge)-1][0],newEdge[len(newEdge)-1][1],newEdge[len(newEdge)-1][2],edge[len(edge)-1].ratio,edge[len(edge)-1].parentIndex])
				edgep[len(edgep)-1].children.append(tile)
				tile.parentIndex=edgep[len(edgep)-1].index
				tile.parent=edgep[len(edgep)-1]
				
				neuron.edges.append(edgep)
			# print(edgelength,len(newEdge))
			# sum=sum+edgelength
			# break

		# print(sum)
		return neuron

	def UpSampleFromSwc(self,file):
		pass


if __name__ == "__main__":
	import IONData
	import SwcLoader
	import Render
	import GeometryAdapter
	from vispy import app
	iondata=IONData.IONData()
	swc = iondata.getNeuronByID('192106', '001.swc')
	iondata.getNeuronPropertyByID('192106', '001.swc')
	neuron = SwcLoader.NeuronTree()
	neuron.readSWC(swc)
	process = NeuronProcess()
	newneuron=process.UpSampleFromNeuronTree(neuron)

	ga = GeometryAdapter.GeometryAdapter()
	ga.parse(newneuron)
	ga1 = GeometryAdapter.GeometryAdapter()
	ga1.parse(neuron)
	ga.geometry.drawModel='points'
	ga1.geometry.drawModel='points'
	win=Render.Render()
	# win.addGeometry(ga.geometry)
	win.addGeometry(ga1.geometry,[0.0,1.0,0.0])
	app.run()