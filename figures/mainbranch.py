import sys,copy,os
if hasattr(sys.modules[__name__], '__file__'):
	_file_name = __file__
else:
	_file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")

import IONData,Scene,SwcLoader
import NeuronProcess
if __name__=="__main__":
	import Visual as nv
	import json
	neuronvis = nv.neuronVis(renderModel=1)

	neuronvis.render.setBackgroundColor((0.0,0.20,0.5,1.0))
	# neuronvis.addRegion('CA1',[0.5,1.0,0.5])
	iondata = IONData.IONData()
	# f=open('../resource/pfcsubtype60.json', encoding='gbk')
	# neurons=[]
	# neurons = json.load(f)
	# neurons=iondata.getNeuronListBySampleID('211190')
	neurons= Scene.scene2List('../resource/scene/cluster5_spcd20220628_spcd.nv')
	neuronvis.render.setLookAt((5000,0,15000),(5000,0,0),(0,-1,0))

#In[0]
	for neuron in neurons[0:-1]:
		neuronT = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
		neuronT.dendriteHide=True
		NeuronProcess.CalculateBranchMaxDepth(neuronT)
		route=[]
		if neuronT.rootAxonEdge is None:
			continue
		for edge in neuronT.edges:

			if edge.maxDepth>neuronT.rootAxonEdge.maxDepth*0.5:
				route.append(edge)
			pass

		newneuron=SwcLoader.NeuronTree()
		if len(route):
			newneuron.edges= route
			newneuron.rootAxonEdge = neuronT.rootAxonEdge
			newneuron.root=neuronT.root
		neuronvis.addNeuronTree(newneuron,'200313-083.swc',depthIntensity=False)

		# neuronvis.render.setView('left')
		# neuronvis.render.savepng('../resource/scene/'+neuron['sampleid']+ neuron['name']+'0.5.png')
		# neuronvis.clear()
	neuronvis.render.run()

#In[1]
