import sys,copy,os
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")

import IONData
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
	neurons=iondata.getNeuronListBySampleID('211190')
	neuronvis.render.setLookAt((5000,0,15000),(5000,0,0),(0,-1,0))
	for neuron in neurons[1:12]:
		neuronT = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
		neuronT.dendriteHide=True
		NeuronProcess.CalculateBranchMaxDepth(neuronT)
		neuronvis.addNeuronTree(neuronT,'200313-083.swc',depthIntensity=True)
		# neuronvis.render.setView('left')
		neuronvis.render.savepng('../resource/'+neuron['sampleid']+ neuron['name']+'.png')
		# neuronvis.clear()
	neuronvis.render.run()

	pass