import sys
# add the path
sys.path.append(r"d:/neuron_analysis/neuron-vis/neuronVis")

from neuronVis.Visual import *

neuronvis = neuronVis()
# neuronvis.render.setBackgroundColor((0.0,0.20,0.5,1.0))
neuronvis.addRegion('CA2',[0.5,1.0,0.5])
neuronvis.addNeuron('d:/neuron_analysis/neuron-vis/resource/033.swc')
neuronvis.render.savepng('d:/neuron_analysis/neuron-vis/resource/test.png')
neuronvis.render.setView('posterior')
# neuronvis.render.setLookAt()
neuronvis.addNeuron('d:/neuron_analysis/neuron-vis/resource/192092-012.swc',[1.0,1.0,0.0])
neuronvis.addNeuronByID('192106','011.swc',[1.0,1.0,0.0])
