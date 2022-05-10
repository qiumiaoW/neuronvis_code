import sys
sys.path.append(r"D:/project/python/neuronVis/neuronVis")
from neuronVis.IONData import  IONData 
from neuronVis import SwcLoader
iondata =IONData()
neuronlist=iondata.getNeuronListBySampleID('192106')

from neuronVis import Visual as nv

neuronvis = nv.neuronVis()
# neuronvis.render.setBackgroundColor((0.0,0.20,0.5,1.0))
neuronvis.addRegion('CA2',[0.5,1.0,0.5])
neuronvis.addNeuron('./resource/033.swc')

neuronvis.render.setView('posterior')
# neuronvis.render.setLookAt()
neuronvis.addNeuron('./resource/192092-012.swc',[1.0,1.0,0.0])
neuronvis.addNeuronByID('192106','011.swc',[1.0,1.0,0.0])


neuronvis.render
nv.app.run()