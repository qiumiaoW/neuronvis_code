import sys
sys.path.append(r'../neuronVis')

import neuronVis.Visual as nv
CURRENT_FILE_PATH = r''
neuronvis = nv.neuronVis()
# neuronvis.render.setBackgroundColor((0.0,0.20,0.5,1.0))
neuronvis.addRegion('CA1',[0.5,1.0,0.5])
neuronvis.addNeuron(r"D:\neuron_analysis\neuronCss\data_base\axis\axis100\CA1_UID382.right.axis.csv",[1.0,1.0,0.0])
#%%
neuronvis.addNeuron(CURRENT_FILE_PATH + "/../data_base/axis/axis100/CA1_UID382.right.axis.csv", [1.0, 1.0, 0.0])
# neuronvis.render.savepng(CURRENT_FILE_PATH+"/../resource/test.png")
neuronvis.render.setView('anterior')
neuronvis.render.setLookAt(eye=(0.,20000,0))
# neuronvis.render.setLookAt()
#neuronvis.addNeuron(CURRENT_FILE_PATH+"/../resource/192092-012.swc")
#neuronvis.addNeuronByID('sample','AA0002.swc')
# neuronvis.render.savepng(CURRENT_FILE_PATH+"/../resource/test2.png")
# neuronvis.clear()
neuronvis.render.savepng('../figures/test3.png')

neuronvis.render.run()
