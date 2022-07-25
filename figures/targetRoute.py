import sys,copy,os
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")
import nrrd
import IONData
import BrainRegion
import NeuronProcess
import SwcLoader
if __name__=="__main__":
    import Visual as nv
    import json

    # neuronvis.addRegion('CA1',[0.5,1.0,0.5])
    iondata = IONData.IONData()
    br = BrainRegion.BrainRegion()
    br.praseJson()
    hybr = br.getRegion(name='HY')
    hybr.annotation()
    neurons=iondata.getNeuronListBySampleID('211190')
    newNeurons = []
    for neuron in neurons[0:-1]:
        neuronT = iondata.getNeuronTreeByID(neuron['sampleid'],neuron['name'])
        NeuronProcess.CalculateBranchMaxDepth(neuronT)
        hyedge = []
        maxorder =0
        for edge in neuronT.edges:
            terminal = edge.data[len(edge.data)-1]
            x= int(terminal.x/10)
            y=int(terminal.y/10)
            z=int(terminal.z/10)
            shape = hybr.readdata.shape
            if x>0 and x<shape[0] and y>0 and y<shape[1] and z>0 and z<shape[2] and hybr.readdata[x,y,z] and len(edge.data[len(edge.data)-1].children)==0:
                if maxorder<edge.order:
                    maxorder=edge.order
                hyedge.append(edge)
                # print(edge.data[len(edge.data)-1],edge.maxDepth,edge.order)
        route=[]
        for edge in hyedge:
            if edge.order==maxorder:
                route.append(edge)
                parentedge = neuronT.getEdgeByTerminal(edge.data[0])
                route.append(parentedge)
                while parentedge.data[0]!= neuronT.root:
                    parentedge = neuronT.getEdgeByTerminal(parentedge.data[0])
                    route.append(parentedge)

                break
        newneuron=SwcLoader.NeuronTree()
        newneuron.edges= route
        newneuron.rootAxonEdge = neuronT.rootAxonEdge
        newneuron.root=neuronT.root
        newNeurons.append(newneuron)
        # print(len(route))

    neuronvis = nv.neuronVis(renderModel=1)
    neuronvis.render.setBackgroundColor((0.0,0.20,0.5,1.0))
    for neuron in newNeurons:
        neuronvis.addNeuronTree(neuron,'t')
    neuronvis.render.run()