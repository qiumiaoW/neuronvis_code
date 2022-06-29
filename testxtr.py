    import sys
    sys.path.append(r"C:\Users\Xie\neuron-vis/neuronVis")
    import SwcLoader
    import NeuronProperty as NP
    tree = SwcLoader.NeuronTree()
    tree.readFile("H:/Desktop/xtr_working/033.swc")
    # import swcloader
    # tree = swcloader.NeuronTree("H:/Desktop/xtr_working/033.swc")
    
    allenBrain = NP.AllenBrain("H:/Desktop/xtr_working/annotation_10_2017.nrrd", 
                                        "H:/Desktop/xtr_working/annot.txt")
    annotation, option = allenBrain.loadNrrd()
    regions = allenBrain.loadTxt()    
    propertys = NP.NeuronProperty(tree, annotation, regions)
    # terminalNum_region, terminalNum_all = propertys.terminalNum()
    # EucDistance = propertys.euclideanOfTerminalToSoma()
    # PathDistance = propertys.pathOfTermianlToSoma()
    #edgesLength = propertys.endgesLength()# -*- coding: utf-8 -*-

