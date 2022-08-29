
# neuronVis 
![test2 截图](https://gitee.com/bigduduwxf/neuron-vis/raw/master/resource/logo.png#pic_center)



## NeuronVis is a tool for mouse neuron analyse 

| = | = |
| ---- | ---- |
| Contact | xfwang@ion.ac.cn|
| Date | 27 April 2022 |
| Copyright |  `GFDLv1.2+ <http://www.gnu.org/licenses/fdl.html>` |
 Version | 1.0 |

neuronVis is a tool for mouse neuron analyse .

# USAGE


* git clone https://gitee.com/bigduduwxf/neuron-vis.git

* Download the resource from http://10.10.48.110/bap/neuronVis/resource.zip and decompressed to the directory neuronvis  

* conda env create -f env.yml

* conda activate neuronVis

### Add the path of neuronVis to sys.path
    import sys
    sys.path.append(your git repository+"/neuronVis")

### Get neuron list by sampleid
    from IONData import  IONData 
    import SwcLoader
    iondata =IONData()
    neuronlist=iondata.getNeuronListBySampleID('192106')

### Get region list included in a region referenced to Allen
    br = BrainRegion()
	br.praseJson()
	subbr= br.getRegion('ORB')
	subbr.annotation()
	brproperty=RegionProperty(copy.deepcopy(subbr))
	brproperty.print()
	subbr.print()
	subbrlist=br.getRegionList('grv of CBX')

### Get swc and property form iondata by sampleid and neuron name

    from IONData import  IONData 
    import SwcLoader
    iondata =IONData()
    neuronlist=iondata.getNeuronListBySampleID('192106')
    swc = iondata.getNeuronByID('192106', '001.swc')
    pro = iondata.getNeuronPropertyByID('192106', '001.swc')
    neuron = SwcLoader.NeuronTree()
    neuron.readSWC(swc)
    print(pro)
    
### Render region and swc and savepng

    import sys
    # add the path 
    sys.path.append(r"the path of neuronVis")
    import neuronVis as nv

    neuronvis = nv.neuronVis()
    # neuronvis.render.setBackgroundColor((0.0,0.20,0.5,1.0))
    neuronvis.addRegion('CA2',[0.5,1.0,0.5])
    neuronvis.addNeuron('./resource/033.swc')
    neuronvis.render.savepng('resource/test.png')
    neuronvis.render.setView('posterior')
    # neuronvis.render.setLookAt()
    neuronvis.addNeuron('./resource/192092-012.swc',[1.0,1.0,0.0])
    neuronvis.addNeuronByID('192106','011.swc',[1.0,1.0,0.0])
    neuronvis.render.savepng('resource/test2.png')

    neuronvis.render
    nv.app.run()

![test2 截图](https://gitee.com/bigduduwxf/neuron-vis/raw/master/resource/test2.png#pic_center)

### Run the neuronVis/Flatmap.py to get flatmap

![test2 截图](https://gitee.com/bigduduwxf/neuron-vis/raw/master/resource/flatmap.png#pic_center)

![test2 截图](https://gitee.com/bigduduwxf/neuron-vis/raw/master/resource/flatneuron.png#pic_center)

### test
test

### Laplace's equation
All the glories of Laplace's equation for measuring cortical thickness
 as initially described in:

Jones SE, Buchbinder BR, Aharon I. Three-dimensional mapping of
cortical thickness using Laplace's equation. Hum Brain Mapp. 2000
Sep;11(1):12-32.

and modified somewhat in:

Lerch JP, Carroll JB, Dorr A, Spring S, Evans AC, Hayden MR, Sled JG,
Henkelman RM. Cortical thickness measured from MRI in the YAC128 mouse
model of Huntington's disease. Neuroimage. 2008 Jun;41(2):243-51.

![laplace 截图](https://gitee.com/bigduduwxf/neuron-vis/raw/master/resource/boundlaplace.png#pic_center)

### Cluster with some neuron figure/paper1figure5.py
![test2 截图](https://gitee.com/bigduduwxf/neuron-vis/raw/master/resource/cluster.png#pic_center)

### Save to svg
    import sys,copy,os
    sys.path.append(os.getcwd()+"/neuronVis")
    import json
    import matplotlib.pyplot as plt
    import numpy as np
    import IONData 
    import SwcLoader
    iondata =IONData.IONData()

    swc = iondata.getNeuronByID('192106', '033.swc')

    neuron = SwcLoader.NeuronTree()
    neuron.readSWC(swc)
    plt.figure(figsize=(12, 12))
    axes0 = plt.subplot(111)
    plt.axis('off')
    axes0.set_xlim(0, 10000)
    axes0.set_ylim(0, 10000)
    # plt.Circle((neuron.root.z, neuron.root.y), 300)
    for edge in neuron.edges:
        x=[]
        y=[]
        for p in edge:
            x.append(10000-p.z)
            y.append(10000-p.y)
        plt.plot(x, y,color='#FFDD44')
    # plt.figure(facecolor='gainsboro')
    plt.plot(10000-neuron.root.z,10000- neuron.root.y,'ob')


    plt.savefig(fname="./resource/neuron.svg",format="svg")
    plt.show()

![test2 截图](https://gitee.com/bigduduwxf/neuron-vis/raw/master/resource/neuron.svg#pic_center)

Authors
=======

*XiaoFei Wang <xfwang@ion.ac.cn>  

*Shou Qiu <sqiu@ion.ac.cn> 

*Le Gao <lgao@ion.ac.cn> 

*ZhuoLei Jiao <zljiao@ion.ac.cn> 
