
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

### cluster with some neuron figure/paper1figure5.py
![test2 截图](https://gitee.com/bigduduwxf/neuron-vis/raw/master/resource/cluster.png#pic_center)

![test2 截图](./resource/neuron.svg#pic_center)

Authors
=======

*XiaoFei Wang <xfwang@ion.ac.cn>  

*Shou Qiu <sqiu@ion.ac.cn> 

*Le Gao <lgao@ion.ac.cn> 

*ZhuoLei Jiao <zljiao@ion.ac.cn> 
