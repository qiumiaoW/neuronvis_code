
# neuronVis 
![test2 截图](https://gitee.com/bigduduwxf/neuron-vis/raw/master/resource/logo.png#pic_center)



## NeuronVis is a tool for mouse neuron analyse 

| = | = |
| ---- | ---- |
| Contact | xfwang@ion.ac.cn|
| Date | 27 April 2022 |
| Copyright |  `GFDLv1.2+ <http://www.gnu.org/licenses/fdl.html>` |
| Version | 1.0 |

neuronVis is a tool for mouse neuron analyse .


![test2 截图](https://gitee.com/bigduduwxf/neuron-vis/raw/CX_readme/resource/seg_1.gif#pic_center)

# USAGE


* git clone https://gitee.com/bigduduwxf/neuron-vis.git

* Download the resource from http://10.10.48.110/bap/neuronVis/resource.zip and decompressed to the directory neuronvis  

* conda env create -f env.yml

* conda activate neuronVis

### Before using the package, add the path of neuronVis to sys.path
    import sys
    sys.path.append(your git repository+"/neuronVis")


![test2 截图](https://gitee.com/bigduduwxf/neuron-vis/raw/CX_readme/resource/seg_2.gif#pic_center)
### Get basic information
Each project contains several samples, each sample is composed of several neurons. Thus, the first task is how to acquire neuron information.
#### Get neuron list by sampleid
    from IONData import  IONData 
    iondata = IONData()
    neuronlist = iondata.getNeuronListBySampleID('192106')

#### Get swc and property form by sampleid and neuron name
If the neuron's sample ID and name are determined, we can get it's detailed data.

    swc = iondata.getNeuronByID('192106', '001.swc')
    pro = iondata.getNeuronPropertyByID('192106', '001.swc')

#### Get region list included in a region referenced to Allen
When we need to reference hierarchical structures of a specific Allen region, we can do: 

    import BrainRegion as BR 
    br = BR.BrainRegion()
    br.praseJson()
    subbr= br.getRegion('ORB')
    subbr.annotation()
    brproperty=RegionProperty(copy.deepcopy(subbr))
    brproperty.print()
    subbr.print()
    subbrlist=br.getRegionList('grv of CBX')

#### Get property of regions with subregions
After acquiring the neuron and region  information, we can calculate the neuron projectome analysis, e.g. Thalamus.

    br.setProperty(pro['projectregion'])
    HYProjectLength = br.getSumProperty('HY')

#### Parse neuron data into a tree
In other situations, neuronVis returns a raw swc format for custom analysis.

    import SwcLoader
    neuron = SwcLoader.NeuronTree()
    neuron_tree = iondata.getNeuronTreeByID('192106', '001.swc')

![test2 截图](https://gitee.com/bigduduwxf/neuron-vis/raw/CX_readme/resource/seg_5.gif#pic_center)
### Visualization
#### plot neurons and regions in OpenGL
The neuron-vis package provides a way to visualize neurons and brain regions.

    import neuronVis as nv
    neuronvis = nv.neuronVis()
    neuronvis.render.setBackgroundColor((1.0,1.0,1.0,1.0))
    neuronvis.clear(root=False)
    neuronvis.addRegion('VPL',[0.859,0.267,0.216])
    neuronvis.addRegion('PO',[0.059,0.616,0.345])
    neuronvis.addNeuronByID('210661','154.swc',[0.859,0.267,0.216],dendriteHide=True,isLine=False)
    neuronvis.addNeuronByID('210662','067.swc',[0.059,0.616,0.345],dendriteHide=True,isLine=False)
    neuronvis.render.run()
![test2 截图](https://gitee.com/bigduduwxf/neuron-vis/raw/CX_readme/resource/VPL_PO_exmaple.png#pic_center)

#### plot neuron somas on the flatmap

    iondata = IONData.IONData() #wxf
    res,gridpath = iondata.getFileFromServer("boundlaplace20.nrrd")
    grid,header = nrrd.read(gridpath)
    resRelaxation,RelaxationPath=iondata.getFileFromServer('boundlaplaceout20.nrrd')
    relaxation,relaxationheader = nrrd.read(RelaxationPath)
    resdv0, dv0Path = iondata.getFileFromServer('dv0.nrrd')
    dv0, dv0header = nrrd.read(dv0Path)
    resdv1, dv1Path = iondata.getFileFromServer('dv1.nrrd')
    dv1, dv1header = nrrd.read(dv1Path)
    resdv2, dv2Path = iondata.getFileFromServer('dv2.nrrd')
    dv2, dv2header = nrrd.read(dv2Path)
    dv0 = dv0.astype(np.float32) / 1000 - 1
    dv1 = dv1.astype(np.float32) / 1000 - 1
    dv2 = dv2.astype(np.float32) / 1000 - 1
    position=BL.ComputeStreamlines(grid,dv0,dv1,dv2,position)
    flatenPara = Flatmap.createSurfaceGraph()
    flattened_position=[]
    for p in position:
        flattened_position.append(Flatmap.map2Flatmap(flatenPara,np.array(p[1])*2,True))
    flatmapedge=cv.imread('flatmapedge2.tif',1)
    flatmap=cv.imread('flatmap.tif',2)
    color = np.array([np.random.rand() for i in range(300)]).reshape(100,3)*255
    for p in flattened_position:
        cv.circle(flatmapedge, (int(p[0])*2, int(p[1])*2),15, color[flatmap[int(p[1])][int(p[0])]], -1)
    plt.imshow(flatmapedge)
    plt.show()
![test2 截图](https://gitee.com/bigduduwxf/neuron-vis/raw/master/resource/Somas_on_FlattenMap.png#pic_center)

![test2 截图](https://gitee.com/bigduduwxf/neuron-vis/raw/CX_readme/resource/seg_4.gif#pic_center)
# APIs
### IONData
    getSoma(sampleid)
    ....return somata properties of the selected sample
    getSampleInfo(fMOSTID=None,projectID='')
    ....return sample properties
    getNeuronListByProjectRegion(regionName):
    ....return neuron list of the selected region
    getNeuronListByTerminalRegion(regionName)
    ....return neuron list of which terminals locate in the selected region
    getNeuronListBySomaRegion(regionName,fuzzy=True)
    .... return neuron list of which somata locate in the selected region
    getNeuronListBySomaBrainRegion(regionName)
    .... return neuron list of which somata locate in the selected Allen-defiend brain region
    getNeuronListBySampleID(sampleid)
    ....return neuron list of the selected sample
    getNeuronPropertyByID(self,sampleid,neuronid)
    ....return property of the selected neuron
    getPropertiesDF(neurons,savetocsv=False)
    .....return properties of the neurons, if savetocsv=True, also save as file "resource/test.csv"
    getNeuronsBySampleID(sampleid)
    ....return neuron list of the selected sample
    getNeuronTreeBySampleID(sampleid)
    ....return neuron trees list of the selected sample
    getNeuronByID(sampleid,neuronid)
    ....return the selected neuron
    getNeuronTreeByID(sampleid,neuronid)
    ....return the selected neuron tree
    downloadfile(url,filename=None)
    ....download files from the url
    getFileFromServer(filename)
    ....download files from the severs
    getAnnotation()
    ....return Allen annotation files
    getStructureMask(id):
    ....return mask file (10um) of the selected brain ID
    getStructureMask25(id)
    ....return mask file (25um) of the selected brain ID
### SwcLoader.NeuronTree
    readSWC(swc):
    ....return swc format data from a opened file
    readFile(filename='',spliter=' ')
    ....return swc format data from a file
    parseswc():
    ....parse the loaded swc files into a tree structure
    getDendrite():
    ....return dendrites
    getEdges():
    ....return all edges including axons and dendrites
    getEdge(start)
    ....iterate all edges from start point recursively
    getEdgeByTerminal(terminal)
    ....return the edge whose end point is the selected terminal
    print()&printChildren(point,level)
    ....print point level information 
    printEdges()
    ....print all edges' points
    plotMPR(filename=None)
    ....plot neuron in the right hemisphere
    



### Run the neuronVis/Flatmap.py to get flatmap

![test2 截图](https://gitee.com/bigduduwxf/neuron-vis/raw/master/resource/flatmap.png#pic_center)


```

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
Apply clustermap API of package seaborn to cluster data hierarchically.

```
    seaborn.clustermap(data, *, pivot_kws=None, method='average', metric='euclidean', z_score=None, standard_scale=None, figsize=(10, 10), cbar_kws=None, row_cluster=True, col_cluster=True, row_linkage=None, col_linkage=None, row_colors=None, col_colors=None, mask=None, dendrogram_ratio=0.2, colors_ratio=0.03, cbar_pos=(0.02, 0.8, 0.05, 0.18), tree_kws=None, **kwargs)
    Parameters
        data: Rectangular data for clustering.
        method: Linkage method to use for calculating clusters.
        metric: Distance metric to use for the data.
        {row,col}_cluster: If True, cluster the {rows, columns}.
```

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

