
# neuronVis 
![test2 截图](resource/logo.png#pic_center)



## NeuronVis is a tool for mouse neuron analyse 

| = | = |
| ---- | ---- |
| Contact | xfwang@ion.ac.cn|
| Date | 27 April 2022 |
| Copyright |  `GFDLv1.2+ <http://www.gnu.org/licenses/fdl.html>` |
| Version | 1.0 |

neuronVis is a tool for mouse neuron analyse .


![test2 截图](resource/seg_1.gif#pic_center)

# USAGE


* git clone https://gitee.com/bigduduwxf/neuron-vis.git

* Download the resource from http://10.10.48.110/bap/neuronVis/resource.zip and decompressed to the directory neuronvis  

* conda env create -f env.yml

* conda activate neuronVis

### Before using the package, add the path of neuronVis to sys.path
    import sys
    sys.path.append(your git repository+"/neuronVis")


![test2 截图](resource/seg_2.gif#pic_center)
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

#### Parse neuron data into a tree
NeuronVis can return a raw swc format for custom analysis.

    import SwcLoader
    neuron = SwcLoader.NeuronTree()
    neuron_tree = iondata.getNeuronTreeByID('192106', '001.swc')

#### Get region list included in a region referenced to Allen
When we need to reference hierarchical structures of a specific Allen region, we can do: 

    import BrainRegion as BR 
    br = BR.BrainRegion()
    br.praseJson()
    print(br.getRegionList('MO'))
![test2 截图](resource/regionlist.png#pic_center)

    subbr =  br.getRegion('ORB')
    subbr.annotation()
    subbr.print()
![test2 截图](resource/subbr.png#pic_center)
#### Get property of regions with subregions
After acquiring the neuron and region  information, we can calculate the neuron projectome analysis, e.g. striatal projection ratio and strength.

    neuron_property = iondata.getNeuronPropertyByID(neuron['sampleid'],neuron['name'])
    brproperty = BrainRegion.RegionProperty(copy.deepcopy(br))
    brproperty.setProperty(neuron_property['projectregion'])
    brproperty.getSumProperty('STR')

![test2 截图](resource/STR.png#pic_center)

![test2 截图](resource/seg_5.gif#pic_center)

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

#### Laplace's equation
In some cases, cortex should be unfolded and flatten for clear analysis and visualization. The following parts are based on Laplace process for measuring cortical thickness, as initially described in:
Jones SE, Buchbinder BR, Aharon I. Three-dimensional mapping of
cortical thickness using Laplace's equation. Hum Brain Mapp. 2000
Sep;11(1):12-32.
and modified somewhat in:
Lerch JP, Carroll JB, Dorr A, Spring S, Evans AC, Hayden MR, Sled JG,
Henkelman RM. Cortical thickness measured from MRI in the YAC128 mouse
model of Huntington's disease. Neuroimage. 2008 Jun;41(2):243-51.
![laplace 截图](https://gitee.com/bigduduwxf/neuron-vis/raw/master/resource/boundlaplace.png#pic_center)

#### Plot 2D neuron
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
    def flatneuron(neurontree):
        fig = plt.figure(figsize=(20,5))
        ax = fig.add_subplot(1, 2, 1)  
        index=0
        for edge in neurontree.edges:
            index += 1
            points = []
            for point in edge.data[::20]:
                points.append([point.xyz[0]/20,point.xyz[1]/20,point.xyz[2]/20])
            point = edge.data[-1]
            points.append([point.xyz[0]/20,point.xyz[1]/20,point.xyz[2]/20])
            out = BoundLaplace.ComputeStreamlines(grid,dv0,dv1,dv2,copy.deepcopy(points))
            newPoint = []
            ii = 0
            for p in out:
                depth = p[0]
                if depth != 0:
                    newPoint.append([p[1][2],-depth])
                ii += 1
            if len(newPoint)==0:
                continue
            ax.plot(np.array(newPoint)[:,0],np.array(newPoint)[:,1],color='#4286F3',linewidth=0.5)
        ax.set_xticks([],[])
        ax.set_xticks([],[])
        ax = fig.add_subplot(1, 2, 2)  
        for edge in neurontree.edges:
            points=[]
            for point in edge.data:
                points.append([point.xyz[0]/20,point.xyz[1]/20,point.xyz[2]/20])
            ax.plot(np.array(points)[:,2],-np.array(points)[:,1],color='#4286F3',linewidth=0.5)
        ax.set_xticks([],[])
        ax.set_xticks([],[])
        plt.show()
        
    neurontree = iondata.getNeuronTreeByID('210661','154.swc')
    flatneuron(neurontree)
![test2 截图](resource/flattenview.png#pic_center)
More formal format:

![test2 截图](resource/vpl.png#pic_center)![test2 截图](resource/po.png#pic_center)

#### Run the neuronVis/Flatmap.py to get flatmap
![test2 截图](resource/flatmap.png#pic_center)

#### plot neuron somas on the flatmap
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

### Analysis
#### Cluster with some neuron figure/paper1figure5.py
Apply clustermap API of package seaborn to cluster data hierarchically.

    seaborn.clustermap(data, *, pivot_kws=None, method='average', metric='euclidean', z_score=None, standard_scale=None, figsize=(10, 10), cbar_kws=None, 
    row_cluster=True,col_cluster=True, row_linkage=None, col_linkage=None, row_colors=None, col_colors=None, mask=None, dendrogram_ratio=0.2, 
    colors_ratio=0.03, cbar_pos=(0.02, 0.8, 0.05, 0.18), tree_kws=None, **kwargs)
    Parameters
        data: Rectangular data for clustering.
        method: Linkage method to use for calculating clusters.
        metric: Distance metric to use for the data.
        {row,col}_cluster: If True, cluster the {rows, columns}.
![test2 截图](https://gitee.com/bigduduwxf/neuron-vis/raw/master/resource/cluster.png#pic_center)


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
### Visual
    addNeuronByList(neurons,color=None,mirrorToRight=False,somaHide=False,axonHide=False,dendriteHide=False,isLine=True)
    ....add neurons into plot queue. When isLine=False, lines are depicted in cylindar mode.
    addNeuronByID(sampleid,neuronid,color=[1.0,1.0,1.0],somaColor=None,axonColor=None,dendriteColor=None,
    mirrorToRight=False,somaHide=False,axonHide=False,dendriteHide=False,isLine=True)
    ....add a neuron into plot queue
    addNeuron(name='name',color=[1.0,1.0,1.0],somaColor=None,axonColor=None,dendriteColor=None,
    mirrorToRight=False,somaHide=False,axonHide=False,dendriteHide=False,isLine=True)
    ....add a neuron from file into plot queue
    addNeuronTree(neuronTree,name='name',color=[1.0,1.0,1.0],somaColor=None,axonColor=None,dendriteColor=None,
    mirrorToRight=False,depthIntensity=False,somaHide=False,axonHide=False,dendriteHide=False,isLine=True)
    ....add a neuron tree into plot queue
    addRegion(name=None,color=[1.0,1.0,1.0],regionFileName=None)
    ....add a brain region into plot queue
    clear(root=False,neurons=True,regions=True)
    ....clear OpenGL drawing cache. When root=True, the brain model is also be removed
    Region()
    ....parse internal Allen annotation file


Authors
=======

*XiaoFei Wang <xfwang@ion.ac.cn>  

*Shou Qiu <sqiu@ion.ac.cn> 

*Le Gao <lgao@ion.ac.cn> 

*ZhuoLei Jiao <zljiao@ion.ac.cn> 

