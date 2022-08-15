import sys,copy,os
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")

import IONData,Scene,SwcLoader
import NeuronProcess
from sklearn.cluster import KMeans
import numpy as np

def GetFirstOrderEdges(edgesForCluster,parentedge):
    for child in parentedge.children:
        if child.order!=0:

            edgesForCluster.append(child)
            child.maxDepth=1
            GetFirstOrderEdges(edgesForCluster,child)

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
    # neurons=iondata.getNeuronListBySampleID('211190')
    neurons= Scene.scene2List('../resource/scene/cluster5_spcd20220628_spcd.nv')
    neuronvis.render.setLookAt((5000,0,15000),(5000,0,0),(0,-1,0))

#In[0]
    edgesForCluster=[]

    for neuron in neurons[0:-1]:
        print(neuron['sampleid'], neuron['name'])
        neuronT = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name'])
        neuronT.dendriteHide=True
        NeuronProcess.CalculateBranchMaxDepth(neuronT)
        mainbranch=[]
        if neuronT.rootAxonEdge is None:
            continue
        for edge in neuronT.edges:

            if edge.maxDepth>neuronT.rootAxonEdge.maxDepth*0.5:
                edge.order=0
                mainbranch.append(edge)
        for edge in mainbranch:
            for child in edge.children:
                if child.order!=0:
                    NeuronProcess.OrderChildren(neuronT,child,1)
            pass
        # for child in neuronT.rootAxonEdge.children:
        # 	# if child.order!=0:
        # 		NeuronProcess.OrderChildren(neuronT,child,1)

        for edge in mainbranch:
            for child in edge.children:
                if child.order!=0:
                    GetFirstOrderEdges(edgesForCluster,child)

    newneuron=SwcLoader.NeuronTree()
    if len(mainbranch):
        newneuron.edges= edgesForCluster
        newneuron.rootAxonEdge = neuronT.rootAxonEdge
        newneuron.root=neuronT.root
    neuronvis.addNeuronTree(newneuron,'neuronname',depthIntensity=False)
        # neuronvis.render.setView('left')
        # neuronvis.render.savepng('../resource/scene/'+neuron['sampleid']+ neuron['name']+'0.5.png')
    neuronvis.clear()
    data = []
    for edge in edgesForCluster:
        xyz=[]
        for point in edge.data:
            xyz.append(point.xyz)
        # print(np.array(xyz).mean(axis=0))
        data.append(np.array(xyz).mean(axis=0))
    cluster=5
    # print(data)
    estimator=KMeans(n_clusters=cluster,max_iter=1500)
    res=estimator.fit_predict(data)
    # 预测类别标签结果
    lable_pred=estimator.labels_
    # 各个类别的聚类中心值
    centroids=estimator.cluster_centers_
    # 聚类中心均值向量的总和
    inertia=estimator.inertia_
    print(lable_pred)
    for i in range(len(edgesForCluster)):
        edge=edgesForCluster[i]
        edge.maxDepth=lable_pred[i]
    neuronT.rootAxonEdge.maxDepth=4
    newneuron=SwcLoader.NeuronTree()
    if len(edgesForCluster):
        newneuron.edges= edgesForCluster
        newneuron.rootAxonEdge = neuronT.rootAxonEdge
        newneuron.root=neuronT.root
        neuronvis.addNeuronTree(newneuron,'t',depthIntensity=True)
    neuronvis.render.savepng('../resource/test42.png')
    neuronvis.render.run()

#In[1]
