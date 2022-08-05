import sys,copy,os
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")

import IONData,Scene
import NeuronProcess
import matplotlib.pyplot as plt
iondata = IONData.IONData()

def regionSymmetry(properties):
    leftProject = properties['projectleftregion']
    if 'unknow' in leftProject:
        del(leftProject['unknow'])
    leftProject = {k: v for k, v in leftProject.items() if v > 0}

    rightProject = properties['projectrightregion']
    if 'unknow' in rightProject:
        del(rightProject['unknow'])
    rightProject = {k: v for k, v in rightProject.items() if v > 0}

    setLeft = set(leftProject)
    setRight=set(rightProject)
    bothregion = setLeft & setRight
    allregion =setLeft | setRight

    return len(bothregion)/len(allregion)
def isBilateral(neuron):
    properties = iondata.getNeuronPropertyByID(neuron['sampleid'],neuron['name'])
    leftProject = properties['projectleftregion']
    rightProject = properties['projectrightregion']
    leftCount=0
    for region,length in leftProject.items():
        if region!='unknow' and length>0:
            leftCount+=1
            break
    rightCount=0
    for region,length in rightProject.items():
        if region!='unknow' and length>0:
            rightCount+=1
            break
    if leftCount >0 and rightCount>0:
        return True,regionSymmetry(properties)
    else:
        return False,0


if __name__=="__main__":
    import Visual as nv
    import json
    # neuronvis = nv.neuronVis(renderModel=1)
    neurons =[]
    for i in range(1,15):
        scenefile='../resource/scene/cluster'+str(i)+'_spcd20220628_spcd.nv'
        neurons+= Scene.scene2List(scenefile)

    bilateralNeurons=[]
    color = ['c', 'b', 'g', 'r', 'm', 'y', 'k', 'w']
    count=0
    neuronvis = nv.neuronVis(renderModel=0)
    neuronvis.render.setView()
    neuronvis.render.setBackgroundColor((0.0,0.20,0.5,1.0))
    for neuron in neurons:
        res = isBilateral(neuron)
        if res[0]:
            bilateralNeurons.append([neuron,res[1]])
            plt.scatter(count, res[1], c=color[1], edgecolors='r')
            count+=1
        if res[1]>0.25:
            neuronvis.addNeuronByID(neuron['sampleid'],neuron['name'],color=[1,1,1])
            neuronvis.render.savepng('../resource/symmetry/'+neuron['sampleid']+ neuron['name']+str(res[1])+'.png')
            neuronvis.clear()
    plt.show()
    print(bilateralNeurons)


    pass