import json,time
import random
def createScene(neuronlist,filename,color=None):
    # f=open('../resource/template.nv', encoding='gbk')

    # templatescene =  json.load(f)

    test={}
    test["Comment"]="Undefined"
    test["Datetime"]=time.strftime("%Y-%m-%d %H:%M:%S",time.localtime(time.time()))
    neurons=[]
    for neuron in neuronlist:
        neu={}
        if color is None :
            neu["color"]={"r":str(random.randint(0, 255)),"g":str(random.randint(0, 255)),"b":str(random.randint(0, 255))}
        elif neuron['color']is not None:
            neu["color"]=neuron['color']
        else:
            neu["color"]=color
        neu["name"]=neuron['name']
        neu["sampleid"]=neuron['sampleid']
        if neuron['soma']is not None:
            neu["soma"]=neuron['soma']
        neurons.append(neu)
    test["Neurons"]=neurons
    with open (filename,'w') as f:
        json.dump(test,f)
    
def scene2List(filename):
    f=open(filename, encoding='gbk')

    scene = json.load(f)
    neurons=scene['Neurons']
    return neurons
if __name__=="__main__":
    f=open('../resource/MPO_esr1_neurons_ID.json', encoding='gbk')
    neuronlist =  json.load(f)
    createScene(neuronlist,"../resource/test.nv")

    scene2List('../resource/scene/cluster3_spcd20220628_spcd.nv')
    pass