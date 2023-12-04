import json,time
import random
from pathlib import Path
import subprocess
import IONData
def execute_command(command):
    process = subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,shell=True)
    output,error=process.communicate()
    output=output.decode('utf-8')
    print(output)

def createScene(neuronlist,filename,color=None):
    # f=open('../resource/template.nv', encoding='gbk')

    # templatescene =  json.load(f)

    test={}
    test["Comment"]="Undefined"
    test["Datetime"]=time.strftime("%Y-%m-%d %H:%M:%S",time.localtime(time.time()))
    neurons=[]
    for neuron in neuronlist:
        neu={}
        if color is None and 'color' not in neuron.keys():
            neu["color"]={"r":str(random.randint(0, 255)),"g":str(random.randint(0, 255)),"b":str(random.randint(0, 255))}
        elif 'color' in neuron.keys():
            neu["color"]=neuron['color']
            # neu["color"]={"r":str(neuron['color'][0]),"g":str(neuron['color'][1]),"b":str(neuron['color'][2])}

        else:
            neu["color"]=color
        if 'mirror' not in neuron.keys():
            neu['mirror']=0 # 0 or 1 
        else:
            neu['mirror']=neuron['mirror'] # 0 or 1 
        neu["name"]=neuron['name']
        neu["sampleid"]=neuron['sampleid']
        if 'soma' in neuron.keys():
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
def swc2fnt(filename):

    command='fnt-from-swc.exe '+filename+' '+ filename+'.fnt'
    print(command)
    execute_command(command)
def joinScene(filename):

    neurons = scene2List(filename)

    for neuron in neurons:
        name = '../resource/swc/'+neuron['sampleid']+'/'+neuron['name']
        swc2fnt(name)
    command='fnt-join.exe '
    for neuron in neurons:
        name = '../resource/swc/'+neuron['sampleid']+'/'+neuron['name']
        fntname=name+'.fnt'
        command+=' '+fntname
    command+=' -o '+filename+'join.fnt'
    print(command)
    execute_command(command)
def mergeScene(filename):
    neurons = scene2List(filename)
    iondata =IONData.IONData()

    for neuron in neurons:
        iondata.getNeuronByID(sampleid=neuron['sampleid'],neuronid=neuron['name'])
        name = '../resource/swc/'+neuron['sampleid']+'/'+neuron['name']
        result = Path(name+'.fnt')
        if not result.exists():
            swc2fnt(name)
    groupLength=int(len(neurons)/2)
    group1=neurons[0:groupLength]
    group2=neurons[groupLength:2*groupLength]
    output = '../resource/swc_merge/'
    for i in range(groupLength):
        command='fnt-merge.exe '
        neuron1= group1[i]
        neuron2= group2[i]
        name1 = '../resource/swc/'+neuron1['sampleid']+'/'+neuron1['name']
        fntname1=name1+'.fnt'
        name2 = '../resource/swc/'+neuron2['sampleid']+'/'+neuron2['name']
        fntname2=name2+'.fnt'
        command=command+' '+fntname1+' '+fntname2
        command+=' -o '+output+str(i)+'merge.fnt'
        print(command)
        execute_command(command)
if __name__=="__main__":


    neurons = scene2List('../resource/scene/19subtype/19Subtype-1.nv')
    
    pass