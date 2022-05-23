import os ,random
from Render import *
from vispy import app,gloo,io
from SwcLoader import *
from GeometryAdapter import GeometryAdapter 
class neuronVis:
    def __init__(self,size=(800,600)):
        self.render = Render(size=size)
        self.regionID2Name={}
        self.regionName2ID={}
        self.Region()
        self.neurons={}
        self.regions={}
        self.regions['root']=self.render.rootMesh
    def addNeuronByList(self,neurons):
        for neuron in neurons:
            color=[random.random(),random.random(),random.random()]
            self.addNeuronByID(neuron['sampleid'],neuron['name'],color)

    def addNeuronByID(self,sampleid,neuronid,color=[1.0,1.0,1.0]):
        ga = GeometryAdapter()
        ga.readByID(sampleid,neuronid)
        ga.geometry.name=sampleid+'-'+neuronid
        self.neurons[ga.geometry.name]=ga.geometry
        self.render.addGeometry(ga.geometry,color)
    def addNeuron(self,name,color=[1.0,1.0,1.0]):
        ga = GeometryAdapter()
        ga.readFile(name)
        ga.geometry.name=name
        ga.geometry.color=color
        self.neurons[name]=ga.geometry
        self.render.addGeometry(ga.geometry,color)
        pass
    def addRegion(self,name,color=[1.0,1.0,1.0]):
        regionFileName = os.path.dirname(__file__)+'/../resource/allobj/'+str(self.regionName2ID[name][0])+'.obj'
        geo  = self.render.loadGeometry(regionFileName)
        geo.name=name
        self.regions[name]=geo
        self.render.addGeometry(geo,color)
        pass
    def clear(self,root=False,neurons=True,regions=True):
        if root:
            self.regions['root'].setHide(True)
        if neurons:
            for name,neuron in self.neurons.items():
                neuron.setHide(True)
        if regions:
            for name,region in self.regions.items():
                if name!='root':
                    region.setHide(True)


    def Region(self):
        if len(self.regionID2Name)==0:
            lines=[]
            with open(os.path.dirname(__file__)+"/../resource/annot.txt", 'r') as file_to_read:
            #   while True:
                lines = file_to_read.readlines()
            for line in lines:
                linetmp=line[:-1].split(":")
                self.regionID2Name[int(linetmp[0])]=[linetmp[1],linetmp[2]]
                self.regionName2ID[linetmp[2]]=[int(linetmp[0]),linetmp[1]]



if __name__=="__main__":
    import Visual as nv

    neuronvis = nv.neuronVis()
    # neuronvis.render.setBackgroundColor((0.0,0.20,0.5,1.0))
    neuronvis.addRegion('CA1',[0.5,1.0,0.5])
    neuronvis.addNeuron(os.path.dirname(__file__)+"/../resource/033.swc")
    # neuronvis.render.savepng(os.path.dirname(__file__)+"/../resource/test.png")
    neuronvis.render.setView('posterior')
    # neuronvis.render.setLookAt()
    neuronvis.addNeuron(os.path.dirname(__file__)+"/../resource/192092-012.swc",[1.0,0.0,0.0])
    neuronvis.addNeuronByID('sample','AA0002.swc',[1.0,1.0,0.0])
    # neuronvis.render.savepng(os.path.dirname(__file__)+"/../resource/test2.png")
    # neuronvis.clear()
    neuronvis.render
    nv.app.run()
    pass
