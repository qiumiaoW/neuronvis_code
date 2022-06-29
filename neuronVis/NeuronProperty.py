class NeuronProperty:
    def __init__(self, neurontree, annotation, regions):
        self.neurontree = neurontree
        self.annotation = annotation
        self.regions = regions
        
    def terminalNum(self):
        """ Terminal numbers in brain areas """
        terminalNum_all = 0
        terminalNum_region = {}        
        for edge in self.neurontree.edges:
            if edge[-1].children == []:
                terminalNum_all += 1                
                regionID = self.annotation[int(edge[-1].x/10),int(edge[-1].y/10),int(edge[-1].z/10)]
                regionName = self.regions[int(regionID)][1]
                if regionName not in terminalNum_region:
                    terminalNum_region[regionName] = 0
                terminalNum_region[regionName] += 1
        # print(terminalNum_region)
        # print(terminalNum_all)
        return terminalNum_region, terminalNum_all
        
    def euclideanOfTerminalToSoma(self):
        """ Euclidean distance """
        import math
        from collections import defaultdict
        EucDistance = defaultdict(list) 
        # EucDistance = []
        root = self.neurontree.root
        for tip in self.neurontree.terminals:    
            regionID = self.annotation[int(tip.x/10),int(tip.y/10),int(tip.z/10)]
            regionName = self.regions[int(regionID)][1]
            eucDist = math.sqrt((tip.x-root.x)**2 + (tip.y-root.y)**2 + (tip.z-root.z)**2)
            EucDistance[regionName].append(eucDist)
            # EucDistance.append(eucDist)            
        # print(EucDistance)
        return EucDistance
        
    def pathOfTermianlToSoma(self):
        """ Path distance"""
        import math
        from collections import defaultdict
        PathDistance = defaultdict(list)
        for tip in self.neurontree.terminals:  
            regionID = self.annotation[int(tip.x/10),int(tip.y/10),int(tip.z/10)]
            regionName = self.regions[int(regionID)][1]
            pathDist = 0
            while tip.parentIndex != -1:
                length = math.sqrt((tip.parent.x-tip.x)**2 + (tip.parent.y-tip.y)**2 + (tip.parent.z-tip.z)**2)
                pathDist += length
                tip = tip.parent 
            PathDistance[regionName].append(pathDist)            
        # print(PathDistance)
        return PathDistance
    
    def endgesLength(self):
        """ Endges length """
        lengthEdge = []
        pNum = []

        def distance(dX, dY, dZ):
            return (dX**2 + dY**2 + dZ**2 )**0.5

        for edge in self.neurontree.edges:
            pNum.append(len(edge))
            print(pNum)
            pX = []
            pY = []
            pZ = []
            dist = []
            ii = 0
            length = 0
            for point in edge:
                pX.append(point.x)
                pY.append(point.y)
                pZ.append(point.z)        
                if ii > 0:
                    dX = pX[ii] - pX[ii-1]
                    dY = pY[ii] - pY[ii-1]
                    dZ = pZ[ii] - pZ[ii-1]
                    # dist.append((dX**2 + dY**2 + dZ**2 )**0.5)   
                    # length += (dX**2 + dY**2 + dZ**2 )**0.5
                    # dist.append(distance(dX, dY, dZ))   
                    length += distance(dX, dY, dZ)
                ii += 1
            # lengthEdge.append(sum(dist))
            lengthEdge.append(length)
            del pX, pY, pZ, dist
        return lengthEdge
        
class AllenBrain:
    def __init__(self, annotNrrd, annotTxt):
        self.annotNrrd = annotNrrd
        self.annotTxt = annotTxt
        
    def loadNrrd(self):
        """ Load nrrd """
        import nrrd
        annotation, option = nrrd.read(self.annotNrrd)
        return annotation, option
    
    def loadTxt(self):
        """ Read annot.txt """
        lines = []
        regions = {}

        with open(self.annotTxt,"r") as file_to_read:
            lines = file_to_read.readlines()
        for line in lines:
            lineTmp = line[:-1].split(":")
            regions[int(lineTmp[0])] = [lineTmp[1],lineTmp[2]]
        return regions
        
        
if __name__ == "__main__":
    import sys
    sys.path.append(r"C:\Users\Xie\neuron-vis/neuronVis")
    import SwcLoader
    tree = SwcLoader.NeuronTree()
    tree.readFile("H:/Desktop/xtr_working/033.swc")
    # import swcloader
    # tree = swcloader.NeuronTree("H:/Desktop/xtr_working/033.swc")
    
    allenBrain = AllenBrain("H:/Desktop/xtr_working/annotation_10_2017.nrrd", 
                                        "H:/Desktop/xtr_working/annot.txt")
    annotation, option = allenBrain.loadNrrd()
    regions = allenBrain.loadTxt()    
    propertys = NeuronProperty(tree, annotation, regions)
    # terminalNum_region, terminalNum_all = propertys.terminalNum()
    # EucDistance = propertys.euclideanOfTerminalToSoma()
    # PathDistance = propertys.pathOfTermianlToSoma()
    edgesLength = propertys.endgesLength()

