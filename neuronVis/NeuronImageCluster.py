from matplotlib.pyplot import plot
import cv2
import SwcLoader
import IONData
from pathlib import Path

def plotNeuronMPR(neuronlist,outputdir='../Resource/png',smooth=False):
    Path(outputdir).mkdir(parents=True, exist_ok=True)
    iondata =IONData.IONData()
    for neuronid in neuronlist:

        tree = iondata.getNeuronTreeByID(neuronid['sampleid'],neuronid['name'])
        filename = '../Resource/png/'+neuronid['sampleid']+'-'+neuronid['name']+'.png'
        tree.plotMPR(filename)
        if smooth:
            img = cv2.imread(filename)
            dst1 = cv2.blur(img, (59, 59))
            # cv2.imshow("9*9", dst1)s
            cv2.imwrite(filename+'.png',dst1)
            pass

if __name__ == "__main__":
    import os,sys,inspect
    if hasattr(sys.modules[__name__], '__file__'):
        _file_name = __file__
    else:
        _file_name = inspect.getfile(inspect.currentframe())
    CURRENT_FILE_PATH = os.path.dirname(_file_name)

    iondata =IONData.IONData()
    neuronlist=iondata.getNeuronListBySampleID('192106')

    plotNeuronMPR(neuronlist,smooth=True)