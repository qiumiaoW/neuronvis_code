
import matplotlib.pyplot as plt
import matplotlib
import BoundLaplace
import copy
import Flatmap
import BoundLaplace
import nrrd
import numpy as np
import IONData
# matplotlib.use('module://matplotlib_inline.backend_inline')
# %matplotlib inline
layer = [120, 400, 570, 850, 1200] # in micron, SS results employing ../neuronVis/LayerThickness.py
layerName = ['L1','L2/3','L4','L5','L6']
def getStreamLine():



    iondata = IONData.IONData()

    flatenPara=Flatmap.createSurfaceGraph()

    res,gridpath = iondata.getFileFromServer("boundlaplace20.nrrd")
    grid,header = nrrd.read(gridpath)

    resRelaxation,RelaxationPath=iondata.getFileFromServer('boundlaplaceout20.nrrd')
    relaxation,relaxationheader = nrrd.read(RelaxationPath)

    resdv0,dv0Path=iondata.getFileFromServer('dv0.nrrd')
    dv0,dv0header = nrrd.read(dv0Path)
    resdv1,dv1Path=iondata.getFileFromServer('dv1.nrrd')
    dv1,dv1header = nrrd.read(dv1Path)
    resdv2,dv2Path=iondata.getFileFromServer('dv2.nrrd')
    dv2,dv2header = nrrd.read(dv2Path)

    dv0=dv0.astype(np.float32)/1000-1
    dv1=dv1.astype(np.float32)/1000-1
    dv2=dv2.astype(np.float32)/1000-1
    
    return grid,dv0,dv1,dv2

def flatneuron(neurontree,grid,dv0,dv1,dv2,layerlabel=False):
    

    index=0
    newedges=[]
    minx =99999
    maxx =0
    for edge in neurontree.edges:
        # print(index)
        index+=1
        points=[]
        for point in edge.data[0:-1:20]:
            points.append([point.xyz[0]/20,point.xyz[1]/20,point.xyz[2]/20])
        point=edge.data[-1]
        points.append([point.xyz[0]/20,point.xyz[1]/20,point.xyz[2]/20])
        out=BoundLaplace.ComputeStreamlines(grid,dv0,dv1,
                                        dv2,copy.deepcopy(points))
        newedge = []
        
        ii = 0
        for p in out:
            depth = p[0]
            if depth != 0:
                if minx>points[ii][0]:
                    minx = points[ii][0]
                if maxx<points[ii][0]:
                    maxx = points[ii][0]
                newedge.append([points[ii][0],depth,points[ii][2]])
            ii += 1
        newedges.append(newedge)
    if maxx-minx>0:
        plt.subplots(figsize=((maxx-minx)/20,7))
        
        ax = plt.subplot(111)  
        
        ax.spines['top'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.invert_yaxis()
        plt.xlim(minx,maxx)
        for edge in newedges:
            
            if len(edge):
                ax.plot(np.array(edge)[:,0],np.array(edge)[:,1],ls='-',linewidth=0.5,c='k',zorder=0) 
        if layerlabel:
            for i in range(len(layer)):
                plt.axhline(y=layer[i]/20,ls="-",c="black", linewidth=0.5)
                plt.text(minx-18,layer[i]/20,layerName[i],fontsize=20)
        plt.yticks([])
        plt.xticks([])
    # ax = plt.subplot(122)  
    # for edge in neurontree.edges:
    #     points=[]
    #     for point in edge.data:
    #         points.append([point.xyz[0]/20,point.xyz[1]/20,point.xyz[2]/20])
    #     ax.plot(np.array(points)[:,0],np.array(points)[:,1],ls='-',c='k',zorder=0)   
    # plt.show()


if __name__ == '__main__':
    import IONData 

    grid,dv0,dv1,dv2 = getStreamLine()

    iondata =IONData.IONData()

    fig,ax = plt.subplots(figsize=(11,7))
    
    neurontree = iondata.getNeuronTreeByID('192106','001.swc')


    flatneuron(neurontree,grid,dv0,dv1,dv2,240)