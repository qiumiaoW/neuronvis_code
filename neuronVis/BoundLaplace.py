import nrrd
import IONData

def LaplaceStep(grid,out):
    gridsize = grid.shape
    convergence = 0.0
    oldvalue=0
    tmpvalue=0
    newvalue=0
    thirdboundary = 19.9

    for v0 in range(gridsize[0]):
        for v1 in range(gridsize[1]):
            for v2 in range(gridsize[2]):
                gridvoxel=grid[v0,v1,v2]
                if gridvoxel > 0 and gridvoxel < 10:
                    tmpvalue=0.0
                    oldvalue = out[v0,v1,v2]
                    counter=0.0
                    if grid[v0+1,v1,v2] < thirdboundary:
                        counter += 1
                        tmpvalue += out[v0+1,v1,v2]
                    if grid[v0-1,v1,v2] < thirdboundary:
                        counter += 1
                        tmpvalue += out[v0-1,v1,v2]
                    if grid[v0,v1+1,v2] < thirdboundary:
                        counter += 1
                        tmpvalue += out[v0,v1+1,v2]
                    if grid[v0,v1-1,v2] < thirdboundary:
                        counter += 1
                        tmpvalue += out[v0,v1-1,v2]
                    if grid[v0,v1,v2+1] < thirdboundary :
                        counter += 1
                        tmpvalue += out[v0,v1,v2+1]
                    if grid[v0,v1,v2-1] < thirdboundary :
                        counter += 1
                        tmpvalue += out[v0,v1,v2-1]
                    tmpvalue = tmpvalue / counter
                    oldvalue = out[v0,v1,v2]
                    # over-relaxation:
                    newvalue = oldvalue + 1.666 * ( tmpvalue - oldvalue )
                    if newvalue < 0 or newvalue > 10:
                        out[v0,v1,v2] = tmpvalue
                    else:
                        out[v0,v1,v2] = newvalue
                    convergence += abs(oldvalue - out[v0,v1,v2])
    return convergence


def BoundLaplace(grid,out,it=100,minconvergence=0.00001):

    normalize_factor = 1.0 / LaplaceStep(grid,out)
    for i in range(it):
            # call a single relaxation step and multiple output by the
            # normalization factor for convergence checking
            convergence = LaplaceStep(grid, out) * normalize_factor
            print("iteration", i, ":", convergence)
            if convergence<minconvergence:
                break;






if __name__=="__main__":
    from PIL import Image
    import numpy as np
    iondata = IONData.IONData()
    res,gridpath = iondata.getFileFromServer("boundlaplace100.nrrd")
    grid,header = nrrd.read(gridpath)
    relaxation = grid.copy().astype(np.float32)
    BoundLaplace(grid,relaxation,30)

    im50=grid[50,30:40,20:30]*3000
    img50 = Image.fromarray(im50)

    im50=relaxation[50,:,:].astype(np.float32)*20
    img50 = Image.fromarray(im50)

    img50.show()
    pass