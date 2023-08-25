# In[1] import 
import volume
import matplotlib.pyplot as plt
from skimage import measure,io
from scipy import ndimage
import trimesh
import IONData 
# In[] render volume and soma point 
iondata = IONData.IONData()
cube = volume.FNTCube()
sampleid='210726'
neuron='004.swc'
tree = iondata.getRawNeuronTreeByID(sampleid,neuron)
tree.root
cube.setSampleID(sampleid)
# cube.setMouseCoord(6719.08,2002.89,4665.78) # cortex
# cube.setMouseCoord(6220.28,3380.16,6409.23) # th
# cube.setMouseCoord(6016.28,3820.16,6315.23) # th
cube.setMouseCoord(3316.73,4630.76,5811.05) # th
cube.radiu=2

# cube.setMouseCoord(3459.95,1743.75,6370.94) #mean=137
    
render = volume.VolumeRender()
render.setFNTCube(cube)
render.volume1.clim=(20,1000)
volume.app.run()

# %%

pos = render.physicalPoint2LocalPoint([cube.mouseCoord],True)
print(pos)
x=pos[0][0]
y=pos[0][1]
z=pos[0][2]
print(cube.volume.shape)
crop = cube.volume[z-40:z+40,y-80:y+80,x-80:x+80]

# %%


crop = ndimage.gaussian_filter(crop, sigma=1.5)
zslice = crop[int(crop.shape[0]/2),:,:]
print(x,y,z,zslice)
plt.imshow(zslice)


# %%
verts, faces, t1, t2 = measure.marching_cubes(crop, level=200,spacing=(cube.pixelSpace[2],cube.pixelSpace[1],cube.pixelSpace[0]),method='lorensen')

mesh = trimesh.Trimesh(vertices=verts,
                            faces=faces,
                            )
# %%
mesh.show()
mesh.export("../resource/testwxf.obj")
# %%
