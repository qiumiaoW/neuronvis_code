import numpy as np
import nrrd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import KDTree
import plotly.graph_objs as go
from plotly.subplots import make_subplots
import numpy as np
import nrrd
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from skimage.measure import marching_cubes
import trimesh
import multiprocessing
from tqdm import tqdm
import open3d as o3d

print('1. 读取 nrrd 文件')
file_path = r"../data_base/ENT_boundary.nrrd"
data, header = nrrd.read(file_path)

print('提取像素值为1的部分')
binary_data = (data == 1)

print('使用 marching_cubes_lewiner 提取几何体的表面')
verts, faces, normals, curvatures = marching_cubes(binary_data)
mesh = trimesh.Trimesh(vertices=verts, faces=faces)

mesh.export('../data_base/ENT.stl', file_type='stl')
