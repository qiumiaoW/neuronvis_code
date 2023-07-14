import json
import numpy as np
import pandas as pd
import nrrd
import os,sys,glob,re
import pickle
from scipy import stats
import trimesh
import plotly.graph_objects as go
from skimage import measure

class BrainArea():
    json_path = r"../resource/1.json"
    annotation_10_2017 = r"../resource/annotation_10_2017.nrrd"
    allobjs = glob.glob(os.path.join(r"../resource/allobj","*.obj"))


    # json_path = os.path.join(rootpath,"files","1.json")
    # annotation_10_2017 = os.path.join(rootpath,"files","annotation_10_2017.nrrd")
    # annotation_gene = os.path.join(rootpath,"files","gene_atlas_3d_coronal_filled.nrrd")
    # annotation_hyc = os.path.join(rootpath,"files","annotation_HIP_hyc.nrrd")
    # PixelPointNum_path = os.path.join(rootpath,"files","all_PixelPointNum.pkl")

    # map_AP_coords = pd.read_csv(os.path.join(rootpath,"files","map_AP_coords.csv"))
    # map_DV_coords = pd.read_csv(os.path.join(rootpath,"files","map_DV_coords.csv"))
    # map_ML_coords = pd.read_csv(os.path.join(rootpath,"files","map_ML_coords.csv"))

    # CA1_axis_right=pd.read_csv(os.path.join(rootpath,"files","axis","axis100","CA1_UID382.right.axis.csv"))
    # CA2_axis_right=pd.read_csv(os.path.join(rootpath,"files","axis","axis100","CA2_UID423.right.axis.csv"))
    # CA3_axis_right=pd.read_csv(os.path.join(rootpath,"files","axis","axis100","CA3_UID463.right.axis.csv"))
    # DG_axis_right=pd.read_csv(os.path.join(rootpath,"files","axis","axis100","DG_UID726.right.axis.csv"))
    # SUB_axis_right=pd.read_csv(os.path.join(rootpath,"files","axis","axis100","SUB_UID502.right.axis.csv"))
    # HIP_axis_right=pd.read_csv(os.path.join(rootpath,"files","axis","axis100","HIP_UID1080.right.axis.csv"))
    # ProS_axis_right=pd.read_csv(os.path.join(rootpath,"files","axis","axis100","ProS_UID484682470.right.axis.csv"))

    # CA1_axis_right2=pd.read_csv(os.path.join(rootpath,"files","axis","axis1000","CA1_UID382.right.axis.csv"))
    # CA2_axis_right2=pd.read_csv(os.path.join(rootpath,"files","axis","axis1000","CA2_UID423.right.axis.csv"))
    # CA3_axis_right2=pd.read_csv(os.path.join(rootpath,"files","axis","axis1000","CA3_UID463.right.axis.csv"))
    # DG_axis_right2=pd.read_csv(os.path.join(rootpath,"files","axis","axis1000","DG_UID726.right.axis.csv"))
    # SUB_axis_right2=pd.read_csv(os.path.join(rootpath,"files","axis","axis1000","SUB_UID502.right.axis.csv"))
    # HIP_axis_right2=pd.read_csv(os.path.join(rootpath,"files","axis","axis1000","HIP_UID1080.right.axis.csv"))
    # ProS_axis_right2=pd.read_csv(os.path.join(rootpath,"files","axis","axis1000","ProS_UID484682470.right.axis.csv"))

    mid_z = 569.5 # for obj fils, the z value to seperate left brain and right brain, which is 1/10 of that in swc file.
    def __init__(self):
        with open(BrainArea.json_path,"r") as f:
            self.info = json.load(f)
        self.all_lists=[[(997,'root','root')]] # initial at root, will extend to all.
        self._construct_all_ba_list() # construct a brain area lists of each level
        self.readdata =None
        # try:
        # self.annotation() # load the nrrd as numpy array scale 1:10, pixel_value equals to the brain_area id
        # except Exception as e:
        #     print(e)
        #     print("memory out")

    def annotation(self,path = None):
        """
        loading standard brain in nrrd as numpy array. related info is in self.header
        Attention, the scale is 1/10 of swc file.
        """
        print("loading nrrd ... ")
        path = BrainArea.annotation_10_2017 if path is None else path
        """
        条件表达式：
        if path == None:
            path = BrainArea.annotation_10_2017
        else:
            path = path
        """
        if self.readdata is None:
            self.readdata, self.header = nrrd.read(path,index_order='F')
        print("loaded %s"%path)

    @property
    def all_lists_flatten(self):
        temp = [[j[1] for j in i][-1] for i in self.all_lists]
        temp.append("None")
        return temp

    @property
    def all_lists_PixelValue_flatten(self):
        temp = [[j[0] for j in i][-1] for i in self.all_lists]
        temp.append("None")
        return temp

    def _construct_all_ba_list(self,info_dict=None):
        """
        hierarchical brain areas in list, each of which include "id","acronym" and "name".
        However, "parent_structure_id"  is also used.
        """
        info_dict = self.info['msg'][0] if info_dict ==  None else info_dict
        for child_dict in info_dict["children"]:            
            for each_list in self.all_lists:
                if child_dict['parent_structure_id']==each_list[-1][0]:
                    new_list = each_list.copy()
                    new_list.append((child_dict['id'],child_dict['acronym'],child_dict['name']))
                    self.all_lists.append(new_list)

            if "children" in child_dict.keys():
                self._construct_all_ba_list(info_dict=child_dict)
            else:
                pass
    def show_level_of_brain_area(self,info_dict=None,n=0):
        """
        a function just show all the brain areas hierachically
        """
        info_dict = self.info["msg"][0] if info_dict == None else info_dict
        if n==0:
            print(info_dict["id"],info_dict["acronym"],info_dict["graph_order"],info_dict["st_level"])
        else:
            print("·"*n,info_dict["id"],info_dict["acronym"],info_dict["graph_order"],info_dict["st_level"])
        n = n+1

        for level in info_dict["children"]:
            self.show_level_of_brain_area(info_dict=level,n=n)

    def search_brain_area(self,id_PixelValue):
        """
        id_PixelValue could be brain_area id or brain_are acronym
        """
        for ba_list in self.all_lists:
            if ba_list[-1][0] == id_PixelValue or ba_list[-1][1] == id_PixelValue:
                # print([i[1] for i in ba_list])
                return ba_list



    def search_brain_area_obj(self,id_PixelValue):
        """
        id_PixelValue could be brain_area id or brain_area acronym
        """
        BrainArea.allobjs
        ba_series = self.search_brain_area(id_PixelValue)
        searched_obj_files=[]
        for ba in ba_series:
            brain_id = ba[0]
            try:
                searched_obj_file = [i for i in BrainArea.allobjs if re.findall("(\d+).obj",i)[0]==str(brain_id)][0]
                searched_obj_files.append(searched_obj_file)
            except:
                pass
        return searched_obj_files


    def search_children_bas(self,target_ba):
        children_ba = []
        for ba in self.all_lists:
            if len(ba)>1:
                if ba[-2][1] == target_ba:
                    children_ba.append(ba[-1][1])
        if len(children_ba)>0:
            return children_ba
        else:
            # print("it's the last level ba")
            return None

    def search_children_pix(self,target_ba):
        children_pix = []
        for ba in self.all_lists:
            if len(ba)>1:
                if ba[-2][1] == target_ba:
                    children_pix.append(ba[-1][0])
        if len(children_pix)>0:
            return children_pix
        else:
            # print("it's the last level ba")
            return None
 
    def search_father_bas(self,target_ba):
        ba_list = self.search_brain_area(target_ba)
        return ba_list[-2]

    def get_all_children_areas(self,area,pixelvalue=False):
        """
        area 必须是标准脑内的
        """
        all_children_areas_lists=[]
        def recurse(area,all_children_areas_lists):
            all_children_areas_lists.append(area)
            child_areas = self.search_children_bas(area)
            if not child_areas is None:
                all_children_areas_lists+=child_areas
                for area in child_areas:
                    recurse(area,all_children_areas_lists)
            else:
                return 
        recurse(area,all_children_areas_lists)
        if pixelvalue:
            all_children_areas_PV_lists = [self.search_brain_area(i)[-1][0] for i in all_children_areas_lists]
        else:
            all_children_areas_PV_lists = [self.search_brain_area(i)[-1][1] for i in all_children_areas_lists]

        return all_children_areas_PV_lists
    

    def get_volume_of_bas(self,areas):
        PixelPointNum = load_pkl(self.PixelPointNum_path)
        volumes=[]
        for area in areas:
            try:
                all_children_areas_PV_lists  = self.get_all_children_areas(area,pixelvalue=True)
            except:
                print("contains unkonw area %s"%area)
                continue
            volume=0
            for pv in all_children_areas_PV_lists:
                volume+=PixelPointNum.get(pv,0)
            volumes.append([area,volume])
        return volumes

    def downstream(self,):
        """
        return all the brain area as a nested dict
        ds1,ds2,ds3... means downstream level 1/2/3...
        """
        downstream={}
        downstream["ds1"] = {"root":self.search_children_bas("root")}
        for level in [2,3,4,5,6,7,8,9,10]:
            downstream["ds%s"%level]={}
            flat_downstream=[]
            for i in list(downstream["ds%s"%(level-1)].values()):
                flat_downstream = flat_downstream + i
            for ds in flat_downstream:
                ds_bas = self.search_children_bas(ds)
                if not ds_bas is None:
                    downstream["ds%s"%level][ds]=ds_bas
        return downstream

    def isAinB(self,A,B):
        """
        Judge wether brain area A is the children's area or children's children's area of B.
        yes return 1
        no return 0
        """
        B_ba_series = self.search_brain_area(B)
        A_ba_series = self.search_brain_area(A)
        if B_ba_series[-1] in A_ba_series:
            return 1
        else:
            return 0

    def search_areaList(self,area):
        all_level_list = []
        target_level_list = []
        for i in self.all_lists:
            regions = []
            for a in i:
                regions.append(a[-2])
            all_level_list.append(regions)
        for i in all_level_list:
            if area in i:
                print(i)

    def get_areaList(self,area):
        all_level_list = []
        target_level_list = []
        for i in self.all_lists:
            regions = []
            for a in i:
                regions.append(a[-2])
            all_level_list.append(regions)
        for i in all_level_list:
            if area in i:
                target_level_list.append(i)
        return target_level_list

    def expand_ba_in_balist(self,target_ba,specified_ba_lists=None):
        """
        expand the target_ba in specified_ba_lists, and replace it with its children_ba
        Attetion: the target_ba should be in specified_ba_lists.
        target_ba: 
        specified_ba_lists: 
        """
        specified_ba_lists=[target_ba] if specified_ba_lists is None else specified_ba_lists
        new_ba_lists=[]
        if target_ba in specified_ba_lists:
            children_ba = self.search_children_bas(target_ba)
            if children_ba is None:
                print("no children_ba in %s"%target_ba)
                return specified_ba_lists
            for area in specified_ba_lists:
                if area == target_ba:
                    new_ba_lists = new_ba_lists+children_ba
                else:
                    new_ba_lists.append(area)
        return new_ba_lists

    def _search_contained_bas_in_target_ba(self,target_ba):
        """
        A high level brain area contains a lot of low level brain areas
        when we need to generate a fullfilled 3d numpy mask, we need all the contained low level brain areas
        """
        contained_bas = []
        for area in self.all_lists:
            if self.isAinB(area[-1][0],target_ba):
                contained_bas.append(area[-1])
            else:
                pass
        return contained_bas

    def mask3d_of_brain_area(self,target_ba,downsample=10):
        """
        generage a 3d mask of numpy arrays constructed all by 0 and 1
        for convinient and simply the calculation, we only keep the left brain.
        """
        contained_bas = self._search_contained_bas_in_target_ba(target_ba)
        contained_pv_areas = [i[0] for i in contained_bas]

        self.annotation()
        mask = np.isin(self.readdata[::downsample,::downsample,::downsample],contained_pv_areas) # True or False
            
        #  only values in left brain are kept, values in right brain is discarded because of symmetry
        mask[:,:,int(self.mid_z/downsample):] = False 
        mask = np.where(mask==True,1,0) # 0 or 1
        
        return mask # only left brain 

    def _get_injection_coord_ref(self,x,map_coord):
        """
        x for AP
        y for DV
        z for ML
        """
        if x < map_coord.iloc[:,0].min() or x > map_coord.iloc[:,0].max():
            print("采用线性拟合，准确度降低")
            k,intercept,r,p,std_err = stats.linregress(map_coord.iloc[:,0],map_coord.iloc[:,1])
            y = k*x+intercept
        else:
            for i in np.arange(len(map_coord)):
                if map_coord.iloc[:,0][i]<=x and map_coord.iloc[:,0][i+1]>x:
                    x1 = map_coord.iloc[:,0][i]
                    x2 = map_coord.iloc[:,0][i+1]
                    y1 = map_coord.iloc[:,1][i]
                    y2 = map_coord.iloc[:,1][i+1]
                    y= (y2-y1)*(x-x1)/(x2-x1)+y1
                    break
        return round(y,2)

    def get_injection_coord_ref(self,x,y,z,shrink=10):
        # 因为给定的坐标往往是10倍于nrrd文件的，所以这里默认除以10
        x = int(x/10)
        y = int(y/10)
        z = int(z/10)
        # 如果Z 在左脑半球，那么镜像对称到右边
        if z<self.mid_z:
            z = 2*self.mid_z-z
        AP = self._get_injection_coord_ref(x,self.map_AP_coords)
        ML = self._get_injection_coord_ref(z,self.map_ML_coords)
        DV = self._get_injection_coord_ref(y,self.map_DV_coords)
        print("AP: %s(mm), ML: ±%s(mm), DV: %s(mm)"%(AP,ML,DV))
        return AP, ML, DV


from sklearn.cluster import KMeans

def _crop_mask(mask):
    """
    return the incides of the miniest 3D numpy arrays that contains non-zero values
    mask: result of BrainArea().mask3d_of_brain_area(target_ba,downsample)
    """
    all_x,all_y,all_z = np.where(mask==1)

    min_x,min_y,min_z = [np.min(all_x),np.min(all_y),np.min(all_z)]
    max_x,max_y,max_z = [np.max(all_x),np.max(all_y),np.max(all_z)]

    cropped_mask = mask[min_x:max_x+1,min_y:max_y+1,min_z:max_z+1]

    c_x,c_y,c_z = np.where(cropped_mask!=0)
    return  min_x,min_y,min_z,c_x,c_y,c_z

def _sort_xyz(x,y,z):
    #先将所有的点按照y从小到大排列
    sorted_by_y = pd.DataFrame(np.array((x,y,z)).T,columns=["x","y","z"]).sort_values(by=["y"],ascending=True).reset_index(drop=True)
    #再将前3个点按照x从小到大排列
    sorted_by_y[:3]=sorted_by_y[:3].sort_values(by=["x"],ascending=True).reset_index(drop=True) 
    return sorted_by_y.reset_index().values
    
def divided_ba_by_Kmeans(ba,target_ba,downsample=10,n_clusters=10,show_in_jn=False):
    """
    Arguments:
        ba: class BrainArea
        target_ba,
    return the coordinates of the center points in all the clusters.
    target_ba: CA1 CA2,CA3,etc, better to have an line-like axis
    downsample: the the mask could be down-sampled to save memory and accelerate the process
    n_clusters: how many parts you need the brain area to be dividede into.
    """
    file_path = r"%s_kmeans_downsample_%s_n_clusters_%s.pkl"%(target_ba,downsample,n_clusters)

    if os.path.exists(file_path):
        print("%s coords exists"%target_ba)
        coords = load_pkl(file_path)
    else:
        
        mask = ba.mask3d_of_brain_area(target_ba,downsample)

        #first crop the zone that are all zerons to lower the datasize
        min_x,min_y,min_z,c_x,c_y,c_z = _crop_mask(mask)
        arrs = np.array([c_x,c_y,c_z]).T
        estimator = KMeans(n_clusters=n_clusters).fit(arrs)

        df = pd.DataFrame(arrs,columns=["x","y","z"])
        # get the center coordinate of every cluster
        df["label"] = estimator.labels_ 
        clustered_points = df.groupby(by=["label"]).mean().values

        # restore the coordinates because of the previous lower-size
        ds_x = np.array([int(i) for i in clustered_points[:,0]])+min_x
        ds_y = np.array([int(i) for i in clustered_points[:,1]])+min_y
        ds_z = np.array([int(i) for i in clustered_points[:,2]])+min_z


        #case the poits along the longitudianl axis could not arrange as what we want so here reply a func _sort_xyz especially for 10 points
        coords =  _sort_xyz(ds_x*downsample,ds_y*downsample,ds_z*downsample)
        save_pkl(coords,file_path)
    #whether to show the pic
    if show_in_jn:
        show_in_jupyter_notebook(coords[:,1],coords[:,2],coords[:,3],ba.search_brain_area_obj(target_ba)[-1])
    return coords





def load_pkl(file_path,show=False):
    with open(file_path,"rb") as f:
        result = pickle.load(f)
    if show:
        print("%s is loaded"%file_path)
    return result

def save_pkl(result,file_path,show=False):
    with open(file_path,"wb") as f:
        pickle.dump(result,f)
    if show:
        print("%s is saved"%file_path)



def show_in_jupyter_notebook(x,y,z,obj_file_path):
    trace1 = go.Scatter3d(
        x=x*10,
        y=y*10,
        z=z*10,
        opacity=0.5,
        mode="markers",
         marker=dict(
            size=2,
            color="black",
            colorscale='Viridis',
        ),
            line=dict(
            color='darkblue',
            width=0
        )
      )

    trace2 = go.Scatter3d(
            x=x*10,
            y=y*10,
            z=2*5695-z*10,
            opacity=0.5,
            mode="markers",
             marker=dict(
                size=2,
                color="black",
                colorscale='Viridis',
            ),
                line=dict(
                color='darkblue',
                width=0
            )
          )


    v= trimesh.load_mesh(obj_file_path)

    volume = go.Mesh3d(
        x=v.vertices[:, 0],
        y=v.vertices[:, 1],
        z=v.vertices[:, 2],
        i=v.faces[:, 0],
        j=v.faces[:, 1],
        k=v.faces[:, 2],
        opacity=0.1,
        color="red",
        hoverinfo='none')

    fig = go.Figure([trace1,trace2,volume])

    fig.show()


def _split_mesh_according_to_x(v,x):
    """
    v: trimesh.load_mesh
    x: x (same to sacle of ba.readdata)
    """
    pre_v = v.slice_plane(plane_origin=(x,0,0),plane_normal=(-1,0,0))
    post_v = v.slice_plane(plane_origin=(x,0,0),plane_normal=(1,0,0))
    return pre_v,post_v

def split_mesh(obj_file_path,x_list):
    """
    obj_file_path: ba.search_brain_area_obj
    x_list: where to have the plane for slicing
    """
    post_v = trimesh.load_mesh(obj_file_path)
    vs = []
    for x in x_list:
        pre_v,post_v = _split_mesh_according_to_x(post_v,x)
        vs.append(pre_v)
    vs.append(post_v)
    
    return vs

def generate_splitted_volumes(obj_file_path,x_list,opacities=None,colors=None):
    """
    obj_file_path: ba.search_brain_area_obj
    x_list: where to have the plane for slicing
    opacities: length of which is 1 larger than x_list,if None, default to be [0.1] * len(x_list+1)
    colors: length of which is 1 larger than x_list, is None default to be ["red","orange","yellow","green","blue","magenta","purple"]
    """
    vs = split_mesh(obj_file_path,x_list) # length is equal to opacities or colors

    opacities = [0.1]*len(vs) if opacities is None else opacities
    colors = ["red","orange","yellow","green","blue","magenta","purple"][0:len(vs)] if colors is None else colors
    if  len(vs) > len(colors):
        print("lenth of param: colors is not enough")
    else:
        colors = colors[0:len(vs)]
    if  len(vs) > len(opacities):
        print("length of param: opacities is not enough")
    else:
        opacities = opacities[0:len(vs)]
    volumes=[]
    for v,o,c in zip(vs,opacities,colors):
        volume = go.Mesh3d(
        x=v.vertices[:, 0],
        y=v.vertices[:, 1],
        z=v.vertices[:, 2],
        i=v.faces[:, 0],
        j=v.faces[:, 1],
        k=v.faces[:, 2],
        opacity=o,
        color=c
    )
        volumes.append(volume)
    return volumes
def generate_volume(obj_file_path,opacity=None,color=None):
    v = trimesh.load_mesh(obj_file_path)
    volume = go.Mesh3d(
    x=v.vertices[:, 0],
    y=v.vertices[:, 1],
    z=v.vertices[:, 2],
    i=v.faces[:, 0],
    j=v.faces[:, 1],
    k=v.faces[:, 2],
    opacity=0.1 if  opacity is None else opacity,
    color="grey" if color is None else color
)
    return [volume]

def generate_obj(pv,readdata,obj_file_path):
    """
    when we segmented a customized area save as a pixel value in nrrd file
    we need to recognize this new-adding part and generage the obj file for 3D ploting.
    however, this obj was larger than existed other obj files. something could be modified
    Arguments:
        pv: pixel value of specified brain areas
        readdata: ba.readdata by loadning nrrd files
        obj_file_path: the location to save the obj.
    """
    readdata = readdata
    temp = readdata==1
    # readdata matrix is 10 times smaller than that in obj file, so set spacing @ (10,10,10). step_size make it smoother looking but larger size.
    verts,faces,normals,values = measure.marching_cubes_lewiner(temp,0,spacing=(10,10,10),step_size=1)
    # cause the index is start from 0.
    faces = faces+1
    thefile = open(obj_file_path, 'w')
    for item in verts:
      thefile.write("v {0} {1} {2}\n".format(item[0],item[1],item[2]))

    for item in normals:
      thefile.write("vn {0} {1} {2}\n".format(item[0],item[1],item[2]))

    for item in faces:
      thefile.write("f {0}//{0} {1}//{1} {2}//{2}\n".format(item[0],item[1],item[2]))  

    thefile.close()
