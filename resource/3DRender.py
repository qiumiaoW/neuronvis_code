import sys,os

if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append("E:\\jupyter\\dataanalyse\\anlaysmodel\\neuron-vis\\neuronVis")

import RenderGL
import GeometryAdapter
import Visual as nv
import numpy as np
import random
import json,sys,os,copy

list1=['E:/2022\时空芯片项目/total_cell_T311_mouse_t001_3D_20220218.txt','E:/2022\时空芯片项目/total_cell_T312_mouse_t001_3D_20220218.txt','E:/2022\时空芯片项目/total_cell_T313_mouse_t001_3D_20220218.txt','E:/2022\时空芯片项目/total_cell_T315_mouse_t001_3D_20220218.txt','E:/2022\时空芯片项目/total_cell_T317_mouse_t001_3D_20220218.txt']
list2=['E:/2022\时空芯片项目/total_cell_annotation_T311_mouse_t001_2D_20220218_type20220314.txt','E:/2022\时空芯片项目/total_cell_annotation_T312_mouse_t001_2D_20220218_type20220314.txt','E:/2022\时空芯片项目/total_cell_annotation_T313_mouse_t001_2D_20220218_type20220314.txt','E:/2022\时空芯片项目/total_cell_annotation_T315_mouse_t001_2D_20220218_type20220314.txt','E:/2022\时空芯片项目/total_cell_annotation_T317_mouse_t001_2D_20220218_type20220314.txt']

ga = GeometryAdapter.GeometryAdapter()
#随机生成265个颜色
colormap = []
for i in range(266):
    colormap.append([random.random(),random.random(),random.random()])
#遍历文件
for k,j in zip(list1,list2):
    # print(k)
    #read txt file
    my_file = np.loadtxt(k)
    # my_file = np.loadtxt('E:/2022\时空芯片项目/total_cell_T313_mouse_t001_3D_20220218.txt')
    #海马hip子脑区list
    regiondata=[]
    regionlist=[1080]
    regionlist2=[1080]
    def getregion(id):
        for regions in regiondata[id]['children_id_array']:
            regionlist.append(regions)
            getregion(str(regions))
    def getRegionChildren(id):
        for regionID,region in regiondata.items():
            if region["parent_id"] in regionlist:
                regionlist2.append(int(regionID))

    with open("template_region_20220114.json") as jsonfile:
        regiondata =json.load(jsonfile)['region_data']
        getregion('1080')
        getRegionChildren('1080')
        print(regionlist2)



    celltypedata = np.loadtxt(j).astype(np.int32)
    celltypedict = {}
    for cell in celltypedata:
        if cell[2] == 36 or cell[2] == 230 :
            celltypedict[cell[1]] = cell[2]
    print(celltypedict)




    # 根据subregionlist筛选data。
    my_data = []
    for row in my_file:
        # print(row[3])
        # if row[3] in regionlist2:
        #     my_data.append(row)
        #筛选dggrc2类型细胞;
        print(row[0])
        if row[0] in list(celltypedict.keys()):
            my_data.append(row)
    my_data = np.array(my_data)




    print(my_data)
#
    x=my_data[:,6]
    y=my_data[:,7]
    z=my_data[:,8]
    cellid=my_data[:,0].astype(np.int32)

    # celltypedata = np.loadtxt('E:/2022\时空芯片项目/total_cell_annotation_T313_mouse_t001_2D_20220218_type20220314.txt').astype(np.int32)

    # celltypedata = np.loadtxt(j).astype(np.int32)


    # celltypedict={}
    #
    # for cell in celltypedata:
    #
    #     celltypedict[cell[1]]=cell[2]
    # # print(celltypedict)
    #     #只展示DGGRC2类型细胞
    #     if cell[2]==36:
    #         celltypedict[cell[1]] = cell[2]
    # print(celltypedict)







    # ga = GeometryAdapter.GeometryAdapter()
    count =len(ga.geometry.vertex)

    for i in range(0,len(x)):
        ##偏移start
        shift1= random.randint(-5, 5)
        shift2 = random.randint(-4, 10)
        shift3 = random.randint(-9, 0)
        shift4 = random.randint(-2, 17)
        shift5 = random.randint(-10, 5)
        # print("a",z)
        if z[0]==660:
            shift=shift1
        if z[0]==670:
            shift=shift2
        if z[0]==690:
            shift=shift3
        if z[0]==693:
            shift=shift4
        if z[0]==720:
            shift=shift5
    #     print(x[i])
    #     print(i)
        ga.geometry.addPoint([int(z[i]) * 10+shift*10, int(y[i]) * 10, int(x[i]) * 10], colormap[celltypedict[cellid[i]]])
        # ga.geometry.addPoint([int(z[i]) * 10 + shift * 10, int(y[i]) * 10, int(x[i]) * 10],[1,0.5,0.5])
        ##偏移end
        # ga.geometry.addPoint([int(z[i])*10, int(y[i])*10, int(x[i])*10],colormap[celltypedict[cellid[i]]])
        ga.geometry.addIndex(i+count)
ga.geometry.drawModel = 'points'

neuronvis = nv.neuronVis()
brain=neuronvis.addRegion('HIP',color=[0.5,1.0,0.5])

neuronvis.render.setPointSize(1)#设置点的大小
neuronvis.render.addGeometry(ga.geometry)
# neuronvis.render.setLookAt(eye=(0.,0.0,10000),center=(0,0,0),up=(1,0,0))
neuronvis.render.setLookAt(eye=(10000,0,10000),center=(0,0,0),up=(1,0,0))
# neuronvis.render.setView(type='dorsal')
neuronvis.render.run()


