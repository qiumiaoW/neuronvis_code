import os,sys,re

sys.path.append(r"../")
root_path = r"../"
root_db_path = os.path.join(root_path, "data_base")
root_core_path = os.path.join(root_path, "scripts")
root_var_path = os.path.join(root_path,"results","Vars")
root_dp_path = os.path.join(root_path,"results","downstream_pattern")

import numpy as np
from swc import *
from unit import unit
from brain_area import BrainArea as BA
ba = BA()

from Ntype import neuron_type
from database import database
db = database()
nt = neuron_type()


from multiprocessing import Pool


def add_PointPixelValues(neuron_id,ba):

    save_dir = os.path.join(root_db_path,"PointPixelValues")
    if not os.path.exists(save_dir):
        os.mkdir(save_dir)
    save_path = os.path.join(save_dir,"%s.pkl"%neuron_id)
    if not os.path.exists(save_path):
        s = load_pkl(db.var_path("s",neuron_id))
        data = s.data
        PointPixelValues=[]
        for data_point in data:
            coord = data_point[2:5]
            PointPixelValue = s._getPointPixelValue(coord,ba.readdata,scale=10)
            # data_point.append(PointPixelValue)
            PointPixelValues.append(PointPixelValue)
        save_pkl(PointPixelValues,save_path,show=True)
    else:
        print("existed")

def main_add_PointPixelValues():
    ba.annotation()
    for neuron_id in nt.All_neuron_ids:
        add_PointPixelValues(neuron_id,ba,) # 一定要加一个逗号


def add_PointPixelDistances(neuron_id):
    save_dir = os.path.join(root_db_path,"PointPixelDistances")
    if not os.path.exists(save_dir):
        os.mkdir(save_dir)
    save_path = os.path.join(save_dir,"%s.pkl"%neuron_id)
    if not os.path.exists(save_path):
        s = load_pkl(db.var_path("s",neuron_id))
        data=s.data
        # 计算像素距离
        PointPixelDistances=[]
        for data_point in data:
            if data_point[0] == 1 or data_point[6] == -1:
                PointPixelDistances.append(0)
            else:
                coord1 = data_point[2:5]
                coord2 = data[data_point[6]-1][2:5] # father point
                PointPixelDistance = np.sqrt((coord1[0]-coord2[0])**2+(coord1[1]-coord2[1])**2+(coord1[2]-coord2[2])**2)
                PointPixelDistances.append(PointPixelDistance)
        save_pkl(PointPixelDistances,save_path,show=True)
    else:
        print("existed")

def main_PointPixelDistances():
    p = Pool(12)
    for neuron_id in nt.All_neuron_ids:
        p.apply_async(add_PointPixelDistances,(neuron_id,)) # 一定要加一个逗号
    p.close()
    p.join()


def add_PointIpsiContra(neuron_id):

    save_dir = os.path.join(root_db_path,"PointIpsiContra")
    if not os.path.exists(save_dir):
        os.mkdir(save_dir)
    save_path = os.path.join(save_dir,"%s.pkl"%neuron_id)
    if not os.path.exists(save_path):
        s = load_pkl(db.var_path("s",neuron_id))
        data=s.data
        soma_coord = load_pkl(db.var_path("soma_coord",neuron_id))
        somaz=soma_coord[4]
        IpsiContra=[]
        for data_point in data:
            pz = data_point[4]
            if (pz-5695)*(somaz-5695)>=0:
                IpsiContra.append("ipsi")
            else:
                IpsiContra.append("contra")
        save_pkl(IpsiContra,save_path,show=True)
    else:
        print("existed")

def main_PointIpsiContra():
    p = Pool(12)
    for neuron_id in nt.All_neuron_ids:
        p.apply_async(add_PointIpsiContra,(neuron_id,)) # 一定要加一个逗号
    p.close()
    p.join()


if __name__ == '__main__':
    # for neuron_id in nt.HIP_neurons:
    #     print(neuron_id)
    #     add_PointPixelDistances(neuron_id)
    main_add_PointPixelValues()
    main_PointPixelDistances()
    main_PointIpsiContra()