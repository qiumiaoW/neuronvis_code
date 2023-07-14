import os,sys,re

sys.path.append(r"../scripts")
root_path = r"../"
root_db_path = os.path.join(root_path, "data_base")
root_core_path = os.path.join(root_path, "scripts")
root_var_path = os.path.join(root_path,"data_base")
root_dp_path = os.path.join(root_path,"results","downstream_pattern")


from swc import *
from unit import unit
from brain_area import BrainArea as BA
ba = BA()

from Ntype import neuron_type
from database import database
db = database()
nt = neuron_type()


from multiprocessing import Pool


def add_somalocation(neuron_id,ba):

    save_dir = os.path.join(root_db_path,"somalocation")
    if not os.path.exists(save_dir):
        os.mkdir(save_dir)
    save_path = os.path.join(save_dir,"%s.pkl"%neuron_id)
    if not os.path.exists(save_path):
        s = load_pkl(db.var_path("s",neuron_id))
        id_pv_soma = s.getSomaPointPV(ba.readdata)
        somalocation = s.search_brain_area(ba.all_lists,id_pv_soma)
        save_pkl(somalocation,save_path,show=True)
    else:
        print("existed")

def main_single():
    ba.annotation()
    for neuron_id in nt.All_neuron_ids:
        add_somalocation(neuron_id,ba)


def add_soma_coord(neuron_id):
    save_dir = os.path.join(root_db_path,"soma_coord")
    if not os.path.exists(save_dir):
        os.mkdir(save_dir)
    save_path = os.path.join(save_dir,"%s.pkl"%neuron_id)
    if not os.path.exists(save_path):
        s = load_pkl(db.var_path("s",neuron_id))
        soma_coord = s._getSomaPointCorrd()
        save_pkl(soma_coord,save_path,show=True)
    else:
        print("existed")

def main_soma_coord():
    p = Pool(12)
    for neuron_id in nt.All_neuron_ids:
        p.apply_async(add_soma_coord,(neuron_id,)) # 一定要加一个逗号
    p.close()
    p.join()

def add_SomaIpsiContra(neuron_id):
    save_dir = os.path.join(root_db_path,"SomaIpsiContra")
    if not os.path.exists(save_dir):
        os.mkdir(save_dir)
    save_path = os.path.join(save_dir,"%s.pkl"%neuron_id)
    if not os.path.exists(save_path):
        soma_coord = load_pkl(db.var_path("soma_coord",neuron_id))
        if soma_coord[4] < 5695: # located at left brain
            SomaIpsiContra = "left"
        else:
            SomaIpsiContra = "right"
        save_pkl(SomaIpsiContra,save_path,show=True)
    else:
        print("existed")

def main_SomaIpsiContra():
    p = Pool(12)
    for neuron_id in nt.All_neuron_ids:
        p.apply_async(add_SomaIpsiContra,(neuron_id,)) # 一定要加一个逗号
    p.close()
    p.join()

if __name__ == '__main__':
    main_single()
    main_soma_coord()
    main_SomaIpsiContra()