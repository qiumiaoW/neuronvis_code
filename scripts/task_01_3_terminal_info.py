import os,sys,re

sys.path.append(r"../")
root_path = r"../"
root_db_path = os.path.join(root_path, "data_base")
root_core_path = os.path.join(root_path, "scripts")
root_var_path = os.path.join(root_path,"results","Vars")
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


def add_terminal_locations(neuron_id,ba):

    save_dir = os.path.join(root_db_path,"terminal_locations")
    if not os.path.exists(save_dir):
        os.mkdir(save_dir)
    save_path = os.path.join(save_dir,"%s.pkl"%neuron_id)
    if not os.path.exists(save_path):
        s = load_pkl(db.var_path("s",neuron_id))
        id_pv_terminals = s.getTerminalPointsPV(ba.readdata)
        terminal_locations = [s.search_brain_area(ba.all_lists,i) for i in id_pv_terminals]
        save_pkl(terminal_locations,save_path,show=True)
    else:
        print("existed")

def main_single():
    ba.annotation()
    for neuron_id in nt.All_neuron_ids:
        add_terminal_locations(neuron_id,ba)


def add_terminal_coords(neuron_id):
    save_dir = os.path.join(root_db_path,"terminal_coords")
    if not os.path.exists(save_dir):
        os.mkdir(save_dir)
    save_path = os.path.join(save_dir,"%s.pkl"%neuron_id)
    if not os.path.exists(save_path):
        s = load_pkl(db.var_path("s",neuron_id))
        terminal_coords = s._getTerminalPointsCorrds()
        save_pkl(terminal_coords,save_path,show=True)
    else:
        print("existed")

def main_terminal_coords():
    p = Pool(12)
    for neuron_id in nt.All_neuron_ids:
        p.apply_async(add_terminal_coords,(neuron_id,)) # 一定要加一个逗号
    p.close()
    p.join()


if __name__ == '__main__':
    main_single()
    main_terminal_coords()