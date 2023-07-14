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


def add_terminal_counts_in_latest_BAs(neuron_id):

    save_dir = os.path.join(root_db_path,"terminal_counts_in_latest_BAs")
    if not os.path.exists(save_dir):
        os.mkdir(save_dir)
    save_path = os.path.join(save_dir,"%s.pkl"%neuron_id)
    if not os.path.exists(save_path):

        terminal_locations = load_pkl(db.var_path("terminal_locations",neuron_id))
        terminal_counts_in_BAs={"None":0}

        for terminal in terminal_locations:
            if terminal is None:
                terminal_counts_in_BAs["None"] = terminal_counts_in_BAs["None"] + 1
            else:
                if not terminal[-1][1] in terminal_counts_in_BAs.keys():
                    terminal_counts_in_BAs[terminal[-1][1]] = 1
                else:
                    terminal_counts_in_BAs[terminal[-1][1]] = terminal_counts_in_BAs[terminal[-1][1]] + 1

        save_pkl(terminal_counts_in_BAs,save_path,show=True)
    else:
        print("existed")

def main_terminal_counts_in_latest_BAs():
    p = Pool(12)
    for neuron_id in nt.All_neuron_ids:
        p.apply_async(add_terminal_counts_in_latest_BAs,(neuron_id,)) # 一定要加一个逗号
    p.close()
    p.join()

def add_terminals_contralateral2soma(neuron_id):

    save_dir = os.path.join(root_db_path,"terminals_contralateral2soma")
    if not os.path.exists(save_dir):
        os.mkdir(save_dir)
    save_path = os.path.join(save_dir,"%s.pkl"%neuron_id)
    if not os.path.exists(save_path):
        soma_z = load_pkl(db.var_path("soma_coord",neuron_id))[4]
        terminals = load_pkl(db.var_path("terminal_coords",neuron_id))
        terminals_contralateral2soma=[]
        for terminal in terminals:
            terminal_z = terminal[4]
            if (5695-soma_z)*(5695-terminal_z)<0:
                terminals_contralateral2soma.append("ipsi")
            else:
                terminals_contralateral2soma.append("contra")
        save_pkl(terminals_contralateral2soma,save_path,show=True)
    else:
        print("existed")

def main_terminals_contralateral2soma():
    p = Pool(12)
    for neuron_id in nt.All_neuron_ids:
        p.apply_async(add_terminals_contralateral2soma,(neuron_id,)) # 一定要加一个逗号
    p.close()
    p.join()

def _contra_ipsi(soma_z,terminal_z):
    if (5695-soma_z)*(5695-terminal_z)<0:
        return "contra"
    else:
        return "ipsi"

def add_terminal_counts_in_IpsiContra_latest_BAs(neuron_id):

    save_dir = os.path.join(root_db_path,"terminal_counts_in_IpsiContra_latest_BAs1")
    if not os.path.exists(save_dir):
        os.mkdir(save_dir)
    save_path = os.path.join(save_dir,"%s.pkl"%neuron_id)
    if not os.path.exists(save_path):

        soma_z = load_pkl(db.var_path("soma_coord",neuron_id))[4]
        terminal_locations = load_pkl(db.var_path("terminal_locations",neuron_id))
        terminal_coords = load_pkl(db.var_path("terminal_coords",neuron_id))

        terminal_counts_in_BAs={"None":{"ipsi":0,"contra":0}}  # [ipsi,contra]

        for terminal, terminal_coord in zip(terminal_locations,terminal_coords):
            if terminal is None:
                terminal_counts_in_BAs["None"][_contra_ipsi(soma_z,terminal_coord[4])] +=1
            else:
                if not terminal[-1][1] in terminal_counts_in_BAs.keys():
                    terminal_counts_in_BAs[terminal[-1][1]] = {"ipsi":0,"contra":0}
                    terminal_counts_in_BAs[terminal[-1][1]][_contra_ipsi(soma_z,terminal_coord[4])] +=1
                else:
                    terminal_counts_in_BAs[terminal[-1][1]][_contra_ipsi(soma_z,terminal_coord[4])] +=1

        save_pkl(terminal_counts_in_BAs,save_path,show=True)
    else:
        print("existed")

def main_terminal_counts_in_IpsiContra_latest_BAs():
    p = Pool(12)
    for neuron_id in nt.All_neuron_ids:
        p.apply_async(add_terminal_counts_in_IpsiContra_latest_BAs,(neuron_id,)) # 一定要加一个逗号
    p.close()
    p.join()


if __name__ == '__main__':
    # for neuron_id in nt.HIP_neurons:
    #     print(neuron_id)
    #     add_terminals_contralateral2soma(neuron_id)
    main_terminal_counts_in_latest_BAs()
    main_terminals_contralateral2soma()
    main_terminal_counts_in_IpsiContra_latest_BAs()