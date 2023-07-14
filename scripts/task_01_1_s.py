import os,sys,re

root_path = os.path.abspath("../")
root_db_path = os.path.join(root_path, "data_base")
root_core_path = os.path.join(root_path, "scripts")
sys.path.append(root_core_path)
root_var_path = os.path.join(root_path,"results","Vars")
root_dp_path = os.path.join(root_path,"results","downstream_pattern")

from swc import *
from unit import unit
from Ntype import neuron_type
from database import database
db = database()
nt = neuron_type()

# ba = BA()
# downstreams = ba.downstream()
# ba.annotation()
from multiprocessing import Pool


def add_s(neuron_id):
    save_dir = os.path.join(root_db_path,"s")
    if not os.path.exists(save_dir):
        os.mkdir(save_dir)
    save_path = os.path.join(save_dir,"%s.pkl"%neuron_id)
    if not os.path.exists(save_path):
        s=Swc()
        u=unit(neuron_id)
        s.loadswc(u.swc_file())
        save_pkl(s,save_path,show=True)
    else:
        print("existed")


def main():
    p = Pool(12)
    for neuron_id in nt.All_neuron_ids:
        p.apply_async(add_s, (neuron_id,))
    # for neuron_id in nt.HIP_neurons:
    #     p.apply_async(add_s,(neuron_id,)) # 一定要加一个逗号
    p.close()
    p.join()

# def main1():
#     for neuron_id in nt.All_neuron_ids:
#         add_s(neuron_id)

if __name__ == '__main__':
    main()
