import os,sys,csv,re,pickle,glob
import pandas as pd
import numpy as np
from unit import unit
from swc import load_pkl,save_pkl
from info import *
from tqdm import tqdm
from database import database
db = database()

def projection_pattern_in_balist(neuron_ids
                                ,Downstream_dicts
                                ,overall_somata_axon_path = r"../results/Vars/CA1_1392_axon_concate_df_overview.pkl"):
    """
    这个函数之前在 task_04_3中，后来复制到这里来了。
    根据给定的neuron_ids，和Downstream_dicts生成对应的 neuron_ids x ds_areas 的terminal_num_df,cable_length_df dataframe
    Arguments:
        neuron_ids:
        Downstream_dicts: balists_overall,sub1
        overall_somata_axon_path:
    Return:
    """
    overall = load_pkl(overall_somata_axon_path)

    soma_ids = overall["soma_id"]
    axon_concate_dfs = overall["axon_concate_dfs"]

    terminal_nums=[]
    cable_lengths=[]
    for soma_id,axon_concate_df in tqdm(zip(soma_ids,axon_concate_dfs)):  
        if soma_id in neuron_ids: 
            terminal_num = axon_concate_df.xs("Terminal_nums")
            terminal_num.name=soma_id
            terminal_nums.append(terminal_num)
            cable_length = axon_concate_df.xs("cable_length")
            cable_length.name=soma_id
            cable_lengths.append(cable_length)
        else:
            pass
    terminal_num = pd.concat(terminal_nums,axis=1).T
    cable_length = pd.concat(cable_lengths,axis=1).T

    ## index the brain area in Downstream_dicts
    terminal_num_temps=[]
    cable_length_temps=[]
    for key,value in Downstream_dicts.items():
        if len(value) > 1:
            terminal_num_temp = terminal_num[value].sum(axis=1) # the number of brain area in value might > 1
            cable_length_temp = cable_length[value].sum(axis=1)
            terminal_num_temp.name = key
            cable_length_temp.name = key
        else:
            terminal_num_temp = terminal_num[value]
            cable_length_temp = cable_length[value]
            terminal_num_temp.columns = [key]
            cable_length_temp.columns = [key]
        terminal_num_temps.append(terminal_num_temp)
        cable_length_temps.append(cable_length_temp)
    terminal_num_df = pd.concat(terminal_num_temps,axis=1,names=Downstream_dicts.keys())
    cable_length_df = pd.concat(cable_length_temps,axis=1)
    # neuron_ids as rows, brain area lists as columns
    # neuron_ids x brain_area_list
    return terminal_num_df,cable_length_df

class neuron_type():
    print("filename: %s"%__file__)
    currentpath = os.path.abspath(__file__)
    print("currentpath: ",currentpath)
    rootpath = currentpath.split("scripts")[0]
    print("rootpath: ",rootpath)

    def __init__(self):
        self.cache_path = os.path.join(self.rootpath,"cache")

    @property
    def All_neuron_ids(self):
        neuron_ids = []
        for neuron in os.listdir(db.root_rawdata_path):
            neuron_id = re.findall("(.*).swc", neuron)
            if len(neuron_id) > 0:
                neuron_ids.append(neuron_id[0])
        return neuron_ids

    @property
    def HIP_neuron_ids(self):
        neuron_ids=[]
        for area in ["DG","CA1","CA2","CA3","SUB","SUBr"]:
            neuron_ids += self.combined_neuron_ids_class[area]
        return neuron_ids

    @property
    def HIP_neurons(self):
        neuron_ids=[]
        for area in ["DG","CA1","CA2","CA3","SUB","SUBr"]:
            neuron_ids += self.combined_neuron_ids_class[area]
        return neuron_ids
    @property
    def CA1_neurons(self):
        return self.combined_neuron_ids_class["CA1"]

    @property
    def CA2_neurons(self):
        return self.combined_neuron_ids_class["CA2"]
    
    @property
    def CA3_neurons(self):
        return self.combined_neuron_ids_class["CA3"]

    @property
    def DG_neurons(self):
        return self.combined_neuron_ids_class["DG"]
    @property
    def SUB_neurons(self):
        return self.combined_neuron_ids_class["SUB"]

    @property
    def SUBr_neurons(self):
        return self.combined_neuron_ids_class["SUBr"]




    def index_neuron_ids_a2_somalocation(self,target_ba,name,neuron_ids=None,new=False):
        """
        从single_cell_projectome 中的三视图的名字中解析而来，但是仅仅只是index了
        get a list of neuron_ids in which the soma is located at target_ba
        Arguments:
            target_ba, which should be one of or a list of the "acronym"s
            name
            neuron_ids, default to be all the neuron_ids
        Returns:
            a list of pklfiles in which the soma location is at target brain area (target_ba)
        """
        # print("index_neuron_ids_according_somalocation")
        if not new:
            cache_file_name = "index_neuron_ids_according_somalocation_%s.pkl"%name
        else:
            cache_file_name = "index_new_added_neuron_ids_according_somalocation_%s.pkl"%name

        cache_file_path = os.path.join(self.cache_path,cache_file_name)
        
        if not new:
            neuron_ids = unit.all_neuron_ids if neuron_ids is None else neuron_ids
        else:
            neuron_ids=[]
            for file in unit.new_pklfiles:
                neuron_id = re.findall(r"(\d+_\d+).pkl",file)[0]
                neuron_ids.append(neuron_id)

        if not os.path.exists(cache_file_path):
            specified_neuron_ids=[]
            # 索引所有的 pngs
            view_files = glob.glob(os.path.join(unit.rootpath,"files","single_cell_projectome","3_views_all","*.png"))

            pbar = tqdm(neuron_ids)
            for neuron_id in pbar:
                pbar.set_description("Indexing: %s"%target_ba)
                view_file = [i for i in view_files if neuron_id in i]
                if len(view_file) == 1:
                    soma_location = re.findall(r"%s_(.*).png"%neuron_id,view_file[0])[0]
                else:
                    print("wrong neuron: %s"%neuron_id)
                    continue

                if not soma_location == "None":
                    # print(soma_location)
                    try:
                        soma = [i[1] for i in unit.ba.search_brain_area(soma_location)]
                    except:
                        # in case soma area has strings like "2/3"
                        soma_location = soma_location.replace("-","/")
                        soma = [i[1] for i in unit.ba.search_brain_area(soma_location)]
                    if isinstance(target_ba,str):
                        if target_ba in soma:
                            specified_neuron_ids.append(file)
                    if isinstance(target_ba,list):
                        if any([True if i in soma else False for i in target_ba]):
                            specified_neuron_ids.append(neuron_id)
                    else:
                        pass
                else:
                    pass
            save_pkl(specified_neuron_ids,cache_file_path,show=False)
        else:
            specified_neuron_ids = load_pkl(cache_file_path)

        return specified_neuron_ids

    def index_neuron_ids_a2_cl_tn(self,areas,neuron_ids=None,balists=balists_overall,cable_length=100,terminal_num=1):
        """
        areas: a list of brain area that existed in allen brain atlas
        neuron_ids: default self.HIP_neuron_ids, as well as any pool of neuron_ids, for example, ventral CA1 neuron_ids
        index neuron_ids according to cable length and terminal number
        
        """
        neuron_ids = self.HIP_neuron_ids if neuron_ids is None else neuron_ids
        overall_axon_concate_df_overview_path = r"../../../results/Vars/overall_10471_axon_concate_df_overview.pkl"
        terminal_num_df,cable_length_df = projection_pattern_in_balist(
            neuron_ids=neuron_ids,
            Downstream_dicts=balists,
            overall_somata_axon_path=overall_axon_concate_df_overview_path)
        try:
            judge = (terminal_num_df[areas]>terminal_num)&(cable_length_df[areas]>cable_length)
        except:
            print("%s is not in balists"%areas)
            return None
        return list(cable_length_df[judge].index)


if __name__ == '__main__':
    nt = neuron_type()
    # nt.HIP_neuron_ids
    # specified_neuron_ids = nt.index_neuron_ids_a2_cl_tn(areas="PFC")
    print(nt.All_neuron_ids)
    # print(__file__)
    # print(sys.argv[0])
    # pass
