import os,sys,re

sys.path.append(r"../")
root_path = r"../"
root_db_path = os.path.join(root_path, "data_base")
root_core_path = os.path.join(root_path, "scripts")
root_var_path = os.path.join(root_path,"results","Vars")
root_dp_path = os.path.join(root_path,"results","downstream_pattern")

import numpy as np
import pandas as pd
from swc import *
from unit import unit
from brain_area import BrainArea as BA
ba = BA()

from Ntype import neuron_type
from database import database
db = database()
nt = neuron_type()


from multiprocessing import Pool


def add_CableLength_IpsiContra_df_in_latest_BAs(neuron_id,ba):

    save_dir = os.path.join(root_db_path,"CableLength_IpsiContra_df_in_latest_BAs")
    if not os.path.exists(save_dir):
        os.mkdir(save_dir)
    save_path = os.path.join(save_dir,"%s.pkl"%neuron_id)
    if not os.path.exists(save_path):
        soma_coord = load_pkl(db.var_path("soma_coord",neuron_id))
        s = load_pkl(db.var_path("s",neuron_id))
        data = s.data
        locations = ["ipsi" if (i[4]-s.mid_z)*(soma_coord[4]-s.mid_z)>0 else "contra" for i in data] # distinguish left or right
        PointPixelValues = load_pkl(db.var_path("PointPixelValues",neuron_id))
        PointPixelDistances = load_pkl(db.var_path("PointPixelDistances",neuron_id))
        
        cable_lenth = pd.DataFrame({
            "locations":locations,
            "Pixel_Value":PointPixelValues,
            "cable_Elu_D":PointPixelDistances
        })        
        sum_cable_lenth = cable_lenth.groupby(["Pixel_Value","locations"]).sum() # 计算这个神经元在每个脑区（每个pixel_value）的cable_length

        brain_area = []
        for pv in sum_cable_lenth.reset_index()["Pixel_Value"]:
            try:
                brain_area.append(ba.search_brain_area(pv)[-1][1])
            except:
                brain_area.append("None")
        sum_cable_lenth["Brain_Area"] = brain_area
        df = sum_cable_lenth.reset_index(["Pixel_Value","locations"])

        save_pkl(df,save_path,show=True)
    else:
        print("existed")

def main_CableLength_IpsiContra_df_in_latest_BAs():
    p = Pool(12)
    for neuron_id in nt.All_neuron_ids:
        p.apply_async(add_CableLength_IpsiContra_df_in_latest_BAs,(neuron_id,ba,)) # 一定要加一个逗号
    p.close()
    p.join()


def add_AxonCableLength_IpsiContra_df_in_latest_BAs(neuron_id,ba):
    save_dir = os.path.join(root_db_path,"AxonCableLength_IpsiContra_df_in_latest_BAs")
    if not os.path.exists(save_dir):
        os.mkdir(save_dir)
    save_path = os.path.join(save_dir,"%s.pkl"%neuron_id)
    if not os.path.exists(save_path):
        s = load_pkl(db.var_path("s",neuron_id))
        data=s.data
        soma_coord = load_pkl(db.var_path("soma_coord",neuron_id))
        labels = [i[1] for i in data] # distinguish axon and dendrite
        locations = ["ipsi" if (i[4]-s.mid_z)*(soma_coord[4]-s.mid_z)>0 else "contra" for i in data] # distinguish left or right
        PointPixelValues = load_pkl(db.var_path("PointPixelValues",neuron_id))
        PointPixelDistances = load_pkl(db.var_path("PointPixelDistances",neuron_id))
        
        cable_lenth = pd.DataFrame({
            "labels":labels,
            "locations":locations,
            "Pixel_Value":PointPixelValues,
            "cable_Elu_D":PointPixelDistances
        })

        sum_cable_lenth = cable_lenth[cable_lenth["labels"]!=3].groupby(["Pixel_Value","locations"]).sum() # 计算这个神经元在每个脑区（每个pixel_value）的cable_length
        
        brain_area = []
        for pv in sum_cable_lenth.reset_index()["Pixel_Value"]:
            try:
                brain_area.append(ba.search_brain_area(pv)[-1][1])
            except:
                brain_area.append("None")
        sum_cable_lenth["Brain_Area"] = brain_area
        df = sum_cable_lenth.reset_index(["Pixel_Value","locations"])


        save_pkl(df,save_path,show=True)
    else:
        print("existed")

def main_AxonCableLength_IpsiContra_df_in_latest_BAs():
    p = Pool(12)
    for neuron_id in nt.All_neuron_ids:
        p.apply_async(add_AxonCableLength_IpsiContra_df_in_latest_BAs,(neuron_id,ba,)) # 一定要加一个逗号
    p.close()
    p.join()


def add_concat_df_allBAs(neuron_id,ba):

    save_dir = os.path.join(root_db_path,"concate_df_allBAs")
    if not os.path.exists(save_dir):
        os.mkdir(save_dir)
    save_path = os.path.join(save_dir,"%s.pkl"%neuron_id)
    if not os.path.exists(save_path):
        all_lists_flatten =  ba.all_lists_flatten # 包含None
        #construct empty dataframe with [Terminal_nums,cable_length]*all_lists_flatten
        concate_df = pd.DataFrame([[0.0,0.0]]*len(all_lists_flatten),index=all_lists_flatten,columns=["Terminal_nums","cable_length"]).T
        #fill the Terminal_nums row
        terminal_locations = load_pkl(db.var_path("terminal_locations",neuron_id))
        for terminal in terminal_locations:
            if not terminal is None:
                # brain areas of different hierachy all add 1
                for area in [i[1] for i in terminal]:
                    concate_df[area]["Terminal_nums"]+=1
            else:
                concate_df["None"]["Terminal_nums"]+=1        

        df = load_pkl(db.var_path("CableLength_IpsiContra_df_in_latest_BAs",neuron_id)).groupby("Brain_Area").sum().reset_index()
        for area in df["Brain_Area"]:
            cable_length = df[df["Brain_Area"]==area]["cable_Elu_D"].values[0]
            if not area == "None":
                hierachical_areas = [i[1] for i in ba.search_brain_area(area)]
                #brain areas of different hierachy all add the cable_Elu_D
                for area2 in hierachical_areas:

                    concate_df[area2]["cable_length"] +=cable_length
            else:
                concate_df["None"]["cable_length"] +=cable_length

        save_pkl(concate_df,save_path,show=True)
    else:
        print("existed")

def main_concat_df_allBAs():
    p = Pool(12)
    for neuron_id in nt.All_neuron_ids:
        p.apply_async(add_concat_df_allBAs,(neuron_id,ba,)) # 一定要加一个逗号
    p.close()
    p.join()

def add_axon_concat_df_allBAs(neuron_id,ba):
    save_dir = os.path.join(root_db_path,"axon_concate_df_allBAs")
    if not os.path.exists(save_dir):
        os.mkdir(save_dir)
    save_path = os.path.join(save_dir,"%s.pkl"%neuron_id)
    if not os.path.exists(save_path):

        all_lists_flatten =  ba.all_lists_flatten # 包含None
        #construct empty dataframe with [Terminal_nums,cable_length]*all_lists_flatten
        concate_df = pd.DataFrame([[0.0,0.0]]*len(all_lists_flatten),
                                  index=all_lists_flatten,
                                  columns=["Terminal_nums","cable_length"]).T
        
        #fill the Terminal_nums row
        terminal_coords = load_pkl(db.var_path("terminal_coords",neuron_id))
        labels = [i[1] for i in terminal_coords]
        terminal_locations = load_pkl(db.var_path("terminal_locations",neuron_id))
        for terminal,label in zip(terminal_locations,labels): 
            if not label == 3:
                if not terminal is None:
                    # brain areas of different hierachy all add 1
                    for area in [i[1] for i in terminal]:
                        concate_df[area]["Terminal_nums"]+=1
                else:
                    concate_df["None"]["Terminal_nums"]+=1

        #fill the cable_length row
        df = load_pkl(db.var_path("AxonCableLength_IpsiContra_df_in_latest_BAs",neuron_id)).groupby("Brain_Area").sum().reset_index() # concatenate ipsi and contra arbors and sum
        for area in df["Brain_Area"]:
            cable_length = df[df["Brain_Area"]==area]["cable_Elu_D"].values[0]
            if not area == "None":
                hierachical_areas = [i[1] for i in ba.search_brain_area(area)]
                #brain areas of different hierachy all add the cable_Elu_D
                for area2 in hierachical_areas:

                    concate_df[area2]["cable_length"] +=cable_length
            else:
                concate_df["None"]["cable_length"] +=cable_length

        save_pkl(concate_df,save_path,show=True)
    else:
        print("existed")

def main_axon_concat_df_allBAs():
    p = Pool(12)
    for neuron_id in nt.All_neuron_ids:
        p.apply_async(add_axon_concat_df_allBAs,(neuron_id,ba,)) # 一定要加一个逗号
    p.close()
    p.join()

def add_axon_concat_df_IpsiContra_allBAs(neuron_id,ba):
    save_dir = os.path.join(root_db_path,"axon_concate_df_IpsiContra_allBAs")
    if not os.path.exists(save_dir):
        os.mkdir(save_dir)
    save_path = os.path.join(save_dir,"%s.pkl"%neuron_id)
    if not os.path.exists(save_path):

        all_lists_flatten =  ba.all_lists_flatten # 包含None
        #construct empty dataframe with [Terminal_nums,cable_length]*all_lists_flatten
        concate_df = pd.DataFrame([[0.0,0.0,0.0,0.0]]*len(all_lists_flatten),index=all_lists_flatten,columns=["ipsi_Terminal_nums","ipsi_cable_length","contra_Terminal_nums","contra_cable_length"]).T
        #fill the Terminal_nums row
        soma_coord=load_pkl(db.var_path("soma_coord",neuron_id))
        somaz = soma_coord[4]
        terminal_coords = load_pkl(db.var_path("terminal_coords",neuron_id))
        labels = [i[1] for i in terminal_coords]
        terminalzs = [i[4] for i in terminal_coords]
        terminal_locations = load_pkl(db.var_path("terminal_locations",neuron_id))
        for terminal,label,terminal_z in zip(terminal_locations,labels,terminalzs):
            if not label == 3:
                if not terminal is None:
                    # brain areas of different hierachy all add 1
                    for area in [i[1] for i in terminal]:
                        if (somaz-5695)*(terminal_z-5695)>=0:
                            concate_df[area]["ipsi_Terminal_nums"]+=1
                        else:
                            concate_df[area]["contra_Terminal_nums"]+=1
                else:
                    if (somaz-5695)*(terminal_z-5695)>=0:
                        concate_df["None"]["ipsi_Terminal_nums"]+=1
                    else:
                        concate_df['None']["contra_Terminal_nums"]+=1

        #fill the cable_length row
        df = load_pkl(db.var_path("AxonCableLength_IpsiContra_df_in_latest_BAs",neuron_id)).groupby(["locations","Brain_Area"]).sum().reset_index()

        for location, area in zip(df["locations"],df["Brain_Area"]):
            cable_length = df[(df["locations"]==location) & (df["Brain_Area"]==area)]["cable_Elu_D"].values[0]
            if not area == "None":
                hierachical_areas = [i[1] for i in ba.search_brain_area(area)]
                for area2 in hierachical_areas:
                    if location == "contra":
                        concate_df[area2]["contra_cable_length"] +=cable_length
                    else:
                        concate_df[area2]["ipsi_cable_length"] +=cable_length
            else:
                if location == "contra":
                    concate_df["None"]["contra_cable_length"] +=cable_length
                else:
                    concate_df["None"]["ipsi_cable_length"] +=cable_length

        save_pkl(concate_df,save_path,show=True)
    else:
        print("existed")

def main_axon_concat_df_IpsiContra_allBAs():
    p = Pool(12)
    for neuron_id in nt.All_neuron_ids:
        p.apply_async(add_axon_concat_df_IpsiContra_allBAs,(neuron_id,ba,)) # 一定要加一个逗号
    p.close()
    p.join()

if __name__ == '__main__':
    # for neuron_id in nt.HIP_neurons:
    #     print(neuron_id)
    #     add_AxonCableLength_IpsiContra_df_in_latest_BAs(neuron_id,ba)
    main_CableLength_IpsiContra_df_in_latest_BAs()
    main_AxonCableLength_IpsiContra_df_in_latest_BAs()
    main_concat_df_allBAs()
    main_axon_concat_df_allBAs()
    main_axon_concat_df_IpsiContra_allBAs()