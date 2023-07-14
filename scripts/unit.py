
import os,sys,glob,pickle,csv,re,platform
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from functools import reduce
from visualization import *
from swc import *
from brain_area import BrainArea as BA
from database import database
from tqdm import tqdm
from mergearea import *


db = database()


class unit():
    print("filename: %s" % __file__)
    currentpath = os.path.abspath(__file__)
    print("currentpath: ", currentpath)
    rootpath = r"../scripts "
    print("rootpath: ", rootpath)

    ba = BA()
    mid_z = 5695
    def __init__(self,neuron_id):
        self._neuron_id = neuron_id
    """
    创建实例时的格式为u = unit(xxx_xxxx),括号内为神经元编号，即swc文件的一部分文件名
    """

    def load(self,filename):
        self.filename = filename
        self.result = load_pkl(self.filename)
        # with open(self.filename,"rb") as f:
        #     self.result = pickle.load(f)
        """
        获得两个属性self.filename和self.result，self.filename为pkl文件名，self.result为其中的数据
        """

    @property
    def neuron_id(self):
        return  self._neuron_id
    """
    定义一个属性neuron_id，返回神经元ID
    """


    @property
    def soma_end_ba(self):
        soma_hierarchical_bas = self.soma_hierarchical_bas()
        if not soma_hierarchical_bas is None:
            return soma_hierarchical_bas[-1]
        else:
            return None
    """
    定义一个属性soma_end_ba，
    """
    @property
    def terminal_bas(self):
        """
        return unique terminal end brain areas
        """
        return list(set([i[-1][1] if not i is None else None for i in self.result["terminallocations"]]))

    @property
    def axis_path(self):
        axis = {'CA1':r'../data_base/axis/axis100/CA1_UID382.right.axis.csv',
                'SUB':r'../data_base/axis/axis100/SUB_UID502.right.axis.csv',
                'CA2':r'../data_base/axis/axis100/CA2_UID423.right.axis.csv',
                'CA3':r'../data_base/axis/axis100/CA3_UID463.right.axis.csv',
                'DG':r'../data_base/axis/axis100/DG_UID726.right.axis.csv',
                'HIP':r'../data_base/axis/axis100/HIP_UID1080.right.axis.csv',
                'ProS':r'../data_base/axis/axis100/ProS_UID484682470.right.axis'
                }
        return axis

    @property
    def subregion_axis(self):
        dct = {'CA1': ['dCA1', 'iCA1', 'vCA1d', 'vCA1v'],
               'SUB': ['dSUB', 'vSUB']
               }
        return dct

    def swc_file(self):
        """
        index the swc_file
        """
        mouse = re.findall(r"(\d+)_\d+", self.neuron_id)[0]
        neuron = re.findall(r"\d+_(\d+)",self.neuron_id)[0]
        # re.findall()返回一个列表
        for file in Swc.swc_files:
            if mouse in file and neuron+".swc" in file: # this part is important
                return file
            else:
                pass
        return None
    # 将传入的神经元ID在所有swc文件(Swc.swc_files)中比对是否存在该神经元swc数据，若存在返回其swc文件



    def swc_data(self):
        """
        organize the file as pandas.Dataframe as the input of navis.NeuronList
        """
        # if not remove_label is None:
        #     for branch in self.result["branches"]:
        #         remove_ids = []
        #         labels = [i[1] for i in branch]
        #         if remove_label in labels:
        #             ids = [i[0] for i in branch]
        #             remove_ids+=ids
        # else:
        #     remove_ids=[]

        s = load_pkl(db.var_path("s",self.neuron_id))
        data = s.data
        df = pd.DataFrame(data).iloc[:,0:7]
        df.columns=["node_id","label","x","y","z","radius","parent_id"]
        # df = df[~df["node_id"].isin(remove_ids)]
        # df = df[df["label"]!=remove_label]
        return df

    def location(self):
        return load_pkl(db.var_path("SomaIpsiContra",self.neuron_id))

    def is_in_area(self,area):
        soma_hierarchical_bas = self.soma_hierarchical_bas()
        if not soma_hierarchical_bas is None:
            if (pd.Series([i[1] for i in soma_hierarchical_bas if not i is None])==area).any():
                return 1
            else:
                return 0
        else:
            return 0

    def soma_xyz(self,):
        soma_coord = load_pkl(db.var_path("soma_coord",self.neuron_id))
        if len(soma_coord)>6:
            return soma_coord[2:5]
        if len(soma_coord)==3:
            return soma_coord

    def terminal_xyzs(self,remove_label=None) :
        terminal_coords = load_pkl(db.var_path("terminal_coords",self.neuron_id))
        if  remove_label is None:
            return [i[2:5] for i in terminal_coords]
        else:
            terminals = []
            for i in terminal_coords:
                if i[1] == remove_label:
                    pass
                else:
                    terminals.append(i[2:5])
            return terminals

    def branchpoints_xyzs(self,remove_label=None):
        branch_points = load_pkl(db.var_path("branch_points",self.neuron_id))
        if remove_label is None:
            return [i[2:5] for i in branch_points]
        else:
            branchpoints=[]
            for i in branch_points:
                if i[1] == remove_label:
                    pass
                else:
                    branchpoints.append(i[2:5])
            return branchpoints

    def arbors(self,remove_label=None,keep_label = None):
        if (not remove_label is None) and (not keep_label is None):
            print("remove_label and keep_label can not both have values")
            return None
        branches = load_pkl(db.var_path("branches",self.neuron_id))
        if remove_label is None and keep_label is None:
            return branches
        else:
            ars =[]
            rm_ars=[]
            for arbor in branches:
                labels = [i[1] for i in arbor]
                if remove_label in labels:
                    rm_ars.append(arbor)
                else:

                    ars.append(arbor)
            if not remove_label is None:
                return ars
            if not keep_label is None:
                return rm_ars


    def all_points_xyzs(self):
        s = load_pkl(db.var_path("s",self.neuron_id))
        data = s.data
        return [i[2:5] for i in data]

    def terminal_nums(self):
        terminal_coords = load_pkl(db.var_path("terminal_coords",self.neuron_id))
        return len(terminal_coords)

    def axon_terminal_nums(self):
        terminal_coords = load_pkl(db.var_path("terminal_coords",self.neuron_id))
        return len([i for i in terminal_coords if i[1]!=3])

    def axon_terminalnum_in(self,allen_areas):
        axon_concate_df = load_pkl(db.var_path("axon_concate_df_allBAs",self.neuron_id))
        Terminal_nums=0
        for a in allen_areas:
            Terminal_nums+= axon_concate_df[a]["Terminal_nums"]
        return Terminal_nums

    def axon_cable_length_in(self,allen_areas):
        axon_concate_df = load_pkl(db.var_path("axon_concate_df_allBAs",self.neuron_id))
        cable_length=0
        for a in allen_areas:
            cable_length+= axon_concate_df[a]["cable_length"]
        return cable_length


    def soma_hierarchical_bas(self):
        somalocation=load_pkl(db.var_path("somalocation",self.neuron_id))
        if not somalocation is None:
            return [i[1] for i in somalocation]
        else:
            return None

    def terminal_hierarchical_bas(self):
        terminal_locations = load_pkl(db.var_path("terminal_locations",self.neuron_id))
        terminallocations = []
        for terminal in terminal_locations:
            if not terminal is None:
                terminallocations.append([i[1] for i in terminal])
            else:
                terminallocations.append(None)
        return terminallocations

    def generate_mergeArea_terminal(self,dct = inf.balists_overall2):
        """
        merge brain areas according to info.py, return a dataframe,
        columns are the name of brain area, index is neuron id
        require pkl of terminal_counts_in_latest_BAs
        """
        terminal_dir = r'../data_base/terminal_counts_in_latest_BAs'
        data_path = os.path.join(terminal_dir, '%s.pkl' % self.neuron_id)
        data = load_pkl(data_path)
        data = pd.DataFrame(data, index=[self.neuron_id])
        col_name = []
        for i in data:
            a = merge_area(i,dct=dct)
            if a == None:
                col_name.append(i)
            else:
                col_name.append(a)
        if 'None' in col_name:
            data.drop('None', axis=1, inplace=True)
            col_name.remove('None')
        data.columns = col_name
        data = data.T
        data[''] = col_name
        data = data.groupby('').sum()
        data = data.T
        return data

    def generate_mergeArea_cable(self,dct = inf.balists_overall2):
        """
        merge brain areas according to info.py, return a dataframe,
        columns are the name of brain area, index is neuron id
        require pkl of CableLength_IpsiContra_df_in_latest_BAs
        """
        terminal_dir = r'../data_base/CableLength_IpsiContra_df_in_latest_BAs'
        data_path = os.path.join(terminal_dir, '%s.pkl' % self.neuron_id)
        data = load_pkl(data_path)
        data.drop(['Pixel_Value', 'locations'], axis=1, inplace=True)
        col_name = []
        for i in data['Brain_Area']:
            a = merge_area(i,dct = dct)
            if a == None:
                col_name.append(i)
            else:
                col_name.append(a)
        data[''] = col_name
        data = data.groupby('').sum()
        data = data.T
        for i in data:
            if i == 'None':
                data.drop('None', axis=1, inplace=True)
                break
        data.index = [self.neuron_id]
        return data

    def save_data(self, data, axis, type=''):
        '''
        save pkl in a 'type_in_axis' form
        '''
        save_dir = os.path.join(r'../data_base', ''.join((type,'_in_', axis)))
        if not os.path.exists(save_dir):
            os.mkdir(save_dir)
            save_path = os.path.join(save_dir, '%s.pkl' % self.neuron_id)
            save_pkl(data, save_path)
            print(' '.join((type, 'in', axis, 'has been saved')))
        else:
            save_path = os.path.join(save_dir, '%s.pkl' % self.neuron_id)
            save_pkl(data, save_path)
            print(' '.join((type, 'in', axis, 'has been saved')))

    def get_cable_axis(self,axis,save=False):
        """
        get cable length according to the axis, return a dataframe:
        columns are the name of subregion of target area, index is the neuron id
        if save is True, the data returned will be saved to pkl for further process
        """
        file_path = self.axis_path[axis]
        axis_data = pd.read_csv(file_path)
        data1 = self.get_axon_cable_length_along_axis(axis_data, axis)
        if data1 is None:
            print(' '.join(('%s has no axons in'%self.neuron_id, axis)))
            return None

        if data1 is not None:
            data1.insert(loc=len(data1.columns), column='count', value=1)
            data1.drop(columns='IpsiContra', inplace=True)
            data1 = data1.groupby('axis_indexes').sum()
            data1.drop(columns='count', inplace=True)
            data1 = data1.T

            if axis == 'SUB':
                vSUB = []
                dSUB = []
                iSUB = []
                for i in data1:
                    if -1 < i < 28:
                        vSUB.append(i)
                    if 27 < i < 50:
                        iSUB.append(i)
                    if 49 < i < 102:
                        dSUB.append(i)
                cable_dct = {}
                if vSUB != []:
                    cable_dct['vSUB'] = data1[vSUB].agg('sum', axis='columns')['cable_length']
                if dSUB != []:
                    cable_dct['dSUB'] = data1[dSUB].agg('sum', axis='columns')['cable_length']
                if iSUB != []:
                    cable_dct['iSUB'] = data1[iSUB].agg('sum', axis='columns')['cable_length']

                cable_data = pd.DataFrame(cable_dct, index=[self.neuron_id])
                if save:
                    self.save_data(data=cable_data, axis=axis, type='cableLength')
                else:
                    return cable_data

            if axis == 'CA1':
                dCA1 = []
                iCA1 = []
                vCA1v = []
                vCA1d = []
                for i in data1:
                    if -1 < i < 35:
                        vCA1v.append(i)
                    if 34 < i < 55:
                        vCA1d.append(i)
                    if 54 < i < 70:
                        iCA1.append(i)
                    if 69 < i < 102:
                        dCA1.append(i)
                        # data1[dCA1].agg('sum',axis='columns')
                cable_dct = {}
                if dCA1 != []:
                    cable_dct['dCA1'] = data1[dCA1].agg('sum', axis='columns')['cable_length']
                if iCA1 != []:
                    cable_dct['iCA1'] = data1[iCA1].agg('sum', axis='columns')['cable_length']
                if vCA1v != []:
                    cable_dct['vCA1v'] = data1[vCA1v].agg('sum', axis='columns')['cable_length']
                if vCA1d != []:
                    cable_dct['vCA1d'] = data1[vCA1d].agg('sum', axis='columns')['cable_length']

                cable_data = pd.DataFrame(cable_dct, index=[self.neuron_id])
                if save:
                    self.save_data(data=cable_data, axis=axis, type='cableLength')
                else:
                    return cable_data

    def get_terminal_axis(self,axis,save=False):
        '''
        get terminal counts according to the axis, return a dataframe:
        columns are the name of subregion of target area, index is the neuron id
        if save is True, the data returned will be saved to pkl for further process
        '''
        file_path = self.axis_path[axis]
        axis_data = pd.read_csv(file_path)
        data1 = self.get_axon_terminals_index_along_axis(axis_data, axis)
        if data1 is None:
            print(' '.join(('%s has no terminals in'%self.neuron_id, axis)))
            return None
        if data1 is not None:
            data1.insert(loc=len(data1.columns), column='count', value=1)
            data1.drop(columns='IpsiContra', inplace=True)
            data1 = data1.groupby('axis_indexes').sum()
            data1 = data1.T

        if axis == 'SUB':
            vSUB = []
            dSUB = []
            iSUB = []
            for i in data1:
                if -1 < i < 28:
                    vSUB.append(i)
                if 27 < i < 50:
                    iSUB.append(i)
                if 49 < i < 102:
                    dSUB.append(i)
            terminal_dct = {}
            if vSUB != []:
                terminal_dct['vSUB'] = data1[vSUB].agg('sum', axis='columns')['count']
            if dSUB != []:
                terminal_dct['dSUB'] = data1[dSUB].agg('sum', axis='columns')['count']
            if iSUB != []:
                terminal_dct['iSUB'] = data1[iSUB].agg('sum', axis='columns')['count']
            terminal_data = pd.DataFrame(terminal_dct, index=[self.neuron_id])
            if save:
                self.save_data(data=terminal_data, axis=axis, type='terminalCounts')
            else:
                return terminal_data

        if axis == 'CA1':
            dCA1 = []
            iCA1 = []
            vCA1v = []
            vCA1d = []
            for i in data1:
                if -1 < i < 35:
                    vCA1v.append(i)
                if 34 < i < 55:
                    vCA1d.append(i)
                if 54 < i < 70:
                    iCA1.append(i)
                if 69 < i < 102:
                    dCA1.append(i)
            terminal_dct = {}
            if dCA1 != []:
                terminal_dct['dCA1'] = data1[dCA1].agg('sum', axis='columns')['count']
            if iCA1 != []:
                terminal_dct['iCA1'] = data1[iCA1].agg('sum', axis='columns')['count']
            if vCA1v != []:
                terminal_dct['vCA1v'] = data1[vCA1v].agg('sum', axis='columns')['count']
            if vCA1d != []:
                terminal_dct['vCA1d'] = data1[vCA1d].agg('sum', axis='columns')['count']

            terminal_data = pd.DataFrame(terminal_dct, index=[self.neuron_id])
            if save:
                self.save_data(data = terminal_data,axis = axis, type = 'terminalCounts')
            else:
                return terminal_data

    def cable_length_axis(self,axis,dct = inf.balists_overall2):
        '''
        get cable length of all brain area, target area has been divided according to axis
        return a 1×n(n is the number of brain area) dataframe and save in a pkl file
        columns are the name of brain areas, index is the neuron id
        '''
        save_dir = os.path.join(r'../data_base',''.join(('cableLength_',axis,'axis')))
        if not os.path.exists(save_dir):
            os.mkdir(save_dir)
            save_path = os.path.join(save_dir, '%s.pkl' %self.neuron_id)
            concat_list = []
            data1 = self.generate_mergeArea_cable(dct = dct)
            data2 = self.get_cable_axis(axis)
            if data2 is not None:
                data1.drop(columns=axis, inplace=True)
                concat_list.append(data1)
                concat_list.append(data2)
                data = pd.concat(concat_list, axis=1)
                save_pkl(data, save_path)
                print(' '.join(('cable data along', axis, 'axis is saved')))
            else:
                save_pkl(data1, save_path)
                print(' '.join(('data has no cable length in', axis, 'is saved')))
        else:
            save_path = os.path.join(save_dir, '%s.pkl' % self.neuron_id)
            concat_list = []
            data1 = self.generate_mergeArea_cable(dct = dct)
            data2 = self.get_cable_axis(axis)
            if data2 is not None:
                data1.drop(columns=axis, inplace=True)
                concat_list.append(data1)
                concat_list.append(data2)
                data = pd.concat(concat_list, axis=1)
                save_pkl(data, save_path)
                print(' '.join(('cable data along', axis, 'axis is saved')))
            else:
                save_pkl(data1, save_path)
                print(' '.join(('data has no cable length in', axis, 'is saved')))

    def terminal_counts_axis(self,axis,dct = inf.balists_overall2):
        '''
        get terminal counts of all brain area, target area has been divided according to axis
        return a 1×n(n is the number of brain area) dataframe and save in a pkl file
        columns are the name of brain areas, index is the neuron id
        '''
        save_dir = os.path.join(r'../data_base',''.join(('terminalCounts_',axis,'axis')))
        if not os.path.exists(save_dir):
            os.mkdir(save_dir)
            save_path = os.path.join(save_dir, '%s.pkl' % self.neuron_id)
            concat_list = []
            data1 = self.generate_mergeArea_terminal(dct = dct)
            data2 = self.get_terminal_axis(axis)
            if data2 is not None:
                data1.drop(columns=axis, inplace=True)
                concat_list.append(data1)
                concat_list.append(data2)
                data = pd.concat(concat_list, axis=1)
                save_pkl(data, save_path)
                print(' '.join(('terminal data along', axis, 'axis is saved')))
            else:
                save_pkl(data1, save_path)
                print(' '.join(('data has no terminal in', axis, 'is saved')))
        else:
            save_path = os.path.join(save_dir, '%s.pkl' % self.neuron_id)
            concat_list = []
            data1 = self.generate_mergeArea_terminal(dct = dct)
            data2 = self.get_terminal_axis(axis)
            if data2 is not None:
                data1.drop(columns=axis, inplace=True)
                concat_list.append(data1)
                concat_list.append(data2)
                data = pd.concat(concat_list, axis=1)
                save_pkl(data, save_path)
                print(' '.join(('terminal data along', axis, 'axis is saved')))
            else:
                save_pkl(data1, save_path)
                print(' '.join(('data has no terminal in', axis, 'is saved')))

    def add_axis(self,save=False,type='cableLength'):
        """
        choose 'cableLength' or 'terminalCounts' to concat related pkl which contains
        require file named as 'cableLength/terminalCounts_in_CA1/SUB'
        all divided subregions and save it in cableLength/terminalCounts_axis
        """
        del_list = ['CA1','SUB']
        data = self.generate_mergeArea_cable()
        drop_list=[]
        for i in data:
            if i in del_list:
                drop_list.append(i)
        data.drop(columns=drop_list,inplace=True)
        concat_list = [data]

        ca1_path = os.path.join(r'../data_base',''.join((type,'_in_CA1')), '%s.pkl' % self.neuron_id)
        if os.path.exists(ca1_path):
            concat_list.append(load_pkl(ca1_path))
        sub_path = os.path.join(r'../data_base',''.join((type,'_in_SUB')), '%s.pkl' % self.neuron_id)
        if os.path.exists(sub_path):
            concat_list.append(load_pkl(sub_path))

        data = pd.concat(concat_list,axis=1)
        if save:
            save_dir = os.path.join(r'../data_base',''.join((type,'_axis')))
            if not os.path.exists(save_dir):
                os.mkdir(save_dir)
                save_path = os.path.join(save_dir,'%s.pkl'%self.neuron_id)
                save_pkl(data,save_path)
                print('%s has been saved in %s dictionary'%(self.neuron_id,type))
            else:
                save_path = os.path.join(save_dir, '%s.pkl' % self.neuron_id)
                save_pkl(data,save_path)
                print('%s has been saved in %s dictionary'%(self.neuron_id,type))
        else:
            return data


    def plot_terminals_dist(self):
        """
        show terminals in bar grap, positive values  means the terminal are ipsilateral to soma, negetive value means contralateral.
        """

        terminals = load_pkl(db.var_path("terminal_counts_in_IpsiContra_latest_BAs",self.neuron_id))

        terminals_dist = np.array([list(terminals[i].values()) for i in terminals.keys()])

        h1 = plt.bar(terminals.keys(),terminals_dist[:,0])
        plt.axhline(y=0,color="black",lw=1,c="grey")
        h2 = plt.bar(terminals.keys(),terminals_dist[:,1]*-1)
        yticks = plt.yticks()
        new_ytickes = [int(i) if i>=0 else int(-1*i) for i in yticks[0]]
        plt.yticks(ticks=yticks[0],labels=new_ytickes)
        plt.ylabel("Terminal Nums")
        plt.xlabel("Downstream areas")
        plt.legend(handles = [h1,h2],labels=["ipsi","contra"])
        plt.title(self.soma_end_ba+": "+self.neuron_id)
        plt.xticks(rotation=90)
        plt.show()


    def classify_a2_axon_downstream(self,specified_ba_lists
                                        ,terminal_num_thresh=0
                                        ,cable_length_thresh=0
                                        ):
        """
        """
        result = {}
        axon_concate_df = load_pkl(db.var_path("axon_concate_df_allBAs",self.neuron_id))
        for key in specified_ba_lists.keys():
            result[key]={"Terminal_nums":0,"cable_length":0}
            for area in specified_ba_lists[key]:
                try:
                     result[key]["Terminal_nums"] = result[key]["Terminal_nums"] + axon_concate_df[area].xs("Terminal_nums")
                     result[key]["cable_length"] = result[key]["cable_length"] + axon_concate_df[area].xs("cable_length")
                except:
                    print(key,area)

        class_names = []
        for key in result.keys():

            terminal_num = result[key].get("Terminal_nums")
            cable_length = result[key].get("cable_length")


            judge = terminal_num>=terminal_num_thresh  and cable_length>cable_length_thresh #and cable_length>=cable_length_thresh*terminal_num
            if judge:
                class_names.append(key)

        if not len(class_names) == 0:
            class_name = "-".join(sorted(class_names))
        else:
            class_name = "None"

        return result,class_name

    def generate_go_bas(self,root=True,soma_located = True,bas=None):
        """
        return a list of go.Mesh3d objects
        """
        vols=[]
        if root:
            vols.append(generate_go_ba(self.ba.search_brain_area_obj("root")[-1]))
            print("bas: root",end=",")
        if soma_located:
            if not self.soma_end_ba is None:
                vols.append(generate_go_ba(self.ba.search_brain_area_obj(self.soma_end_ba)[-1],c="green"))
                print("%s"%self.soma_end_ba,end=",")
        colors = ["red","yellow","orange","blue","purple"]
        if not bas is None:
            for i,b in enumerate(bas):
                vols.append(generate_go_ba(self.ba.search_brain_area_obj(b)[-1],c=colors[i]))
                print("%s"%b,end=",")
        print("generated volumes.")
        return vols

    def generate_go_soma(self):
        """
        return go.Scatter3D objects with one point
        """
        soma = generate_go_scatters([self.soma_xyz()],size=5,name="soma",color="black")
        print("soma generated scatters")
        return soma

    def generate_go_branchpoints(self,remove_label=None):
        """
        return a go.Scatter3D objects with many points
        """
        branch_points=generate_go_scatters(self.branchpoints_xyzs(remove_label=remove_label),name="branch points",size=2,color="green")
        return branch_points
    def generate_go_terminalpoints(self,remove_label=None):
        """
        return a go.Scatter3D objects with many points
        """
        terminals = generate_go_scatters(self.terminal_xyzs(remove_label=remove_label),size=2,name="terminals",color="red")
        return terminals
    def generate_go_arbors(self,remove_label=None,vector=False):
        """
        return a list of go.Scatter3D.line objects
        """
        arbors=[]
        for arbor in self.arbors(remove_label=remove_label):
            arbors.append(generate_go_lines(arbor,vector=vector))
        return arbors
    def generate_go_axons(self,):
        """
        return a list of go.Scatter3D.line objects
        """
        arbors=[]
        for arbor in self.get_axon_branches():
            arbors.append(generate_go_lines(arbor,c="black",lw=1,name="axon"))
        return arbors
    def generate_go_dendrites(self,):
        dendrites = self.get_dendrite_branches()
        if len(dendrites)>0:
            arbors=[]
            for arbor in self.get_dendrite_branches():
                arbors.append(generate_go_lines(arbor,c="orange",lw=1,name="dendrite"))
            return arbors
        else:
            return None

    def save_plotly_complicate_plot(self,bas=None,save=False
        ,format="html"
        ,savepath=r"\\10.10.47.163\qiushou\Projectome\results\temp"
        ,remove_label=3
        ,show=True
        ,show_dendrite=True
        ,eye_from="front"
        # ,vector=False
        ):
        """
        to check the 3D plot in html
        """
        vols = self.generate_go_bas(bas=bas)
        soma = self.generate_go_soma()

        branch_points = self.generate_go_branchpoints(remove_label=remove_label)
        terminal_points = self.generate_go_terminalpoints(remove_label=remove_label)

        # arbors = self.generate_go_arbors(remove_label=remove_label,vector=vector)
        axons = self.generate_go_axons()
        dendrites = self.generate_go_dendrites()
        layout = generate_go_layout(title=self.neuron_id,eye_from=eye_from)
        if show_dendrite and not dendrites is None:
            fig = go.Figure([*vols,soma,terminal_points,branch_points,*axons,*dendrites],layout)
        else:
            fig = go.Figure([*vols,soma,terminal_points,branch_points,*axons],layout)

        if save:
            if not os.path.exists(savepath):
                os.mkdir(savepath)
            print("saved at directory%s"%savepath)
            if format=="html":
                savename = os.path.join(savepath,self.neuron_id+".html")
                fig.write_html(savename)
            if format == "pdf":
                savename = os.path.join(savepath,self.neuron_id+".pdf")
                fig.write_image(savename)
            if format == "png":
                savename = os.path.join(savepath,self.neuron_id+".png")
                fig.write_image(savename)
            print("fig saved at %s"%savename)
        if show:
            fig.show()

    def plot_terminal_trace_back_axon(self,terminal_traceback_axon,bas=None):
        soma = self.generate_go_soma()
        vols = self.generate_go_bas(bas=bas)
        layout = generate_go_layout(title=self.neuron_id)
        axons=[]
        for arbor in terminal_traceback_axon:
            axons.append(generate_go_lines(arbor))
        fig = go.Figure([*vols,soma,*axons],layout)
        fig.show()



    def _get_pointindex_along_axis(self,x,y,z,axis):
        # axis = pd.read_csv(axis)
        if not axis is None:
            if z < self.mid_z:
                z = 2*self.mid_z-z
            axis_Elu_D = axis.apply(lambda p: np.sqrt((p[0]-x)**2+(p[1]-y)**2+(p[2]-z)**2),axis=1)
            data = axis_Elu_D.sort_values(axis=0)[:2]
            if data.index[0] > data.index[1]:
                return data.index[1]
            else:
                return data.index[0]
            #return len(axis)-axis_Elu_D.idxmin()-1
        else:
            return -1
    def get_somaindex_along_axis(self,axis):
        """
        return the index of point in specified axis that is the nearest to soma point.
        """
        x,y,z=self.soma_xyz()
        return self._get_pointindex_along_axis(x,y,z,axis)

    def get_terminals_index_along_axis(self,axis,target_ba):
        """
        return the index of point in axis that is the nearest to terminal point
        Argument:
            axis: e.g ba.CA1_axis_right
            target_ba: e.g "CA1"
        Return:
            a list of indexes (in axis) that is as long as the terminal numbers.
        """
        terminallocations = load_pkl(db.var_path("terminal_locations",self.neuron_id))
        terminal_locations = [[j[1] for j in i] if not i is None else None for i in terminallocations]
        terminal_coords = self.terminal_xyzs()
        indexes=[]
        for location,coord in zip(terminal_locations,terminal_coords):
            if not location is None:
                if target_ba in location:
                    x,y,z=coord
                    index = self._get_pointindex_along_axis(x,y,z,axis)
                    indexes.append(index)
        return indexes

    def get_axon_branches(self):
        print("axon branches is not mirrored")
        return self.arbors(remove_label=3)
    def get_dendrite_branches(self):
        return self.arbors(keep_label=3)

    def get_axon_terminals_index_along_axis(self,axis,target_ba):
        """
        return the index of point in axis that is the nearest to terminal point
        Argument:
            axis: e.g ba.CA1_axis_right
            target_ba: e.g "CA1"
        Return:
            a list of indexes (in axis) that is as long as the terminal numbers.
        """
        terminallocations = load_pkl(db.var_path("terminal_locations",self.neuron_id))
        terminal_locations = [[j[1] for j in i] if not i is None else None for i in terminallocations]
        terminal_coords = load_pkl(db.var_path("terminal_coords",self.neuron_id))
        PointIpsiContra = load_pkl(db.var_path("PointIpsiContra",self.neuron_id))
        indexes=[]
        IpsiContras=[]
        for location,coord in tqdm(zip(terminal_locations,terminal_coords)):
            if not location is None:
                if target_ba in location and coord[1]!=3:
                    x,y,z=coord[2:5]
                    index = self._get_pointindex_along_axis(x,y,z,axis)
                    indexes.append(index)
                    IpsiContras.append(PointIpsiContra[coord[6]]) ### 注意，这里原来写的是coord[0-1],等价于coord[-1]
        df = pd.DataFrame({
            "axis_indexes":indexes,
            "IpsiContra":IpsiContras
            })
        if len(df)==0:
            df =  None
        return df

    def get_axon_cable_length_along_axis(self,axis,target_ba):
        """
        return a dataframe. axon cabel_length in each segment along the axis
        it takes long time.
        """
        s = load_pkl(db.var_path("s",self.neuron_id))
        data = s.data
        index1 = pd.Series([True if i[1] !=3 else False for i in data])
        if target_ba == "CA1":
            target_ba_pv = [382,391,399,407,415]
        if target_ba == "CA2":
            target_ba_pv = [423,431,438,446,454]
        if target_ba == "CA3":
            target_ba_pv = [463,471,479,486,495,504]
        if target_ba == "DG":
            target_ba_pv = [726,10703,10704,632,10702,734,766,799]
        if target_ba == "SUB":
            target_ba_pv = [502,509,518]
        if target_ba == "ProS":
            target_ba_pv = [484682470,484682475,484682492]
        PointPixelValues = load_pkl(db.var_path("PointPixelValues",self.neuron_id))
        index2 = pd.Series([True if i in target_ba_pv else False for i in tqdm(PointPixelValues)])
        indexes = index1 & index2
        df = pd.DataFrame(self.all_points_xyzs(),columns=["x","y","z"])[indexes]
        PointPixelDistances = load_pkl(db.var_path("PointPixelDistances",self.neuron_id))
        PointIpsiContra = load_pkl(db.var_path("PointIpsiContra",self.neuron_id))
        if len(df>0):
            df["axis_indexes"] = df.apply(lambda x:self._get_pointindex_along_axis(x["x"],x["y"],x["z"],axis=axis),axis=1)
            df["cable_length"] = pd.Series(PointPixelDistances)[indexes]
            df["IpsiContra"] = pd.Series(PointIpsiContra)[indexes]
            return df.groupby(["axis_indexes","IpsiContra"]).sum().reset_index()[["axis_indexes","IpsiContra","cable_length"]]
        else:
            return None


    def get_axon_terminal_coords_in_targets(self,target_bas):
        """
        specify the downstream brain areas as a list, for each of the target brain area, we could index the axon_terminal coords
        and return a dict that keys are target_bas, values are coords of axon terminals
        """
        axon_terminal_indexes_df_in_allBAs = load_pkl(db.var_path("axon_terminal_indexes_df_in_allBAs",self.neuron_id))
        terminal_coords = load_pkl(db.var_path("terminal_coords",self.neuron_id))
        axon_terminals_coords_in_BAs={}
        for target_ba in target_bas:
            # 这里的"ipsi" 和 "contra"是相对于胞体而言的，如果直接合并，事实上会损失了同对侧的信息，所以在保存terminal信息的时候，需要将soma_xyz也保存起来，以便后续判断.
            axon_terminal_coord_indexes = axon_terminal_indexes_df_in_allBAs[target_ba]["ipsi"]+axon_terminal_indexes_df_in_allBAs[target_ba]["contra"]
            axon_terminals_coords_in_BAs[target_ba]=[terminal_coords[i] for i in axon_terminal_coord_indexes]
        return axon_terminals_coords_in_BAs


    def _eucl(self,p0,p1):
        return np.sqrt((p0[0]-p1[0])**2+(p0[1]-p1[1])**2+(p0[2]-p1[2])**2)
    def _vector(self,p0,p1):
        return (p1[0]-p0[0],p1[1]-p0[1],p1[2]-p0[2])
    def _multiple_vectors(self,v0,v1):
        return np.sum(np.multiply(v0,v1))

    def _get_comp_vertical_or_parralle_axis(self,point0,point1,axis):
        """
        point0 or point1: [x,y,z]. point0 is the father point of point1
        """
        # mirror
        if point0[2]<self.mid_z:
            point0[2] = 2*self.mid_z-point0[2]
            point1[2] =2*self.mid_z-point1[2]
        # mod_arbor = self._eucl(point0,point1) # 向量模长
        vector_arbor = self._vector(point0,point1)
        mod_arbor = self._eucl(point0,point1) #向量模长

        x,y,z=point0

        #找到longitudinal axis上距离最小的点的index
        axis_Elu_D = axis.apply(lambda p: np.sqrt((p[0]-x)**2+(p[1]-y)**2+(p[2]-z)**2),axis=1)
        axis_index = len(axis)-1-axis_Elu_D.idxmin()

        if not axis_index in [0,99]:
            s_point0=axis.iloc[axis_index-1].values
            s_point1=axis.iloc[axis_index+1].values
        elif axis_index == 0:
            s_point0=axis.iloc[axis_index].values
            s_point1=axis.iloc[axis_index+1].values
        elif axis_index == 99:
            s_point0=axis.iloc[axis_index-1].values
            s_point1=axis.iloc[axis_index].values

        mod_axis = self._eucl(s_point0,s_point1)
        vector_axis = self._vector(s_point0,s_point1)
        # cos_theta = self._multiple_vectors(vector_arbor,vector_axis)/(mod_arbor*mod_axis)
        # parallel_copm1 = mod_arbor*cos_theta 
        parallel_copm1 = self._multiple_vectors(vector_arbor,vector_axis)/mod_axis
        vertical_comp1 = np.sqrt(mod_arbor**2 - parallel_copm1**2)
        return parallel_copm1,vertical_comp1,axis_index

    def get_vector_components_along_axis3(self,axises,target_bas):
        """
        get vector components of arbors that located in specified target_ba that parrallel to axis and vertical to axis
        Arguments:
            axises: a list of axis, e.g [ba.CA1_axis_right]
            target_bas: a list of bas, the order should be the same to axises.e.g ["CA1"]
        """
        result = {}
        for target_ba in target_bas:
            if not target_ba in result.keys():
                result[target_ba] = {
                    "vertical_comps":[],
                    "parallel_copms":[],
                    "axis_indexes":[],
                    "data_ids":[],
                    "data_labels":[],
                    "PointPixelValues":[],
                    "IpsiContra":[]
                }

        s = load_pkl(db.var_path("s",self.neuron_id))
        data = s.data
        PointPixelValues = load_pkl(db.var_path("PointPixelValues",self.neuron_id))
        IpsiContras = load_pkl(db.var_path("PointIpsiContra",self.neuron_id))

        Points_in_target_ba_index={}
        for target_ba in target_bas:
            Points_in_target_ba_index[target_ba]=[]

        for i in tqdm(range(len(PointPixelValues)),desc="%s: indexing datapoints for %s"%(self.neuron_id,target_bas)):
            for target_ba in target_bas:
                try:
                    judge = self.ba.isAinB(PointPixelValues[i],target_ba) # if this point is at nowhere just give up this point
                except:
                    continue
                if judge:
                    Points_in_target_ba_index[target_ba].append(i)
                else:
                    pass
        for axis,target_ba in zip(axises,target_bas):
            if len(Points_in_target_ba_index[target_ba])> 0:
                pbar = tqdm(range(len(Points_in_target_ba_index[target_ba])))
                for n in pbar:
                    pbar.set_description("%s:Processing %s --> %s"%(self.neuron_id,self.soma_end_ba,target_ba))
                    index = Points_in_target_ba_index[target_ba][n]

                    point = data[index]
                    PointPixelValue = PointPixelValues[index]
                    Ipsicontra = IpsiContras[index]

                    if not (point[6] == -1 or point[0] == 1 ): # not soma
                        cal=1
                    else:
                        cal=0

                    if cal:
                        point1 = point[2:5] # this point
                        point0 = data[point[6]-1][2:5] # the father point of this poirt

                        # find the mapped point in axis
                        parallel_copm,vertical_comp,axis_index = self._get_comp_vertical_or_parralle_axis(point0,point1,axis)
                        result[target_ba]["parallel_copms"].append(parallel_copm)
                        result[target_ba]["vertical_comps"].append(vertical_comp)
                        result[target_ba]["axis_indexes"].append(axis_index)
                        result[target_ba]["data_ids"].append(point[0]) # data_ids 就是 swc_data中的 node_id
                        result[target_ba]["data_labels"].append(point[1])
                        result[target_ba]["PointPixelValues"].append(PointPixelValue)
                        result[target_ba]["IpsiContra"].append(Ipsicontra)
            else:
                print(" %s %s -xx-> %s"%(self.neuron_id,self.soma_end_ba,target_ba))
        return result

    def _add(self,p1,p2):
        return np.sqrt((p1[2]-p2[2])**2+(p1[3]-p2[3])**2+(p1[4]-p2[4])**2)
    def _branch_distance(self,b):
        distances=[]
        for p1,p2 in zip(b[0:-1],b[1:]):
            if p2[6] == p1[0]: # make sure two points are connected
                distances.append(self._add(p1,p2))
        return np.sum(distances)
    def get_axon_morphological_params(self):
        # overallwidth z

        # overallheight y? anterior - posterior
        # overalldepth x? dorsal ventral 
        df = self.swc_data()
        df = df[df["label"]!=3] # remove dendrite
        if df["z"][0] < self.mid_z: # mirror
            df["z"] = 2*self.mid_z-df["z"]
            print("mirrored")

        overall_LR = df["z"].max()-df["z"].min() # left 2 right
        overall_AP = df["x"].max()-df["x"].min() # anterior 2 posterior
        overall_DV = df["y"].max()-df["y"].min() # dorsal 2 ventral

        soma2L = df["z"][0]-df["z"].min()
        soma2R = df["z"].max()-df["z"][0]

        soma2A = df["x"][0]-df["x"].min()
        soma2P = df["x"].max()-df["x"][0]

        soma2D = df["y"][0]-df["y"].min()
        soma2V = df["y"].max()-df["y"][0]

        axon_branches = self.get_axon_branches()
        axon_branches_num = len(axon_branches)
        axon_branches_length = [self._branch_distance(i) for i in axon_branches]
        longest_branch_length = np.max(axon_branches_length)

        axon_concate_df = load_pkl(db.var_path("axon_concate_df_allBAs",self.neuron_id))

        total_axon_length = axon_concate_df["root"].xs("cable_length")
        in_hip_axon_length = axon_concate_df["HIP"].xs("cable_length")
        out_hip_axon_length = total_axon_length-in_hip_axon_length


        morphological_params={
            "overall_LR":overall_LR,
            "overall_AP":overall_AP,
            "overall_DV":overall_DV,
            "soma2L":soma2L,
            "soma2R":soma2R,
            "soma2A":soma2A,
            "soma2P":soma2P,
            "soma2D":soma2D,
            "soma2V":soma2V,
            "axon_branches_num":axon_branches_num,
            "longest_branch_length":longest_branch_length,
            "total_axon_length":total_axon_length,
            "in_hip_axon_length":in_hip_axon_length,
            "out_hip_axon_length":out_hip_axon_length
        }

        return morphological_params

    def get_PointArea_PointLastArea(self,balists):
        """
        balists: balists_overall,sub
        soma_area_Point_value: 因为有时候胞体之后的第一个点就是NONE，那么就需要手动赋一个值，这里因为定义到HIP就没有往下了，所以就赋值1080
        """
        # 初始化adjacency_matrix,ba_areas
        adjacency_matrix = np.full((len(balists)+1,len(balists)+1),0.0)

        # 根据给定的balists,将每个key(脑区)对应的value(子脑区),替换成其PointPixelValue和其所有对应子脑区的PointPixelValue
        balists_PointValues={}
        for name,areas in balists.items():
            balists_PointValues[name]=[]
            for area in areas:
                point_list = self.ba.get_all_children_areas(area,pixelvalue=True)
                for point in point_list:
                    if not point in balists_PointValues[name]:
                        balists_PointValues[name].append(point)

        #每个点的数据形成一个DataFrame
        df = self.swc_data()
        PointPixelValues = load_pkl(db.var_path("PointPixelValues",self.neuron_id))
        df["PointPixelValue"]=PointPixelValues

        PointAreas=[]
        PointLastAreas=[]
        for r in tqdm(range(df.shape[0]),desc="Generating LastArea ..."):
            row=df.iloc[r]
            PointArea = None
            # 便利所有的下游，找到此行对应的脑区是哪一个，并赋值给PointArea,否则PointArea 即是None
            for name,Points in balists_PointValues.items():
                if row["PointPixelValue"] in Points:
                    PointArea = name
                    break
            # 如果PointArea是None
            if PointArea is None:
                PointArea = "blank"
                # if len(PointAreas)==0: 
                #     # 如果该点是第一个点，则赋值胞体所在的脑区
                #     PointArea = "blank" #soma_area_Point_value # 因为脑区定义到了HIP就没有往下了，所以这里直接写1080
                # else:
                #     #如果该店不是第一个点，则赋值上一个点所在的脑区
                #     PointArea = PointAreas[-1]
            # 延长PointAreas
            PointAreas.append(PointArea)

            # 得到PontLastArea
            # 索引得到 在 adjacency_matrix上的行列值
            if row["parent_id"]==-1:
                # 如果是胞体，那么胞体的PointLastAreas 也是PointArea
                PointLastAreas.append(PointArea)
            else:
                #该点的父节点对应的索引
                parent_index = int(row["parent_id"]-1)
                # 父节点对应的PointArea 已经产生过了，赋值给parent_area
                parent_area = PointAreas[parent_index]

                # 如果父节点的PointArea 与此节点的PointArea 不一样
                if parent_area != PointArea :
                    # 那么该节点的父节点所在的PointArea 即用来延长 PointLastAreas 
                    PointLastAreas.append(parent_area)
                else:
                    # 否则该节点的PointLastArea 和父节点的 PointLastArea 一致
                    parent_LastArea = PointLastAreas[int(row["parent_id"]-1)]
                    # 延长PointLastAreas
                    PointLastAreas.append(parent_LastArea)
        return PointAreas,PointLastAreas

    def get_adjacency_matrix(self,balists,soma_area_Point_value="HIP"):
        """
        balists: balists_overall,sub
        soma_area_Point_value: 因为有时候胞体之后的第一个点就是NONE，那么就需要手动赋一个值，这里因为定义到HIP就没有往下了，所以就赋值1080
        """
        # 初始化adjacency_matrix,ba_areas
        adjacency_matrix = np.full((len(balists)+1,len(balists)+1),0.0)
        ba_areas = list(balists.keys())

        # 根据给定的balists,将每个key(脑区)对应的value(子脑区),替换成其PointPixelValue和其所有对应子脑区的PointPixelValue
        balists_PointValues={}
        for name,areas in balists.items():
            balists_PointValues[name]=[]
            for area in areas:
                point_list = self.ba.get_all_children_areas(area,pixelvalue=True)
                for point in point_list:
                    if not point in balists_PointValues[name]:
                        balists_PointValues[name].append(point)

        #每个点的数据形成一个DataFrame
        df = self.swc_data()
        df["Distance"] = load_pkl(db.var_path("PointPixelDistances",self.neuron_id))
        df["PointPixelValue"]=load_pkl(db.var_path("PointPixelValues",self.neuron_id))

        #根据Area，判断每个Point的LastArea
        PointAreas=[]
        PointLastAreas=[]
        for r in tqdm(range(df.shape[0]),desc="Generating LastArea ..."):
            row=df.iloc[r]
            PointArea = None
            for name,Points in balists_PointValues.items():
                if row["PointPixelValue"] in Points:
                    PointArea = name
                    break
            if PointArea is None:
                if len(PointAreas)==0:
                    PointArea = soma_area_Point_value # 因为脑区定义到了HIP就没有往下了，所以这里直接写1080
                else:
                    PointArea = PointAreas[-1]
            PointAreas.append(PointArea)

            if row["parent_id"]==-1:
                PointLastAreas.append(PointArea)
                arr_row_index=arr_col_index=ba_areas.index(PointArea)
            else:
                # 如果父节点的area和本节点的area不一样，那么父节点就是本节点的LastArea
                # 如果父节点的area和本节点的area一样，那父节点的LastArea就是本节点的LastArea
                if not PointArea is None:
                    arr_col_index = ba_areas.index(PointArea) # Area
                else:
                    arr_col_index = len(ba_areas) # None放在最后一个

                parent_index = int(row["parent_id"]-1)
                parent_area = PointAreas[parent_index]

                if parent_area != PointArea :
                    PointLastAreas.append(parent_area)
                else:
                    parent_LastArea = PointLastAreas[int(row["parent_id"]-1)]
                    PointLastAreas.append(parent_LastArea)

                if not PointLastAreas[-1] is None:
                    arr_row_index = ba_areas.index(PointLastAreas[-1]) # LastArea
                else:
                    arr_row_index = len(ba_areas)

            if not int(row["label"]) == 3: # 不为树突
                adjacency_matrix[arr_row_index][arr_col_index] += row["Distance"]

        return pd.DataFrame(adjacency_matrix,columns=ba_areas+["None"],index=ba_areas+["None"])

# pklfiles = glob.glob(r"H:\data\pkl\*.pkl")

    def dataFillter(self,data='', load =True,dir='',):
        '''
        delete the data which is less than 5% of the maximum value
        when the load is False, you can just pass a dataframe to the function
        '''
        if load is True:
            datapath = os.path.join(dir,'%s.pkl'%self.neuron_id)
            data = load_pkl(datapath)
        else:
            data = data

        data = data.sort_values(by = self.neuron_id, ascending=False, axis=1)
        num = data.iloc[0, 0]
        check_num = num * 0.05
        drop_list = []

        for column in data:
            if data[column][self.neuron_id] < check_num:
                drop_list.append(column)
        for i in drop_list:
            data.drop(i, axis=1, inplace=True)
        return data

    def pcaProcess(self,path):
        data = self.dataFillter(path)

def index_neuron_ids_according_somalocation(target_ba,name,neuron_ids=None,new=False):
    """
    从single_cell_projectome 中的三视图的名字中解析而来，但是仅仅只是index了
    get a list of neuron_ids in which the soma is located at target_ba
    Arguments:
        target_ba, which should be one of or a list of the "acronym"s
        neuron_ids, default to be all the neuron_ids
    Returns:
        a list of pklfiles in which the soma location is at target brain area (target_ba)
    """
    # print("index_neuron_ids_according_somalocation")
    if not new:
        cache_file_name = "index_neuron_ids_according_somalocation_%s.pkl"%name
    else:
        cache_file_name = "index_new_added_neuron_ids_according_somalocation_%s.pkl"%name

    cache_file_path = os.path.join(unit.cache_path,cache_file_name)

    if not new:
        neuron_ids = unit.all_neuron_ids if neuron_ids is None else neuron_ids
    else:
        neuron_ids=[]
        for file in unit.new_pklfiles:
            neuron_id = re.findall(r"(\d+_\d+).pkl",file)[0]
            neuron_ids.append(neuron_id)

    if not os.path.exists(cache_file_path):
        specified_neuron_ids=[]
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


def index_pklfiles_according_neuron_id(neuron_id,new=False):
    """
    
    """
    if not new:
        pkl_template = os.path.join(unit.rootpath,"files","pkl","xxx.pkl")
    else:
        pkl_template = os.path.join(unit.rootpath,"files","new_pkl","xxx.pkl")
    if isinstance(neuron_id,str):
        file =  pkl_template.replace("xxx",neuron_id)
        if os.path.exists(file):
            return file
        else:
            print("%s doesn't exist."%file)
            return None
    if isinstance(neuron_id,list):
        files = [pkl_template.replace("xxx",i) for i in neuron_id]
        existed_files=[]
        for file in files:
            if not os.path.exists(file):
                print("%s doesn't exist."%file)
            else:
                existed_files.append(file)
        return existed_files


def classify_type_according_specified_ba_lists(specified_ba_lists,pklfiles):
    """
    Arguments:
        speficifed_ba_lists: list of brain area or a list of brain area.exp. specified_ba_lists=[['PL', 'ILA'], 'CTXsp', 'ACB'] or specified_ba_lists=['PL', 'ILA', 'CTXsp', 'ACB']
    Returns:
        dict. "-".join(sorted(class_names)) as keys (classes), and list of pklfiles as value

    """
    class_type={}
    for file in pklfiles:
        u = unit()
        u.load(file)
        _,class_name = u.classify_a2_downstream(specified_ba_lists)
        if not class_name is None:
            if not class_name in class_type.keys():
                class_type[class_name]=[]
                class_type[class_name].append(file)
            else:
                class_type[class_name].append(file)
    return class_type




'''
if __name__ == '__main__':

'''