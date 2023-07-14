
import os,sys,csv,re,pickle
import pandas as pd
import numpy as np
# from swc import load_pkl,save_pkl

class database():

    def __init__(self):
        self.root_path = r"../"
        self.root_db_path = os.path.join(self.root_path, "data_base")
        self.root_rawdata_path = os.path.join(self.root_path, "data/RE")
        # self.root_path =  os.path.abspath(".").split("HIPprojectome")[0]
        # self.root_db_path = os.path.join(self.root_path,"files","database")
    
    
    @property
    def vars(self):
        return sorted(os.listdir(self.root_db_path))

    def var_path(self,varname,neuron_id):
        var_path = os.path.join(self.root_db_path,varname,"%s.pkl"%neuron_id)
        if os.path.exists(var_path):
            return var_path
        else:
            print("%s doesn't existed."%var_path)
            return None
    """
    参数 varname 为data_base文件夹下的子文件夹名，当目标路径存在时（data_base\\vername\\neuron_id.swc）返回该路径名称，不存在时打印... doesn't existed
    """
    def var_pathes(self,varname,neuron_ids):
        var_pathes=[]
        for neuron_id in neuron_ids:
            var_path = self.var_path(varname,neuron_id)
            if not var_path is None:
                var_pathes.append(var_path)
        return var_pathes
    """
    
    """
if __name__ == '__main__':
    db = database()
    print(db.root_db_path)