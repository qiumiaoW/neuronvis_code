import os,sys,re
from brain_area import BrainArea as BA
ba = BA()

import info as inf
import pandas as pd
from Ntype import neuron_type
from database import database
from mergearea import *
db = database()
nt = neuron_type()

class ABBA:
    def __init__(self):
        self.data = ''
        self.cord = []


    def _getPointPixelValue(self,coord,readdata,scale=10):
        x,y,z = [int(i/scale) for i in coord]
        # exclude out of boundaries(add if else)
        return readdata[x,y,z]


    def getSomaPointPV(self, readdata):
        Pixel_list=[]
        for coord in self.cord:
            id_PixelValue = self._getPointPixelValue(coord, readdata)
            Pixel_list.append(id_PixelValue)
        num = [1 for i in range(0, len(Pixel_list))]
        Pixel_dct = {'pixel': Pixel_list, 'num': num}
        soma_df = pd.DataFrame(Pixel_dct)
        soma_df = soma_df.groupby('pixel').sum()
        soma_df = soma_df.T
        return soma_df

    def search_brain_area(self,all_lists,id_PixelValue):
        soma_list=[]
        index_list=[]
        for ba_list in all_lists:
            index_list.append(ba_list[-1][0])
        for pixel in id_PixelValue:
            if pixel not in index_list:
                soma_list.append("None")
            else:
                for ba_list in all_lists:
                    if ba_list[-1][0] == pixel:
                        soma_list.append(ba_list[-1][-2])
                        break
                        # print([i[1] for i in ba_list])
        return soma_list

    def get_somalocationDF(self):
        ba.annotation()
        Pixel_df = self.getSomaPointPV(ba.readdata)
        Pixel_list = list(Pixel_df.columns)
        soma_list = self.search_brain_area(ba.all_lists, Pixel_list)
        soma_df = Pixel_df.T
        soma_df['name'] = soma_list
        soma_df = soma_df.groupby('name').sum().T
        return soma_df

    def get_mergesomaDF(self,dct = inf.balists_overall2):
        soma_df = self.get_somalocationDF()
        new_col = []
        old_col = list(soma_df.columns)
        for i in old_col:
            i = merge_area(i,dct)
            new_col.append(i)
        new_df = soma_df.T
        new_df.reset_index(inplace=True, drop=True)
        new_df["BrainArea"] = new_col
        new_df = new_df.groupby('BrainArea').sum()
        soma_df = new_df.T
        return soma_df