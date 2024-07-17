# -*- coding: utf-8 -*-
"""
Created on Wed Jun 12 10:25:57 2024

@author: pc
"""
from pyecharts.charts import Sankey
from pyecharts import options as opts
import pandas as pd
import copy


class SankeyDiagram:
    
    def __init__(self):
        pass

    def getNodes(self,df,notValue=[0,1]):
        self.df = copy.deepcopy(df)
        ndf = df.iloc[:,notValue]
        self.nodes = []        
        for ii in range(ndf.shape[1]):
            values = ndf.iloc[:,ii].unique()
            for value in values:
                dic = {}
                dic['name'] = value
                self.nodes.append(dic)
                
    def getLinkes(self,df=None,notValue=[0,1],value=2): # notValue: source, target1, target2, ...
        if not df:
            df = self.df
        colName = df.columns
        colName = colName.tolist()
        jj = 0
        for notValue_ in notValue[:-1]:
            first = df.groupby([colName[notValue_],colName[notValue[jj+1]]])[colName[value]].sum().reset_index()
            first.columns = ['source','target','value']
            if jj == 0:
                result = first
            else:
                result = pd.concat([result,first])
            jj += 1
        self.linkes = []
        for ii in result.values:
            dic = {}
            dic['source'] = ii[0]
            dic['target'] = ii[1]
            dic['value'] = ii[2]
            self.linkes.append(dic)
            
    def pic(self,title='Sankey diagram',orient="vertical",position="bottom"):        
        pic = (
            Sankey()
            .add('',
                 self.nodes,
                 self.linkes,
                 linestyle_opt=opts.LineStyleOpts(opacity = 0.3, curve = 0.5, color = "source"),
                 label_opts=opts.LabelOpts(position=position),
                 node_gap = 30,
                 orient=orient, # horizontal
            )
            .set_global_opts(title_opts=opts.TitleOpts(title =title))
        )
         
         
        return pic
