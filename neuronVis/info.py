
import os,sys,re

# from build_unit import *
import pandas as pd
import numpy as np
import seaborn as sns

class Info:
    def __init__(self):
        self.balists_ENTlm={
        'LEC':["ENTl1","ENTl2","ENTl2a","ENTl2b","ENTl2/3","ENTl3","ENTl4","ENTl4/5","ENTl5","ENTl5/6","ENTl6a","ENTl6b"],
        "MEC":["ENTm1","ENTm2","ENTm2a","ENTm2b","ENTm3","ENTm4","ENTm5","ENTm5/6","ENTm6"]
        }

        self.balists_ENTOrigin={
        'ENT':["ENT"]
        }

        self.balists_ENT={
        'LEC1':["ENTl1"],
        "LEC2":["ENTl2","ENTl2a","ENTl2b"],
        'LEC2/3':["ENTl2/3"],
        "LEC3":["ENTl3"],
        "LEC4":["ENTl4"],
        "LEC4/5":["ENTl4/5"],
        "LEC5":["ENTl5"],
        "LEC5/6":["ENTl5/6"],
        "LEC6":["ENTl6a","ENTl6b"],
        "MEC1":["ENTm1"],
        "MEC2":["ENTm2","ENTm2a","ENTm2b"],
        "MEC3":["ENTm3"],
        "MEC4":["ENTm4"],
        "MEC5":["ENTm5"],
        "MEC5/6":["ENTm5/6"],
        "MEC6":["ENTm6"]

        }
        self.balists_ENTlayers={
            'layer1':["ENTl1","ENTm1"],
            'layer2':["ENTl2","ENTl2a","ENTl2b","ENTm2","ENTm2a","ENTm2b"],
            'layer2/3':["ENTl2/3"],
            'layer3':["ENTl3","ENTm3"],
            'layer4':["ENTl4","ENTm4"],
            'layer4/5':["ENTl4/5",],
            'layer5':["ENTl5","ENTm5"],
            'layer5/6':["ENTl5/6","ENTm5/6"],
            'layer6':["ENTl6a","ENTl6b","ENTm6"]
        }


        self.overall_ABBA={
        "Thalamus":["PVT","RE","AD","AV","AM","SMT","LD","LH"],
        #"Thalamus":["TH"],
        "Olfactory areas":["COA","PAA","TR","PIR"],
        #"Olfactory areas":["OLF"],
        "Isocortex":["ORB","MO","SS","AI","RSP","ACA","VISC","TEa","VIS","AUD"],
        "Hypothalamus":["DMH","VMH","PVp","LPO","MPO","TU","PH"],
        "Hippocampal formation":["lENT","mENT","SUB","ProS","PAR","PRE","POST","DG","CA1","CA2","CA3"],
        "Striatum":["CP","OT","LS","MEA","CEA","AAA","LSX"],
        #"Striatum":["STR"],
        "Cortical subplate":["PA","LA","BLA","BMA"],
        "Pallidum":["GPi","GPe","MS","NDB"],
        "Midbrain":["MRN"],
        #"Midbrain":["MB"],
        "Hindbrain":["CS"]
        }

        self.Isocortex={
        "ILA":['ILA'],
        "PL":['PL'],
        "ACA":['ACA'],
        "FRP":['FRP'],
        "ORB":["ORB"],
        "AI":["AI"],
        "RSP":["RSP"],
        "PERI":["PERI"],
        "ECT":["ECT"], # 外嗅
        "TEa":["TEa"],
        "AUD":['AUD'],
        'VIS':['VIS'],
        "MO":["MO"],
        "SS":["SS"],
        "GU":["GU"],
        "VISC":["VISC"],
        "AI":["AI"],
        "PTLp":["PTLp"]
        }

        self.OLF={
        'AON': ['AON'] ,
        'TT': ['TT'] ,
        'MOB': ['MOB'] ,
        'DP': ['DP'] ,
        'COA': ['COA'] ,
        'TR': ['TR'] ,
        'PIR': ['PIR'] ,
        'PAA': ['PAA'] ,
        'AOB':['AOB'] ,
        'NLOT': ['NLOT'] ,
        }

        self.HIP={
        "CA1":["CA1"],
        "DG":["DG"],
        "CA2":["CA2"],
        "CA3":["CA3"],
        "SUB":["SUB"],
        "PAR":["PAR"],
        "POST":['POST'],
        "PRE":['PRE'],
        "ProS":["ProS"],
        "HATA":['HATA'],
        "APr":['APr'],
        }

        self.ENT={
        "ENTl":['ENTl'],
        "ENTm":['ENTm']
        }

        self.CTXsp={
        "6b":['6b'],
        "CLA":["CLA"],
        "EP":["EP"],
        "LA":['LA'],
        "BLA":['BLA'],
        "BMA":["BMA"],
        "PA":['PA']
        }

        self.STR={
        "STRd":['STRd'],
        "STRv":["STRv"],
        "LSX":["LSX"],
        "sAMY":['sAMY']
        }

        self.PAL={
        "PALd":['PALd'],
        "PALv":["PALv"],
        "PALm":["PALm"],
        "PALc":['PALc']
        }

        self.TH={
        "DORsm":['DORsm'],
        "DORpm":["DORpm"]
        }

        self.HY={
        "PVZ":['DORsm'],
        "PVR":["DORpm"],
        "MEZ":["MEZ"],
        "LZ":["LZ"],
        "ME":["ME"]
        }

        self.MB={
        "MBsen":['MBsen'],
        "MBmot":["MBmot"],
        "MBsta":["MBsta"]
        }

        self.HB={
        "P":['P'],
        "MY":["MY"]
        }

        self.CB={
        "CBX":['CBX'],
        "CBN":["CBN"]
        }

        self.superArea={
        "Isocortex":["Isocortex"],
        "OLF":["OLF"],
        "TH":["TH"],
        "HY":["HY"],
        "HIP":["HIP","PAR","POST","PRE","SUB","ProS","HATA","APr"],
        "STR":["STR"],
        "PAL":["PAL"],
        "CTXsp":["CTXsp"],
        "BS":["HB","MB"],
        "ENT":["ENT"],
        "CB":["CB"]
        }

        self.superArea_LM={
        "Isocortex":["Isocortex"],
        "OLF":["OLF"],
        "TH":["TH"],
        "HY":["HY"],
        "HIP":["HIP","PAR","POST","PRE","SUB","ProS","HATA","APr"],
        "STR":["STR"],
        "PAL":["PAL"],
        "CTXsp":["CTXsp"],
        "BS":["HB","MB"],
        "LEC":["ENTl"],
        "MEC":["ENTm"],
        "CB":["CB"]
        }

        self.subarea={
            **self.Isocortex,
            **self.CB,
            **self.ENT,
            **self.HB,
            **self.HIP,
            **self.HY,
            **self.MB,
            **self.OLF,
            **self.PAL,
            **self.STR,
            **self.TH,
            **self.CTXsp
        }

        self.allarea={
            'Isocortex':self.Isocortex,
            'CB':self.CB,
            'ENT':self.ENT,
            'HB':self.HB,
            'HIP':self.HIP,
            'HY':self.HY,
            'MB':self.MB,
            'OLF':self.OLF,
            'PAL':self.PAL,
            'STR':self.STR,
            'TH':self.TH,
            'CTXsp':self.CTXsp
        }

        self.associationCortex={
        "ACA":['ACA'],
        "FRP":['FRP'],
        "AI":["AI"], 
        "TEa":["TEa"],
        "MOs":["MOs"],
        }

        self.sensoryCortex={
        "MO":['MO1','MO2/3','MO5','MO6a','MO6b','MOp'],
        "SS":["SS"],
        "GU":["GU"],
        "VISC":["VISC"],
        "AUD":["AUD"],
        "VIS":["VIS"]
        }

        self.spatialRegion={
            'ORB':['ORB'],
            'ILA':['ILA'],
            'PL':['PL'],
            'RSP':['RSP'],
            'PTLp':['PTLp'],
            'PERI':['PERI'],
            'ECT':['ECT'],
            'CLA':['CLA']
        }

