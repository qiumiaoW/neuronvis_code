from BrainRegion import *
from info import *
br = BrainRegion()
br.praseJson()

inf=Info()
# dct=inf.CA1_level3
# area='DG'
# print(search_alllist(area,dct))
def merge_area(area,dct = inf.superArea):
    # 调用此函数即可，参数分别为脑区名和自定义分级字典，返回自定义的父脑区名
    #dct = inf.balists_overall2
    if area=='unknow':
        return None
    if not br.getFatherList(area):
        return None
    fatherList=[i.name for i in br.getFatherList(area)]
    for superarea in dct:
        definedFather=dct[superarea]
        intersection=set(fatherList)&set(definedFather)
        if len(intersection)!=0:
            return superarea
    return None

