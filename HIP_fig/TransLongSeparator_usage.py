# -*- coding: utf-8 -*-
"""
Created on Mon Aug 22 15:28:23 2022

@author: pc
"""
import os,sys,inspect
sys.path.append(os.getcwd()+"/../neuronVis")
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
import TransLongSeparator as TLS
import time
import numpy as np
import copy
import IONData
import nrrd
import BrainRegion as BR 
import pickle
import pandas as pd 
import seaborn	as sns
from matplotlib import cm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42

tls = TLS.TransLongSeparator()
routeFile = 'all_files/all_CA3_df_21_points.pkl'
dirName, routes, somaInd, terminalRegion, neuronId = tls.loadRoute(routeFile)
# targList0 = np.array(np.where(np.asarray(terminalRegion)=='CA3'))
# targList1 = np.array(np.where(np.asarray(terminalRegion)=='CA1'))
# targList2 = np.array(np.where(np.asarray(terminalRegion)=='CA2'))
# targList = np.concatenate((targList0, targList1, targList2),axis=1)
# targList = targList0
# routes_ = list(np.asarray(routes)[targList])
# somaInd_ = list(np.asarray(somaInd)[targList])
# neuronId_ = list(np.asarray(neuronId)[targList])
# routes_ = list(np.asarray(routes)[np.where(np.asarray(terminalRegion)=='CA3')])
# somaInd_ = list(np.asarray(somaInd)[np.where(np.asarray(terminalRegion)=='CA3')])
# neuronId_ = list(np.asarray(neuronId)[np.where(np.asarray(terminalRegion)=='CA3')])
# routes__ = list(np.asarray(routes_)[np.where(np.asarray(somaInd_)<50)])
# neuronId__ = list(np.asarray(neuronId_)[np.where(np.asarray(somaInd_)<50)])
# routes__ = routes_[0]; neuronId__ = neuronId_[0]
# routes___ = list(np.asarray(routes__)[np.where(np.asarray(neuronId__)==neuronId__[100])])

# In[0]
# neuronSet = sorted(set(neuronId__))
neuronSet = sorted(set(neuronId))

neuronList = []
for n in neuronSet:
    neuronid = {}
    neuronid['sampleid'],neuronid['name'] = str.split(n,'_')
    neuronid['name'] = neuronid['name']+'.swc'
    neuronList.append(neuronid)
    
iondata = IONData.IONData()
_,FP = iondata.getAnnotation()
annotation, _ = nrrd.read(FP)

br = BR.BrainRegion()
br.praseJson()
subRegion = br.getRegionList('CA3')
subRegionID = []
for sub_ in subRegion:
    subRegionID.append(sub_[-1]) 
# In[0-1]  T-L_index
df = pd.DataFrame(0, index=range(len(neuronList)), columns=range(100+1))
jj = 0
for neuron in neuronList[:]:
    tree = iondata.getNeuronTreeByID(neuron['sampleid'], neuron['name']) 
    routesRaw = []            
    # for p in tree.terminals: 
    #     if p.x > 13200 or p.y > 8000 or p.z > 11400 or p.type == 3:
    #         continue
    #     # regionID = annotation[int(p.x/10),int(p.y/10),int(p.z/10)]
    #     # if regionID in subRegionID:
    #     routeRaw = []
    #     while p.parentIndex != -1:
    #         if tree.root.z < 5700: # mirror to right
    #             p.xyz[2] = 11400 - p.xyz[2]  
    #             p.z = 11400 - p.z
    #         if p.z > 5700:
    #             regionID = annotation[int(p.x/10),int(p.y/10),int(p.z/10)]
    #             if regionID in subRegionID:
    #                 routeRaw.extend(p.xyz)
    #         p = p.parent 
    #     routeRaw.extend(p.xyz) # include soma
    for edge in tree.edges:
        routeRaw = []
        for p in edge.data:
            if tree.root.z < 5695: # mirror to right
                p.xyz[2] = 5695*2 - p.xyz[2]  
                p.z = 5695*2 - p.z
            if p.z > 5695:
                regionID = annotation[int(p.x/10),int(p.y/10),int(p.z/10)]
                if regionID in subRegionID:
                    routeRaw.extend(p.xyz)
        if len(routeRaw) > 3:
            routesRaw.append(routeRaw)
    startT = time.time()
    edges0, edges1, edges0_, edges1_, ang_, _, _, _, _, _,TransC,LongC,axisInd = tls.seperateRoute(routesRaw)
    endT0 = time.time()
    print('\nRoute num:',len(ang_),'='*5,'Time:',endT0 - startT,'s','Neuron No.:',jj,'\n')
    axisIndArray = np.asarray(axisInd)
    axisIndFlatten = axisIndArray.flatten()
    if np.shape(axisIndFlatten)[0] == np.shape(axisIndArray)[0]:
        axisIndFlatten = axisIndArray.sum() 
        if not np.shape(np.asarray(axisIndFlatten)):
            axisIndFlatten = axisIndArray.flatten()
    axisIndSet = sorted(set(list(axisIndFlatten)))
    T_L_index = []
    for ind in axisIndSet:
        TS = 0; LS = 0
        for ii in range(len(axisInd)):
            ii_ind = np.asarray(np.where(np.asarray(axisInd[ii])==ind))
            if np.shape(ii_ind)[1] != 0:
                TS += sum(np.asarray(TransC[ii])[ii_ind][0])
                LS += sum(np.asarray(LongC[ii])[ii_ind][0])
        T_L_index.append((TS-LS)/(TS+LS))
    
    df.loc[jj,axisIndSet] = T_L_index
    somaLoc = []
    for ii in range(len(axisInd)):
        if axisInd[ii]:
            somaLoc.append(axisInd[ii][-1])  
    # df.loc[jj, 100] = np.median(np.asarray(somaLoc))
    df.loc[jj, 100] = axisIndFlatten[0]
    jj += 1
# with open(dirName+routeFile+'_/'+'edgeInIpsiCA3_T-L_index.pkl','wb') as f:
#     pickle.dump(df,f)
# In[0-2] save df
df.index = neuronSet
somaInd_ = df.pop(100)
df['Soma index'] = somaInd_
ndf = df.sort_values(by='Soma index',ascending=False,axis = 0) # sort soma position in long axis
somaInd_ = ndf.pop('Soma index')
# ndf_r = ndf[ndf.columns[::-1]]
# ndf_r.columns = range(100)
# somaInd__ = 99-somaInd_
# ndf_r['Soma index'] = somaInd__
ndf.to_csv(dirName+routeFile+'_/'+'withinIpsiCA3_T-L_index.csv')
with open(dirName+routeFile+'_/'+'withinIpsiCA3_T-L_index.pkl','wb') as f:
    pickle.dump(ndf,f)
# with open(dirName+routeFile+'_/'+'T-L_index_ipsi.pkl','rb') as f:
#     dff = pickle.load(f)
# for ii in range(874,1056):
#     df.loc[ii] = dff.loc[ii]
# In[0-3] show heatmap of T-L_index
# somaInd_r = ndf_r.pop('Soma index')

color_list = ['r','w','g']
my_cmap = LinearSegmentedColormap.from_list('RG', color_list)
cm.register_cmap(cmap=my_cmap)
g = sns.heatmap(ndf,vmin=-1, vmax=1,cmap=my_cmap,center=0)
g.scatter(somaInd_,range(len(somaInd_)),s=0.5,c='k')
g.figure.savefig(dirName+routeFile+'_/'+'axonInIpsiCA3_T-L_index.png')
g.figure.savefig(dirName+routeFile+'_/'+'axonInIpsiCA3_T-L_index.pdf',format='pdf')


# In[1-0]    
for nId in neuronSet[:]:
    routes___ = list(np.asarray(routes__)[np.where(np.asarray(neuronId__)==nId)])

    ## In[1]
    startT = time.time()
    edges0, edges1, edges0_, edges1_, ang_, _, lines0, lines1, _, _ = tls.seperateRoute(routes___)
    endT0 = time.time()
    print('Route num:',len(ang_),'='*5,'Time:',endT0 - startT,'s')
    # tls.saveResult()
    
    ## In[1-1]
    # with open(dirName + routeFile + '_ang_len_lines0_And_lines1_.pkl','rb') as f: 
    #     ang_, len_, lines0, lines1, lines0_, lines1_ = pickle.load(f)
    # # In[2]
    # # l0 = np.array(lines0_)[:]; l1 = np.array(lines1_)[:]
    # randInd0 = np.random.randint(0,len(lines0_),3000)
    # randInd1 = np.random.randint(0,len(lines1_),3000)
    # with open(dirName + routeFile + '_randInd0_And_randInd1.pkl','wb') as f: 
    #     pickle.dump([randInd0,randInd1],f)
    # l0 = np.array(lines0_)[randInd0]; l1 = np.array(lines1_)[randInd1]
    # endT0 = time.time()
    # neuronvis = tls.renderLines(l0,l1)
    # endT1 = time.time()
    # print('Route num:',len(l0)+len(l1),'='*5,'Time:',endT1 - endT0,'s')
    
    # if len(l0)+len(l1) <= 7000:
    #     neuronvis.render.run()
    #     neuronvis.render.savepng(dirName+routeFile+'_.png')
    # neuronvis.render.closeWindow()
    
    ## In[2-1]
    randInd0 = np.random.randint(0,len(edges0_),3000)
    randInd1 = np.random.randint(0,len(edges1_),3000)
    e0 = list(np.array(edges0_)[randInd0])
    e1 = list(np.array(edges1_)[randInd1])
    neuronvis = tls.renderEdges(edges0 = edges0, edges1 = edges1,\
                                pngName = nId, lineWidth = 2, axis_ = False)
    # neuronvis.render.run()
    # neuronvis.render.savepng(dirName+routeFile+'_/'+nId+'_.png')
    neuronvis.render.closeWindow()
