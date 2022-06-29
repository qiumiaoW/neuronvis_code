import random
import nrrd
import GeometryAdapter
import json
import Visual as nv
import IONData
import BrainRegion
import sys
import copy
import os

sys.path.append(r"../neuronVis")
# print(sys.path)


br = BrainRegion.BrainRegion()
br.praseJson()

iondata = IONData.IONData()
res = iondata.getAnnotation()
annotation, header = nrrd.read(res[1], index_order='F')


# In[1]
# ii_layer = 0  # 0--L23, 1--L4, 2--L5, 3--L6
# ii_region = 0  # 0:7--SS, 8:15--VIS, 9:12--AUD
dirName = "../resource/injectOut"
if not os.path.exists(dirName):
    os.mkdir(dirName)
regionList = ['SSp-n', 'SSp-bfd', 'SSp-ll', 'SSp-m', 'SSp-ul', 'SSp-tr', 'SSp-un', 'SSs',
              'VISal', 'VISam', 'VISl', 'VISp', 'VISpl', 'VISpm', 'VISli', 'VISpor',
              'AUDd', 'AUDp', 'AUDpo', 'AUDv']
injectFileName = ["../resource/inject_L23.json",
                  "../resource/inject_L4.json",
                  "../resource/inject_L5.json",
                  "../resource/inject_L6.json"]
injectOutFileName = [dirName+"/injectout_L23.json",
                     dirName+"/injectout_L4.json",
                     dirName+"/injectout_L5.json",
                     dirName+"/injectout_L6.json"]
for ii_layer in range(len(injectFileName)):
    for ii_region in range(len(regionList)):
        print('\n','-'*8, injectFileName[ii_layer],'-'*4, regionList[ii_region],'-'*8,'\n')
        neuronvis = nv.neuronVis()

        ga = GeometryAdapter.GeometryAdapter()

        ga.geometry.drawModel = 'points'
        neuronvis.render.setPointSize(10)
        with open(injectFileName[ii_layer]) as jsonfile:
            pointjson = json.load(jsonfile)
            # print(json[0])
            index = 0
            for p in pointjson:
                ga.geometry.addPoint([-1000*float(p['B'])+5472, 1000*float(p['D']), float(
                    p['L'])*1000+5700], [random.random()+0.5, random.random()+0.5, random.random()+0.5])
                ga.geometry.addIndex(index)
                index += 1
                x = int((-1000*float(p['B'])+5472)/10)
                y = int(1000*float(p['D'])/10)
                z = int((float(p['L'])*1000+5700)/10)
                regionid = annotation[x, y, z]
                subbr = br.getRegion(id=regionid)
                if subbr:
                    p['region'] = subbr.name
                else:
                    p['region'] = 'none'
        with open(injectOutFileName[ii_layer], "w") as f:
            json.dump(pointjson, f)
        neuronvis.render.addGeometry(ga.geometry)
        neuronvis.addRegion(regionList[ii_region], [0.5, 1.0, 0.5])
        neuronvis.render.setLookAt(eye=(0,-20000,0),center=(0,0,0),up=(-1,0,0)) # dorsal
        # neuronvis.render.setLookAt(eye=(0,0,-20000),center=(0,0,0),up=(-1,0,0)) # left
        # neuronvis.render.setLookAt(eye=(0,0,20000),center=(0,0,0),up=(-1,0,0)) # right
        # neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
        neuronvis.render.runContinue()        
        neuronvis.render.savepng((dirName+'/'+injectFileName[ii_layer][19:-5]+'_'+regionList[ii_region]+'_dorsal.png'))
        
        neuronvis.render.setLookAt(eye=(0,0,-20000),center=(0,0,0),up=(-1,0,0)) # left
        neuronvis.render.runContinue()        
        neuronvis.render.savepng((dirName+'/'+injectFileName[ii_layer][19:-5]+'_'+regionList[ii_region]+'_left.png'))
        
        neuronvis.render.setLookAt(eye=(20000,0,0),center=(0,0,0),up=(0,-1,0)) # posterior
        neuronvis.render.runContinue()        
        neuronvis.render.savepng((dirName+'/'+injectFileName[ii_layer][19:-5]+'_'+regionList[ii_region]+'_posterior.png'))
        
        # neuronvis.render.run()  
        # neuronvis.render.savepng((dirName+'/'+injectFileName[ii_layer][19:-5]+'_'+regionList[ii_region]+'.png'))
        
        neuronvis.render.closeWindow() 
        
# subbr= br.getRegion(id=997)
