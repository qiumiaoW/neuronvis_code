import sys,copy,os

sys.path.append(r"../neuronVis")
# print(sys.path)
import BrainRegion
import IONData
import nrrd,json,random

import json,GeometryAdapter
import Visual as nv

br = BrainRegion.BrainRegion()
br.praseJson()

iondata =IONData.IONData()
res = iondata.getAnnotation()
annotation,header = nrrd.read(res[1],index_order='F')



neuronvis = nv.neuronVis()

ga = GeometryAdapter.GeometryAdapter()

ga.geometry.drawModel='points'
neuronvis.render.setPointSize(10)

with open("../resource/inject.json") as jsonfile:
    pointjson=json.load(jsonfile)
    # print(json[0])
    index=0
    for p in pointjson:
        ga.geometry.addPoint([-1000*float(p['B'])+5472,1000*float(p['D']),float(p['L'])*1000+5700],[random.random()+0.5,random.random()+0.5,random.random()+0.5])
        ga.geometry.addIndex(index)
        index+=1
        x = int((-1000*float(p['B'])+5472)/10)
        y = int(1000*float(p['D'])/10)
        z=int((float(p['L'])*1000+5700)/10)
        regionid = annotation[x,y,z]
        subbr= br.getRegion(id=regionid)
        if subbr:
            p['region']=subbr.name
        else:
            p['region']='none'
with open("../resource/injectout.json","w") as f:
    json.dump(pointjson,f)
neuronvis.render.addGeometry(ga.geometry)
neuronvis.render.run()
subbr= br.getRegion(id=997)