import IONData
import nrrd

iondata = IONData.IONData()
res,annotationPath= iondata.getAnnotation()
resCLA,claPath=iondata.getFileFromServer('structure_583_CLA.nrrd')
resISO,isoPath=iondata.getFileFromServer('structure_315_ISO.nrrd')
resBoundary,boundaryPath=iondata.getFileFromServer('isocortex_boundary_10.nrrd')
if res and resCLA and resISO and resBoundary:
	print(annotationPath,claPath,isoPath,boundaryPath,'downloaded!')

annotation,annoHeader = nrrd.read(annotationPath,index_order='F')
mask_CLA,CLAHeader = nrrd.read(claPath,index_order='F')
mask_Isocortex,IsocortexHeader = nrrd.read(isoPath,index_order='F')
boundary,boundaryHeader = nrrd.read(boundaryPath,index_order='F')

