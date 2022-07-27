import sys,copy,os
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(_file_name)
sys.path.append(CURRENT_FILE_PATH+"/../neuronVis")

import IONData
import NeuronProcess
if __name__=="__main__":
	import Visual as nv
	import json
	neuronvis = nv.neuronVis(renderModel=1)



	pass