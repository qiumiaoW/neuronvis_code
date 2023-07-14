import os,re,shutil
from swc import *
from brain_area import BrainArea as BA
from unit import *
from Ntype import neuron_type
from database import database
from info import *
ba = BA()
nt = neuron_type()
db = database()

'''
get mouseID from file path, change swc filename from neuron.swc to mouse_neuron.swc(ID)
'''
def renameSwc(file_path):
   file_list = os.listdir(file_path)
   mouse_id = re.findall('.*/data/(.*)/.*',file_path)
   for i in file_list:
      neuron_id =re.findall("(.*)", i)
      new_name = mouse_id + '_' + neuron_id[0]
      old_name=i
      old_filepath = os.path.join(file_path, old_name)
      new_filepath = os.path.join(file_path, new_name)
      os.rename(old_filepath, new_filepath)

'''
get ID(mouse_neuron.swc) of neurons which locate in given brain area, 
this process is based on pkl in 'somaloction' files
'''
def getNeuronid(brainarea):
   all_area_dct = {}
   for neuron_id in nt.All_neuron_ids:
      area_list = []
      pickle_path = os.path.join(db.root_db_path, 'somalocation', '%s.pkl'%neuron_id)
      f = open(pickle_path, 'rb')
      data = pickle.load(f)
      for i in data:
         area_list.append(i[1])
      all_area_dct[neuron_id] = area_list

   Neuron_list = []
   for key in all_area_dct:
      list = all_area_dct[key]
      if brainarea in list:
         Neuron_list.append(key)

   return Neuron_list


'''
search files in ../rawData, save files in ../data_in_area/
'''
def saveSelectedfiles(brainarea):
   base_dir = r'../data_in_area'
   if not os.path.exists(base_dir):
      os.mkdir(base_dir)
   save_dir = os.path.join(base_dir,brainarea)
   if not os.path.exists(save_dir):
      os.mkdir(save_dir)
   else:
      print('save %s neurons to %s folder'%(brainarea, brainarea))

   s_path = r'../rawData'
   Neuron_list = getNeuronid(brainarea)
   for i in Neuron_list:
      s_file = os.path.join(s_path,'%s.swc'%i)
      t_file = os.path.join(save_dir,'%s.swc'%i)
      shutil.copyfile(s_file, t_file)
      print('%s has saved'%i)

