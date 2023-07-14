import os
import pickle
import pandas as pd
from database import database
from Ntype import neuron_type
db = database()
nt = neuron_type()

pickle_path = r"D:\hip-bak\data_base\terminal_counts_in_IpsiContra_latest_BAs1\1_025.pkl"
f = open(pickle_path, 'rb')
data = pickle.load(f)
data = pd.DataFrame(data)
data = data.T
for neuron_id in nt.All_neuron_ids:
    pickle_path2 = os.path.join(db.root_db_path,'terminal_counts_in_IpsiContra_latest_BAs1','%s.pkl'%neuron_id)
    print('%s loaded'%neuron_id)
    f = open(pickle_path2, 'rb')
    data_add = pickle.load(f)
    data_add = pd.DataFrame(data_add)
    data_add = data_add.T
    for area_add in data_add.index:
    # count = len(data)
        if area_add in data.index:
            new_num_ipsi = data.loc[area_add, 'ipsi'] + data_add.loc[area_add, 'ipsi']
            new_num_contra = data.loc[area_add, 'contra'] + data_add.loc[area_add, 'contra']
            data.loc[area_add, 'ipsi'] = new_num_ipsi
            data.loc[area_add, 'contra'] = new_num_contra
            print('data changed')

        else:
            data_append = data_add.loc[area_add]
            data = data.append(data_append)
            print('new data added')





print(data)
data.to_excel('data.xlsx')
print('excel has been saved')