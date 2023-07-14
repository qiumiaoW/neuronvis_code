import os
from swc import *
from database import database
from practice import *
import math
db = database()
s = Swc()

neuron_id = '1_025'
swc_path = os.path.join(db.root_rawdata_path, '%s.swc' % neuron_id)
f = open(swc_path, "r")
i = 0
data = []
for line in f:
    if line[0] == "#":
        pass
    else:
        record = line.split(" ")
        if len(record) >= 7:
            data.append([int(record[0]), int(record[1]), float(record[2]), float(record[3]), float(record[4]),
                             float(record[5]), int(record[6])])
            # self.data用于暂时储存从swc文件中读取的每行的数据的列表，其中包含了由每一行的每列元素共同组成的小列表
            i += 1
f.close()

branch_list = []
for record in data:
    branch_list.append([record[0], record[6]])
    if record[6] != -1:
        branch_list[record[6] - 1].append(record[0])


data_branch_list = []
cable = SWC(data,data_branch_list,branch_list)
a = cable.generate_branches()
print(a[2])
cable_length = []
del a[0]
for b in a:
    dist = []
    i = len(b)
    while True:
        if i!=1:
            distnum = math.sqrt((b[i-1][2]-b[i-2][2])**2+(b[i-1][3]-b[i-2][3])**2+(b[i-1][4]-b[i-2][4])**2)
            dist.append(distnum)
            i=i-1
        else:
            break
    length = sum(dist)
    cable_length.append(length)
save_dir = os.path.join(db.root_db_path,'practice')
os.mkdir(save_dir)
save_path = os.path.join(save_dir,'length.pkl')
save_pkl(cable_length,save_path)






