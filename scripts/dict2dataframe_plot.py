import pickle
import pandas as pd
pickle_path = r"D:\hip-bak\data_base\terminal_counts_in_IpsiContra_latest_BAs1\1_025.pkl"
f = open(pickle_path, 'rb')
data = pickle.load(f)
print(data)
df = pd.DataFrame(data)
df = df.T
# 或者使用DataFrame.transpose()进行转制，效果一样
print(df)
print(type())