import os.path
import sys,re
sys.path.append(r'../neuronVis')
from swc import *
from brain_area import BrainArea as BA

from database import database
from info import *
from mergearea import *
import pickle
from multiprocessing import Pool
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm
import matplotlib as mpl
import seaborn as sns
import numpy as np
from tqdm import tqdm
from sklearn.decomposition import PCA
from sklearn import preprocessing


ba = BA()

class Figure():

    def __init__(self):
        self.title= ''
        self.savepath= '../figures'
        self.brainArea = ''
        self.datapath = ''
        self.title = ''
        self.colorRange = []
        self.color = ''
        self.figname = ''

    @property
    def axis_path(self):
        axis = {'CA1': r'../data_base/axis/axis100/SUB_UID502.right.axis.csv',
                'SUB': r'../data_base/axis/axis100/CA1_UID382.right.axis.csv',
                'CA2': r'../data_base/axis/axis100/CA2_UID423.right.axis.csv',
                'CA3': r'../data_base/axis/axis100/CA3_UID463.right.axis.csv',
                'DG': r'../data_base/axis/axis100/DG_UID726.right.axis.csv',
                'HIP': r'../data_base/axis/axis100/HIP_UID1080.right.axis.csv',
                'ProS': r'../data_base/axis/axis100/ProS_UID484682470.right.axis'
                }
        return axis



    def filter(self,data,ratio=0.05):
        data = data.sort_values(by='Projection_Strength', ascending=False, axis=1)
        num = data.iloc[0, 0]
        check_num = num * ratio
        drop_list = []

        for colunm in data:
            if data[colunm]['Projection_Strength'] < check_num:
                drop_list.append(colunm)
        for i in drop_list:
            data.drop(i, axis=1, inplace=True)
        return data

    def terminal_cable_concat(self,neuron_id):
        u = unit(neuron_id)
        path1 = r'../data_base/terminalCounts_CA1axis'
        path2 = r'../data_base/cableLength_CA1axis'
        # data1 = load_pkl(os.path.join(path1,'%s.pkl'%neuron_id))
        # data2 = load_pkl(os.path.join(path2,'%s.pkl'%neuron_id))
        data1 = u.dataFillter(dir=path1)
        data2 = u.dataFillter(dir=path2)
        data1 = data1.T
        data1.columns = ['terminal']
        data2 = data2.T
        data2.columns = ['cable']
        concat_list = [data1, data2]
        data = pd.concat(concat_list, axis=1)

        return data

    def get_data_axis(self,axis='CA1',type='terminal'):
        if type == 'terminal':
            concat_list = []
            for neuron_id in nt.All_neuron_ids:
                u = unit(neuron_id)
                file_path = u.axis_path[axis]
                axis_data = pd.read_csv(file_path)
                data1 = u.get_axon_terminals_index_along_axis(axis_data, axis)
                if data1 is not None:
                    data1.insert(loc=len(data1.columns), column='count', value=1)
                    # data1.drop(columns='IpsiContra', inplace=True)
                    concat_list.append(data1)
            data = pd.concat(concat_list)
            data = data.groupby('axis_indexes').sum()
            save_path = os.path.join(r'../data_base',''.join((axis,'_',type,'Counts_axis.pkl')))
            save_pkl(data,save_path)
        if type == 'cable':
            concat_list = []
            for neuron_id in nt.All_neuron_ids:
                u = unit(neuron_id)
                file_path = u.axis_path[axis]
                axis_data = pd.read_csv(file_path)
                data1 = u.get_axon_cable_length_along_axis(axis_data,axis)
                if data1 is not None:
                    # data1.drop(columns='IpsiContra', inplace=True)
                    concat_list.append(data1)
            data = pd.concat(concat_list)
            data = data.groupby('axis_indexes').sum()
            save_path = os.path.join(r'../data_base', ''.join((axis, '_', type, 'Length_axis.pkl')))
            save_pkl(data, save_path)

    def get_csv(self,type='terminalCounts'):
        concat_list = []
        for neuron_id in nt.All_neuron_ids:
            u = unit(neuron_id)
            dir_path = os.path.join(r'../data_base', ''.join((type, '_axis')))
            data = u.dataFillter(dir=dir_path)
            concat_list.append(data)
        data = pd.concat(concat_list)
        data = data.fillna(0)
        for i in list(data.columns):
            Max = np.max(data[i])
            Min = np.min(data[i])
            data[i] = (data[i] - Min) / (Max - Min)
        save_dir = os.path.join(r'../CSVdata', self.brainArea)
        save_path = os.path.join(save_dir, ''.join((type,'.csv')))
        if not os.path.exists(save_dir):
            os.mkdir(save_dir)
            data.to_csv(save_path)
            print(''.join(('%s has established'%self.brainArea,'\n',type,'.csv has been saved')))
        else:
            data.to_csv(save_path)
            print(''.join((type, '.csv has been saved')))

    def get_projection_csv(self):
        df_list = []
        for neuron_id in tqdm(nt.All_neuron_ids):
            data = self.terminal_cable_concat(neuron_id)
            col_name = []
            for i in data.T:
                col_name.append(i)
            data.fillna(0, inplace=True)
            data = preprocessing.scale(data)
            pca = PCA(n_components=1)
            pca.fit(data)
            data = pca.transform(data)
            data = pd.DataFrame(data, index=col_name, columns=['Projection_Strength'])
            #data = data.abs()
            #data = data.sort_values(by='Projection_Strength', ascending=False)
            data = data.T
            data.index = [neuron_id]
            df_list.append(data)
        data = pd.concat(df_list)
        plus = abs(int(data.min().min())) + 1
        data = data + plus
        data.fillna(0, inplace=True)

        save_dir = os.path.join(r'../CSVdata',self.brainArea)
        save_path = os.path.join(save_dir, 'pca_projection.csv')
        self.datapath = save_path
        if not os.path.exists(save_dir) and not os.path.exists(save_path):
            os.mkdir(save_dir)
            data.to_csv(save_path)
            print('%s has established\npca_projection.csv has been saved'%self.brainArea)
        if os.path.exists(save_dir) and not os.path.exists(save_path):
            data.to_csv(save_path)
            print('pca_projection.csv has been saved in %s'%self.brainArea)
        if os.path.exists(save_dir) and os.path.exists(save_path):
            print('pca_projection.csv existed')

    def show_cluster_method(self):
        list1 = ['braycurtis', 'cnberra', 'chebyshev','cityblock', 'correlation', 'cosine', 'dice',
        'euclidean', 'hamming', 'jaccard', 'jensenshannon', 'kulsinski', 'kulczynski1', 'mahalanobis',
        'matching', 'minkowski', 'rogerstanimoto', 'russellrao', 'seuclidean', 'sokalmichener', 'sokalsneath', 'sqeuclidean', 'yule']
        for i in list1:
            print(i)

    #def show_color_list(self):


    def correlations_heatmap(self,cluster='euclidean'):
        print(sns.__version__)
        plt.close()
        data = pd.read_csv(self.datapath, index_col=0)
        plt.figure(figsize=(24, 16))
        sns.set(font="Arial", font_scale=0.7, rc={"axes.labelcolor": "black", "text.color": "black"})
        sns.clustermap(data.corr(method='pearson'), cmap=plt.get_cmap('coolwarm'), col_cluster=True, row_cluster=True,
                       vmin=self.colorRange[0], vmax=self.colorRange[1],
                       cbar_pos=(0.99, .09, 0.02, 0.71), metric=cluster)

        savepath = os.path.join(self.savepath,self.brainArea,self.figname)
        plt.savefig(savepath,dpi=300)
        #map.invert_yaxis()



    def cluster_heatmap(self,cluster='sqeuclidean',save=False,clc='coolwarm',method='ward',col_cluster=True,row_cluster=True):
        data = pd.read_csv(self.datapath, index_col=0)
        data = data.T
        sns.set(font="Arial", font_scale=1.5, rc={"axes.labelcolor": "black", "text.color": "black"})
        sns.clustermap(data, col_cluster=col_cluster,row_cluster=row_cluster,
                       cbar_pos=(0.02, 0.7, 0.05, 0.18),
                       metric=cluster,
                       method=method,
                       cmap=plt.get_cmap(clc))
        if save:
            figname=self.figname+'.png'
            savepath = os.path.join(self.savepath,self.brainArea,figname)
            plt.savefig(savepath, dpi=200)
        #plt.rcParams['figure.figsize'] = (20, 15)
        #plt.title(self.title, fontsize=30)r

    def unique_projection_pattern(self, ctx = [],threshold=0):
        data = pd.read_csv(self.datapath, index_col=0)
        if not len(ctx):
            ctx = data.columns
        else:
            ctx = ctx
        data = data[ctx]
        # set mask，用来剔除没有所有值均没达到threshold的列
        mask = data > threshold
        mask = mask.loc[:, mask.sum() > 0]
        data = data.loc[:, mask.columns]

        # get projection group
        group = mask.groupby(mask.columns.to_list(), as_index=False)
        patterns = group.aggregate(np.count_nonzero)
        '''
        np.count_nonzero()是用于统计矩阵中非零元素的个数

        '''
        colunms = patterns.columns.to_list()
        colunms[-1] = 'pattern_region_number'
        patterns.columns = colunms

        # get mean projection intensity and count
        i = 0
        for v in group.groups.values():
            patterns.iloc[i, 0:-1] = data.loc[v].mean()
            # 计算每种投射方式中各脑区的平均强度
            i += 1
        patterns['pattern_region_number'] = [sum(v) for v in group.groups.keys()]
        patterns['neuron_count'] = [len(v) for v in group.groups.values()]
        patterns['file_names'] = [list(v) for v in group.groups.values()]
        pattern = patterns.sort_values('neuron_count', ascending=False)
        pattern.drop(index=0, inplace=True)

        save_dir = r'../CSVdata/'+self.brainArea+'/'+ self.figname +' dot pattern.csv'
        pattern.to_csv(save_dir)
        return pattern

    def binary_projection_pattern(self,ctx=[], threshold=0):
        data = pd.read_csv(self.datapath, index_col=0)
        if not len(ctx):
            ctx = data.columns
        else:
            ctx = ctx
        data = data[ctx]
        mask = data > threshold
        group = mask.groupby(mask.columns.to_list(), as_index=False)
        list1 = []
        for i in group.groups.keys():
            list1.append(list(i))
        patterns = pd.DataFrame(list1, columns=data.columns)

        for index in patterns.index:
            for column in patterns.columns:
                if patterns.loc[index][column]:
                    patterns[column][index] = 1
                else:
                    patterns[column][index] = 0
        patterns['pattern_region_number'] = [sum(v) for v in group.groups.keys()]
        patterns['neuron_count'] = [len(v) for v in group.groups.values()]
        patterns = patterns.sort_values('neuron_count', ascending=False)
        length = len(patterns.index)+1
        index_list = list(range(1, length))
        patterns.index = index_list
        save_dir = r'../CSVdata/'+self.brainArea+'/'+ self.figname +'binary dot pattern.csv'
        patterns.to_csv(save_dir)
        return patterns

    def norm_processing(self,data):
        data = data.loc[:, data.sum() > 0]
        # data.sum()>0
        data = data / data.max()
        return data

    def add_right_cax(self,ax, pad, width):
        '''
        在一个ax右边追加与之等高的cax.
        pad是cax与ax的间距.
        width是cax的宽度.
        '''
        axpos = ax.get_position()
        caxpos = mpl.transforms.Bbox.from_extents(
            axpos.x1 + pad,
            axpos.y0,
            axpos.x1 + pad + width,
            axpos.y1
        )
        cax = ax.figure.add_axes(caxpos)

        return cax


    def dot_plot(self,ctx = [],top=10,binary=False):
        if binary==False and ctx==[]:
            Error='ctx cannot be empty'
            return Error

        if binary:
            pattern = self.binary_projection_pattern(ctx=ctx)
        else:
            pattern = self.unique_projection_pattern(ctx=ctx)
        #save_path = os.path.join(self.savepath,self.brainArea,'dot plot.png')
        bar_map = pattern.iloc[0:top, -1:]

        point_map = self.norm_processing(pattern.iloc[0:top, 0:-2])
        sns.set(style='ticks')
        unit = 10
        fig = plt.figure(figsize=(1.5*unit, unit))  # figsize=(宽, 高)
        grid = plt.GridSpec(6, 1, wspace=0.5, hspace=0)  # c plt.GridSpec(5, 1)创建5×1的子图
        width = 0.8
        ax1 = plt.subplot(grid[0, 0])
        ax1.bar(np.arange(bar_map.shape[0] - width / 2),  # np.arange()函数一个参数时，参数值为终点，起点取默认值0，步长取默认值1
                bar_map.neuron_count,
                width,
                color=plt.cm.tab20(np.arange(bar_map.shape[0])), )
        ax2 = plt.subplot(grid[1:5, 0], sharex=ax1)
        if binary:
            for i in range(0,point_map.shape[0]):
                ax2.scatter(
                    np.full(point_map.shape[1], i),
                    # x坐标 # np.full（）用于对数组进行填充，np.full(a,i)用i去填一个a个元素的数组，np.full((a,b),i)用ai去填一个a×b的矩阵
                    np.arange(0,point_map.shape[1]),  # y坐标
                    s=400,  # 散点面积
                    # alpha=pintsMap.iloc[i]/barMap.iloc[i].projectionNumber,
                    edgecolors='#000000',
                    #color=plt.cm.YlGnBu(point_map.iloc[i].tolist()),
                    color=plt.cm.binary(point_map.iloc[i].tolist()),
                    #color=plt.cm.RdPu(point_map.iloc[i].tolist())
                    # color=(pintsMap.iloc[i]>0).map(projectioncolor),#'#ffffff',
                    marker='o',
                    linewidths=1)
        else:
            for i in range(0,point_map.shape[0]):
                ax2.scatter(
                    np.full(point_map.shape[1], i),
                    # x坐标 # np.full（）用于对数组进行填充，np.full(a,i)用i去填一个a个元素的数组，np.full((a,b),i)用ai去填一个a×b的矩阵
                    np.arange(0,point_map.shape[1]),  # y坐标
                    s=400,  # 散点面积
                    # alpha=pintsMap.iloc[i]/barMap.iloc[i].projectionNumber,
                    edgecolors='#000000',
                    color=plt.cm.YlGnBu(point_map.iloc[i].tolist()),
                    #color=plt.cm.RdPu(point_map.iloc[i].tolist())
                    marker='o',
                    linewidths=1)
            # ax.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        ax2.spines['bottom'].set_visible(False)
        ax2.spines['left'].set_visible(False)

        plt.yticks(np.arange(0, point_map.shape[1]), point_map.columns)
        plt.xticks(np.arange(bar_map.shape[0]), np.arange(bar_map.shape[0]))  # plt.xticks(刻标，对应的标签)

        #cmap = mpl.cm.YlGnBu
        cmap = mpl.cm.binary
        norm = mpl.colors.Normalize(vmin=0, vmax=2)
        im = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        locator = mpl.ticker.MultipleLocator(0.2)
        formatter = mpl.ticker.StrMethodFormatter('{x:.1f}')
        #取消注释添加colorbar
        #cax = self.add_right_cax(ax2, pad=0.02, width=0.02)
        #fig.colorbar(im, cax=cax,ticks=locator, format=formatter)
        save_path = os.path.join(self.savepath, self.brainArea, self.figname)
        plt.savefig(save_path,dpi=100)

    def get_projection_along_axis(self,axis='CA1'):
        '''
        get projection along certain axis according to 'CA1_cableLength_axis.pkl' and save it to csv file
        '''
        save_path = os.path.join(r'../CSVdata/RE',''.join(('projection_along_',axis,'axis.csv')))

        if not os.path.exists(save_path):
            result1 = load_pkl(os.path.join(r'../data_base',''.join((axis,'_terminalCounts_axis.pkl'))))
            result2 = load_pkl(os.path.join(r'../data_base',''.join((axis,'_cableLength_axis.pkl'))))

            result = pd.concat([result1, result2], axis=1)
            result.fillna(0, inplace=True)
            data = preprocessing.scale(result)
            pca = PCA(n_components=1)
            pca.fit(data)
            data = pca.transform(data)
            data = pd.DataFrame(data, index=result.index, columns=['projection'])
            data = data + int(abs(data.min())) + 1
            data[' '.join((axis,'axis'))] = data.index
            data.to_csv(save_path)
            print(' '.join(('projection along',axis, 'axis.csv has been saved')))
        else:
            print(' '.join(('projection along',axis, 'axis.csv is existed')))

    def get_axis_csv(self,axis='CA1',type='terminal'):
        if type == 'terminal':
            file_path = os.path.join(r'../data_base',''.join((axis,'_',type,'Counts_axis.pkl')))
            save_path = os.path.join(r'../CSVdata/RE', ''.join((type,'_along_', axis, 'axis.csv')))
        if type == 'cable':
            file_path = os.path.join(r'../data_base', ''.join((axis, '_', type, 'Length_axis.pkl')))
            save_path = os.path.join(r'../CSVdata/RE', ''.join((type,'_along_', axis, 'axis.csv')))
        data = load_pkl(file_path)
        data[' '.join((axis, 'axis'))] = data.index
        data.to_csv(save_path)
        print(' '.join((type,' along', axis, 'axis.csv has been saved')))




    def line_plot(self,datapath,style="ticks",font_scale=1.5):
        '''
        plot line plot according to data along certain axis
        just pass the filepath of the data to this function
        '''
        filename = os.path.basename(datapath)
        type = re.findall(r'(.*)_along_.*',filename)[0]
        axis = re.findall(r'.*_along_(.*)axis',filename)[0]
        x = ' '.join((axis,'axis'))
        if type == 'cable':
            data = pd.read_csv(datapath)
            y = ' '.join((type, 'Length'))
            data.rename(columns={'cable_length': y}, inplace=True)
        if type == 'terminal':
            data = pd.read_csv(datapath)
            y = ' '.join((type, 'counts'))
            data.rename(columns={'count': y}, inplace=True)
        if type == 'projection':
            data = pd.read_csv(datapath)
            y = 'projection'
            data.rename(columns={'projection': y}, inplace=True)

        #name = ' '.join((y,'along',axis,'axis.png'))
        #sns.set(font_scale=1.5)
        g = sns.relplot(x=x, y=y, data=data,
                        kind='line',
                        errorbar=None,  # 关闭置信区间
                        )
        g.fig.set_size_inches(10, 8)
        sns.set(style=style, font_scale=font_scale)
        save_path = os.path.join(self.savepath, self.brainArea, self.savename)
        plt.savefig(save_path)
        plt.show()

    def show_brain_region(self,regions={}):
        '''
        send dict to this function which format is:{'obj acronym':'color',......}
        '''
        root_file = r'../data_base/allobj/997.obj'
        root = generate_go_ba(root_file, o=0.06, c="grey")
        obj_list = [root]
        for region in regions:
            obj_file = ba.search_brain_area_obj(id_PixelValue = region)[-1]
            obj = generate_go_ba(obj_file, o=0.06, c=regions[region])
            obj_list.append(obj)
        layout = generate_go_layout(title="Brain Region", eye_from="top")

        fig = go.Figure(data=obj_list, layout=layout)
        fig.show()