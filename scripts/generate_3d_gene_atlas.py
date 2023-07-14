import numpy as np
import nrrd
from PIL import Image, ImageOps

id_code = dict()
id_code['CA1d'] = 11
id_code['CA1i'] = 12
id_code['CA1v'] = 13
id_code['CA1vv'] = 14
id_code['CA2'] = 21
id_code['DGi_CA3i'] = 31
id_code['CA3dd'] = 32
id_code['CA3v'] = 33
id_code['DGd_DGpod_CA3d'] = 34
id_code['DGv_DGpov_CA3vv'] = 35
# id_code['SUB_layer1'] = 41
# id_code['SUB_layer2'] = 42
# id_code['SUB_layer3'] = 43
# id_code['SUB_layer4'] = 44

gene2allen_idx_coronal = {1: 615, 2: 625, 3: 635, 4: 645, 5: 655, 6: 665,
                          7: 675, 8: 685, 9: 695, 10: 705, 11: 715, 12: 725,
                          13: 751, 14: 758, 15: 768, 16: 782, 17: 792, 18: 802,
                          19: 812, 20: 822, 21: 832, 22: 842, 23: 855, 24: 865,
                          25: 875, 26: 885, 27: 895, 28: 901}

# gene2allen_idx_coronal_v2 = {1: list(range(615, 625)), 2: list(range(625, 635)),
#                              3: list(range(635, 645)), 4: list(range(645, 655)),
#                              5: list(range(655, 665)), 6: list(range(665, 675)),
#                              7: list(range(675, 685)), 8: list(range(685, 695)),
#                              9: list(range(695, 705)), 10: list(range(705, 715)),
#                              11: list(range(715, 725)), 12: list(range(725, 749)),
#                              13: list(range(749, 759)), 14: list(range(759, 769)),
#                              15: list(range(769, 774)), 16: list(range(774, 784)),
#                              17: list(range(784, 794)), 18: list(range(794, 819)),
#                              19: list(range(819, 829)), 20: list(range(829, 839)),
#                              21: list(range(839, 849)), 22: list(range(849, 859)),
#                              23: list(range(859, 869)), 24: list(range(869, 879)),
#                              25: list(range(879, 885)), 26: list(range(885, 890)),
#                              27: list(range(890, 895)), 28: list(range(895, 901))}
gene2allen_idx_coronal_v2 = {1: list(range(615, 625)), 2: list(range(625, 635)),
                             3: list(range(635, 645)), 4: list(range(645, 655)),
                             5: list(range(655, 665)), 6: list(range(665, 675)),
                             7: list(range(675, 685)), 8: list(range(685, 695)),
                             9: list(range(695, 705)), 10: list(range(705, 715)),
                             11: list(range(715, 725)), 12: list(range(725, 749)),
                             13: list(range(749, 759)), 14: list(range(759, 769)),
                             15: list(range(769, 774)), 16: list(range(774, 784)),
                             17: list(range(784, 784)), 18: [],
                             19: list(range(784, 880)), 20: list(range(880, 882)),
                             21: list(range(882, 884)), 22: list(range(884, 886)),
                             23: list(range(886, 888)), 24: list(range(888, 890)),
                             25: list(range(890, 892)), 26: list(range(892, 894)),
                             27: list(range(894, 896)), 28: list(range(896, 901))}

gene2allen_idx_sagittal = {1: 185, 2: 230, 3: 239, 4: 255, 5: 270, 6: 282,
                          7: 300, 8: 320, 9: 350, 10: 370, 11: 400, 12: 435,
                          13: 460, 14: 475, 15: 490, 16: 510, 17: 525, 18: 535,
                          19: 542, 20: 550}

gene2allen_idx_sagittal_v2 = {1: list(range(174, 217)), 2: list(range(217, 234)),
                              3: list(range(234, 244)), 4: list(range(244, 254)),
                              5: list(range(254, 272)), 6: list(range(272, 291)),
                              7: list(range(291, 309)), 8: list(range(309, 326)),
                              9: list(range(326, 346)), 10: list(range(346, 366)),
                              11: list(range(366, 416)), 12: list(range(416, 436)),
                              13: list(range(436, 455)), 14: list(range(455, 475)),
                              15: list(range(475, 485)), 16: list(range(485, 505)),
                              17: list(range(505, 530)), 18: list(range(530, 543)),
                              19: list(range(543, 550))}

def generate_3d_gene_atlas():
    CA_DG_mask, CA_DG_meta = nrrd.read('./data/structure_CA_DG.nrrd', index_order='F')
    CA_DG_meta.pop('space')
    CA_DG_meta['space dimension'] = 3

    print(CA_DG_meta)
    gene_atlas_3d = np.zeros_like(CA_DG_mask)

    for i in gene2allen_idx_sagittal.keys():
        gene_atlas_2d_filename = './gene atlas/sagittal_warped/sagittal_{}.tif'.format(i)
        gene_atlas_2d = Image.open(gene_atlas_2d_filename)
        gene_atlas_2d = np.array(gene_atlas_2d)
        for v in id_code.values():
            gene_atlas_3d[:, :, 1139 - gene2allen_idx_sagittal[i]] = \
                gene_atlas_3d[:, :, 1139 - gene2allen_idx_sagittal[i]] + np.transpose((gene_atlas_2d == v) * v)

            gene_atlas_3d[:, :, gene2allen_idx_sagittal[i] - 1] = \
                gene_atlas_3d[:, :, gene2allen_idx_sagittal[i] - 1] + np.transpose((gene_atlas_2d == v) * v)

    for i in gene2allen_idx_coronal.keys():
        gene_atlas_2d_filename = './gene atlas/coronal_warped/coronal_{}.tif'.format(i)
        gene_atlas_2d = Image.open(gene_atlas_2d_filename)
        gene_atlas_2d = np.array(gene_atlas_2d)
        for v in id_code.values():
            gene_atlas_3d[gene2allen_idx_coronal[i] - 1, :, :] = \
                gene_atlas_3d[gene2allen_idx_coronal[i] - 1, :, :] + (gene_atlas_2d == v) * v

    nrrd.write('./gene atlas/gene_atlas_3d.nrrd', gene_atlas_3d.astype(np.uint8), header=CA_DG_meta, index_order='F')


def generate_3d_gene_atlas_coronal():
    CA_DG_mask, CA_DG_meta = nrrd.read('./data/structure_CA_DG.nrrd', index_order='F')
    CA_DG_meta.pop('space')
    CA_DG_meta['space dimension'] = 3

    print(CA_DG_meta)
    gene_atlas_3d = np.zeros_like(CA_DG_mask)

    for i in gene2allen_idx_coronal_v2.keys():
        allen_idx = gene2allen_idx_coronal_v2[i]
        for idx in allen_idx:
            gene_atlas_2d_filename = './gene atlas/coronal_warped_v2/coronal_{}.tif'.format(idx)
            gene_atlas_2d = Image.open(gene_atlas_2d_filename)
            gene_atlas_2d = np.array(gene_atlas_2d)
            for v in id_code.values():
                gene_atlas_3d[idx - 1, :, :] = \
                    gene_atlas_3d[idx - 1, :, :] + (gene_atlas_2d == v) * v

    nrrd.write('./gene atlas/gene_atlas_3d_coronal.nrrd', gene_atlas_3d.astype(np.uint8), header=CA_DG_meta, index_order='F')

def generate_3d_gene_atlas_coronal_v2():
    CA_DG_mask, CA_DG_meta = nrrd.read('./data/structure_CA_DG.nrrd', index_order='F')
    CA_DG_meta.pop('space')
    CA_DG_meta['space dimension'] = 3
    gene_atlas_3d = np.zeros_like(CA_DG_mask)

    for i in gene2allen_idx_coronal_v2.keys():
        allen_idx = gene2allen_idx_coronal_v2[i]
        for idx in allen_idx:
            print(idx)
            CA1_2d_filename = './gene atlas/coronal_warped_v3/coronal_CA1_{}.tif'.format(idx)
            CA1_2d = Image.open(CA1_2d_filename)
            CA1_2d = np.array(CA1_2d)
            CA1_2d = CA1_2d * (CA_DG_mask[idx - 1, :, :] == 1)
            CA3_DG_filename = './gene atlas/coronal_warped_v3/coronal_CA3_DG_{}.tif'.format(idx)
            CA3_DG = Image.open(CA3_DG_filename)
            CA3_DG = np.array(CA3_DG)
            CA3_DG = CA3_DG * (CA_DG_mask[idx - 1, :, :] == 3)

            for v in id_code.values():
                temp = (CA1_2d == v) * v
                gene_atlas_3d[idx - 1, :, :] = \
                    gene_atlas_3d[idx - 1, :, :] + (CA1_2d == v) * v

                gene_atlas_3d[idx - 1, :, :] = \
                    gene_atlas_3d[idx - 1, :, :] + (CA3_DG == v) * v

    nrrd.write('./gene atlas/gene_atlas_3d_coronal.nrrd',
               gene_atlas_3d.astype(np.uint8),
               header=CA_DG_meta, index_order='F')

def generate_3d_gene_atlas_sagittal():
    CA_DG_mask, CA_DG_meta = nrrd.read('./data/structure_CA_DG.nrrd', index_order='F')
    CA_DG_meta.pop('space')
    CA_DG_meta['space dimension'] = 3

    print(CA_DG_meta)
    gene_atlas_3d = np.zeros_like(CA_DG_mask)

    for i in gene2allen_idx_sagittal_v2.keys():
        allen_idx = gene2allen_idx_sagittal_v2[i]
        for idx in allen_idx:
            gene_atlas_2d_filename = './gene atlas/sagittal_warped_v2/sagittal_{}.tif'.format(idx)
            gene_atlas_2d = Image.open(gene_atlas_2d_filename)
            gene_atlas_2d = np.array(gene_atlas_2d)
            for v in id_code.values():
                gene_atlas_3d[:, :, 1139 - idx] = \
                    gene_atlas_3d[:, :, 1139 - idx] + np.transpose((gene_atlas_2d == v) * v)

                gene_atlas_3d[:, :, idx - 1] = \
                    gene_atlas_3d[:, :, idx - 1] + np.transpose((gene_atlas_2d == v) * v)

    nrrd.write('./gene atlas/gene_atlas_3d_sagittal.nrrd', gene_atlas_3d.astype(np.uint8), header=CA_DG_meta, index_order='F')



if __name__ == "__main__":
    generate_3d_gene_atlas_coronal_v2()
    # generate_3d_gene_atlas_sagittal()

