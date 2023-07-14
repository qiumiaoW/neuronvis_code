import ants
import numpy as np
from PIL import Image
from copy import copy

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

def registration():
    for i in range(1, 29):
        print(i)

        gene_atlas_coronal_filename = './gene atlas/coronal_id/coronal_{}.png'.format(i)
        moving_img = ants.image_read(gene_atlas_coronal_filename)

        allen_idx = gene2allen_idx_coronal_v2[i]
        for idx in allen_idx:
            allen_atals_cornal_filename = './gene atlas/coronal_allen_v2/coronal_{}.png'.format(idx)
            fixed_img = ants.image_read(allen_atals_cornal_filename)

            mytx = ants.registration(fixed=fixed_img,
                                     moving=moving_img,
                                     type_of_transform='SyN',
                                     verbose=False)

            ants.image_write(mytx['warpedmovout'], './gene atlas/coronal_warped_v2/coronal_{}.tif'.format(idx))

    for i in range(1, 20):
        print(i)
        gene_atlas_coronal_filename = './gene atlas/sagittal_id/sagittal_{}.png'.format(i)
        moving_img = ants.image_read(gene_atlas_coronal_filename)

        allen_idx = gene2allen_idx_sagittal_v2[i]
        for idx in allen_idx:
            allen_atals_sagittal_filename = './gene atlas/sagittal_allen_v2/sagittal_{}.png'.format(idx)
            fixed_img = ants.image_read(allen_atals_sagittal_filename)

            mytx = ants.registration(fixed=fixed_img,
                                     moving=moving_img,
                                     type_of_transform='SyN',
                                     verbose=False)
            ants.image_write(mytx['warpedmovout'], './gene atlas/sagittal_warped_v2/sagittal_{}.tif'.format(idx))


def registration_v2():
    for i in range(1, 29):
        print(i)

        gene_atlas_coronal_filename = './gene atlas/coronal_id/coronal_{}.png'.format(i)
        moving_img = ants.image_read(gene_atlas_coronal_filename)
        moving_img_np = moving_img.numpy()

        moving_img_np_1 = copy(moving_img_np)
        moving_img_np_1[moving_img_np > 20] = 0
        moving_img_np_1 = ants.from_numpy(moving_img_np_1.astype(np.uint8))

        moving_img_1 = np.logical_and(moving_img_np < 20, moving_img_np > 0)
        moving_img_1_max = np.max(moving_img_1)
        moving_img_1 = moving_img_1.astype(np.uint8)
        moving_img_1 = ants.from_numpy(moving_img_1)


        moving_img_np_2 = copy(moving_img_np)
        moving_img_np_2[moving_img_np < 30] = 0
        moving_img_np_2 = ants.from_numpy(moving_img_np_2.astype(np.uint8))

        moving_img_2 = moving_img_np > 30
        moving_img_2_max = np.max(moving_img_2)
        moving_img_2 = moving_img_2.astype(np.uint8)
        moving_img_2 = ants.from_numpy(moving_img_2)

        allen_idx = gene2allen_idx_coronal_v2[i]
        for idx in allen_idx:
            print(idx)
            allen_atals_cornal_filename = './gene atlas/coronal_allen_v2/coronal_{}.png'.format(idx)
            fixed_img = ants.image_read(allen_atals_cornal_filename)
            fixed_img_np = fixed_img.numpy()
            fixed_img_1 = fixed_img_np == 1
            fixed_img_1 = fixed_img_1.astype(np.uint8)
            fixed_img_1_max = np.max(fixed_img_1)
            fixed_img_1 = ants.from_numpy(fixed_img_1)
            fixed_img_2 = fixed_img_np == 3
            fixed_img_2 = fixed_img_2.astype(np.uint8)
            fixed_img_2_max = np.max(fixed_img_2)
            fixed_img_2 = ants.from_numpy(fixed_img_2)

            if moving_img_1_max > 0 and fixed_img_1_max > 0:
                mytx = ants.registration(fixed=fixed_img_1,
                                         moving=moving_img_1,
                                         type_of_transform='SyNRA',
                                         verbose=False)

                mywarpedimage = ants.apply_transforms(fixed=fixed_img_1,
                                                      moving=moving_img_np_1,
                                                      transformlist=mytx['fwdtransforms'],
                                                      interpolator='nearestNeighbor')

            else:
                mywarpedimage = ants.from_numpy(np.zeros_like(fixed_img_1.numpy()).astype(np.uint8))

            ants.image_write(mywarpedimage, './gene atlas/coronal_warped_v3/coronal_CA1_{}.tif'.format(idx))

            if moving_img_2_max > 0 and fixed_img_2_max > 0:
                mytx = ants.registration(fixed=fixed_img_2,
                                         moving=moving_img_2,
                                         type_of_transform='SyNRA',
                                         verbose=False)

                mywarpedimage = ants.apply_transforms(fixed=fixed_img_2,
                                                      moving=moving_img_np_2,
                                                      transformlist=mytx['fwdtransforms'],
                                                      interpolator='nearestNeighbor')
            else:
                mywarpedimage = ants.from_numpy(np.zeros_like(fixed_img_2.numpy()).astype(np.uint8))

            ants.image_write(mywarpedimage, './gene atlas/coronal_warped_v3/coronal_CA3_DG_{}.tif'.format(idx))

    # for i in range(1, 20):
    #     print(i)
    #     gene_atlas_coronal_filename = './gene atlas/sagittal_id/sagittal_{}.png'.format(i)
    #     moving_img = ants.image_read(gene_atlas_coronal_filename)
    #     moving_img_binary = moving_img.numpy()
    #     moving_img_binary = moving_img_binary > 0
    #     moving_img_binary = moving_img_binary.astype(np.uint8)
    #     moving_img_binary = ants.from_numpy(moving_img_binary)
    #
    #     allen_idx = gene2allen_idx_sagittal_v2[i]
    #     for idx in allen_idx:
    #         allen_atals_sagittal_filename = './gene atlas/sagittal_allen_v2/sagittal_{}.png'.format(idx)
    #         fixed_img = ants.image_read(allen_atals_sagittal_filename)
    #
    #         mytx = ants.registration(fixed=fixed_img,
    #                                  moving=moving_img_binary,
    #                                  type_of_transform='SyNRA',
    #                                  verbose=False)
    #
    #         mywarpedimage = ants.apply_transforms(fixed=fixed_img,
    #                                               moving=moving_img,
    #                                               transformlist=mytx['fwdtransforms'],
    #                                               interpolator='nearestNeighbor')
    #         ants.image_write(mywarpedimage, './gene atlas/sagittal_warped_v2/sagittal_{}.tif'.format(idx))



def test_reg():
    for i in range(1, 2):
        print(i)
        gene_atlas_coronal_filename = './gene atlas/sagittal_id/sagittal_{}.png'.format(i)
        moving_img = ants.image_read(gene_atlas_coronal_filename)
        moving_img_binary = moving_img.numpy()
        moving_img_binary = moving_img_binary > 0
        moving_img_binary = moving_img_binary.astype(np.uint8)
        moving_img_binary = ants.from_numpy(moving_img_binary)

        allen_idx = gene2allen_idx_sagittal_v2[i]
        for idx in allen_idx:
            allen_atals_sagittal_filename = './gene atlas/sagittal_allen_v2/sagittal_{}.png'.format(idx)
            fixed_img = ants.image_read(allen_atals_sagittal_filename)

            mytx = ants.registration(fixed=fixed_img,
                                     moving=moving_img_binary,
                                     type_of_transform='SyN',
                                     verbose=False)
            # ants.image_write(mytx['warpedmovout'], './gene atlas/sagittal_warped_v2/sagittal_{}.tif'.format(idx))

            mywarpedimage = ants.apply_transforms(fixed=fixed_img,
                                                  moving=moving_img,
                                                  transformlist=mytx['fwdtransforms'],
                                                  interpolator='nearestNeighbor')
            ants.image_write(mywarpedimage, './gene atlas/test/sagittal_{}.tif'.format(idx))


if __name__ == "__main__":

    registration_v2()
    # test_reg()

