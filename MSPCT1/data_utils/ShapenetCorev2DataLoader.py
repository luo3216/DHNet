import os
from glob import glob

import h5py
import numpy as np
from torch.utils.data import Dataset


def pc_normalize(pc):
    centroid = np.mean(pc, axis=0)
    pc = pc - centroid
    m = np.max(np.sqrt(np.sum(pc**2, axis=1)))
    pc = pc / m
    return pc

class ShapenetCorev2DataLoader(Dataset):
    def __init__(self, root, dataset_name='shapenetcorev2', num_points=1024, split='train'):

        assert dataset_name.lower() in ['shapenetcorev2']
        assert num_points <= 2048
        self.split = split

        self.root = os.path.join(root, dataset_name + '_' + '*hdf5_2048')

        self.path_h5py_all = []
        self.path_name_all = []
        self.path_file_all = []

        if self.split in ['train', 'trainval', 'val']:
            self.get_path('train')

        if self.split in ['test', 'all']:
            self.get_path('test')

        self.path_h5py_all.sort()
        if(self.split == 'train'):
            temp = self.path_h5py_all[1]
            self.path_h5py_all[1] = self.path_h5py_all[2]
            self.path_h5py_all[2] = self.path_h5py_all[3]
            self.path_h5py_all[3] = self.path_h5py_all[4]
            self.path_h5py_all[4] = self.path_h5py_all[5]
            self.path_h5py_all[5] = self.path_h5py_all[6]
            self.path_h5py_all[6] = self.path_h5py_all[7]
            self.path_h5py_all[7] = self.path_h5py_all[8]
            self.path_h5py_all[8] = self.path_h5py_all[9]
            self.path_h5py_all[9] = temp

        data, label, seg = self.load_h5py(self.path_h5py_all)


        self.data = np.concatenate(data, axis=0)
        self.data1 = [self.data[i, :, :] for i in range(0, len(self.data))]
        self.label = np.concatenate(label, axis=0)
        self.label1 = [self.label[i] for i in range(0, len(self.label))]

    def get_path(self, type):
        path_h5py = os.path.join(self.root, '*%s*.h5'%type)
        # path_h5py = '/home/zhaohaoze/point/biye/voerall_pct/shapenetcorev2_*hdf5_2048/*train*.h5'
        self.path_h5py_all += glob(path_h5py)
        # if self.load_name:
        #     path_json = os.path.join(self.root, '%s*_id2name.json'%type)
        #     self.path_name_all += glob(path_json)
        # if self.load_file:
        #     path_json = os.path.join(self.root, '%s*_id2file.json'%type)
        #     self.path_file_all += glob(path_json)
        return

    def load_h5py(self, path):
        all_data = []
        all_label = []
        all_seg = []
        for h5_name in path:
            f = h5py.File(h5_name, 'r+')
            data = f['data'][:].astype('float32')
            label = f['label'][:].astype('int64')
            # if self.segmentation:
            #     seg = f['seg'][:].astype('int64')
            f.close()
            all_data.append(data)
            all_label.append(label)
            # if self.segmentation:
            #     all_seg.append(seg)
        return all_data, all_label, all_seg

    def __len__(self):
        return len(self.data1)

    def _get_item(self, index):

        point_set, label = self.data1[index], self.label1[index]
        point_set = pc_normalize(point_set)

        return point_set, label[0]

    def __getitem__(self, index):
        return self._get_item(index)


