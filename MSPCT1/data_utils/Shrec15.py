import os

import h5py
import numpy as np
from torch.utils.data import Dataset

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

def download():
    pass


def load_Shrec15_data(partition):
    download()
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    all_data = []
    all_label = []
    if partition == 'train':
        h5_name = BASE_DIR + '/data/h5_files/shrec15/' + partition + 'ing_objectdataset.h5'
    else:
        h5_name = BASE_DIR + '/data/h5_files/shrec15/' + partition + '_objectdataset.h5'
    f = h5py.File(h5_name, mode="r")
    data = f['data'][:].astype('float32')
    label = f['label'][:].astype('int64')
    f.close()
    all_data.append(data)
    all_label.append(label)
    all_data = np.concatenate(all_data, axis=0)
    all_label = np.concatenate(all_label, axis=0)
    all_label = all_label.T[0]
    return all_data, all_label


def translate_pointcloud(pc):
    xyz1 = np.random.uniform(low=2./3, high=3./2, size=[3])
    xyz2 = np.random.uniform(low=-0.2, high=0.2, size=[3])

    translated_pc = np.add(np.multiply(pc, xyz1), xyz2).astype('float32')
    return translated_pc

class Shrec15(Dataset):
    def __init__(self, num_points, partition='train'):
        self.data, self.label = load_Shrec15_data(partition)
        self.num_points = num_points
        self.partition = partition

    def __getitem__(self, item):
        pc = self.data[item][:self.num_points]
        label = self.label[item]
        if self.partition == 'train':
            pc = translate_pointcloud(pc)
            np.random.shuffle(pc)
        return pc, label

    def __len__(self):
        return self.data.shape[0]

if __name__ == '__main__':
    train = Shrec15(1024)
    test = Shrec15(1024, 'test')
    for data, label in train:
        print(data.shape)
        print(label)
