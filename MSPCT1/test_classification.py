




"""
Author: Benny
Date: Nov 2019 cuiheng
"""

import os
import sys
import torch
import numpy as np

import datetime
import logging

from torch.backends import cudnn
from torch.optim.lr_scheduler import CosineAnnealingLR

import provider
import importlib
import shutil
import argparse
import torch.nn as nn

from pathlib import Path
from tqdm import tqdm
from data_utils.ModelNetDataLoader import ModelNetDataLoader
from data_utils.ScanObjectNN import ScanobjectNN
from data_utils.ShapenetCorev2DataLoader import ShapenetCorev2DataLoader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = BASE_DIR
sys.path.append(os.path.join(ROOT_DIR, 'models'))

def parse_args():
    '''PARAMETERS'''
    parser = argparse.ArgumentParser('testing')
    parser.add_argument('--use_cpu', action='store_true', default=False, help='use cpu mode')
    parser.add_argument('--gpu', type=str, default='0', help='specify gpu device')
    parser.add_argument('--batch_size', type=int, default=24, help='batch size in training')
    parser.add_argument('--dim', type=int, default=768, help='feature dim')
    parser.add_argument('--heads', type=int, default=12, help='heads')
    parser.add_argument('--model', default='pointnet_cls', help='model name [default: pointnet_cls]')
    parser.add_argument('--num_category', default=40, type=int, choices=[10, 40],  help='training on ModelNet10/40')
    parser.add_argument('--epoch', default=3, type=int, help='number of epoch in training')
    parser.add_argument('--learning_rate', default=0.01, type=float, help='learning rate in training')
    parser.add_argument('--num_point', type=int, default=1024, help='Point Number')
    parser.add_argument('--optimizer', type=str, default='SGD', help='optimizer for training')
    parser.add_argument('--log_dir', type=str, default=None, help='experiment root')
    parser.add_argument('--decay_rate', type=float, default=1e-4, help='decay rate')
    parser.add_argument('--pool', type=str, default='cls', help='classification', choices=['cls', 'max'])
    parser.add_argument('--use_normals', action='store_true', default=False, help='use normals')
    parser.add_argument('--process_data', action='store_true', default=False, help='save data offline')
    parser.add_argument('--use_uniform_sample', action='store_true', default=False, help='use uniform sampiling')
    parser.add_argument('--dataset', type=str, default='modelnet40', help='choose dataset', choices=['modelnet40', 'scanobjectnn', 'shapenetcorev2'])
    parser.add_argument('--use_pretrain', action='store_true', default=False, help='use pretrained model')
    parser.add_argument('--guass_noise', action='store_true', default=False, help='add guass_noise')
    return parser.parse_args()


def inplace_relu(m):
    classname = m.__class__.__name__
    if classname.find('ReLU') != -1:
        m.inplace=True


def test(args, model, loader, num_class=40):
    mean_correct = []
    class_acc = np.zeros((num_class, 3))
    classifier = model.eval()

    for j, (points, target) in tqdm(enumerate(loader), total=len(loader)):

        if args.guass_noise:
            # add guass_noise, you can specify a specific sigma
            points[:, :, 0:3] = provider.jitter_point_cloud(points[:, :, 0:3])

        if not args.use_cpu:
            points, target = points.cuda(), target.cuda()

        points = points.transpose(2, 1)
        pred, _ = classifier(points)
        pred_choice = pred.data.max(1)[1]

        for cat in np.unique(target.cpu()):
            classacc = pred_choice[target == cat].eq(target[target == cat].long().data).cpu().sum()
            class_acc[cat, 0] += classacc.item() / float(points[target == cat].size()[0])
            class_acc[cat, 1] += 1

        correct = pred_choice.eq(target.long().data).cpu().sum()
        mean_correct.append(correct.item() / float(points.size()[0]))

    class_acc[:, 2] = class_acc[:, 0] / class_acc[:, 1]
    class_acc = np.mean(class_acc[:, 2])
    instance_acc = np.mean(mean_correct)

    return instance_acc, class_acc


def main(args):
    def log_string(str):
        logger.info(str)
        print(str)

    '''HYPER PARAMETER'''
    # os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    '''CREATE DIR'''
    timestr = str(datetime.datetime.now().strftime('%Y-%m-%d_%H-%M'))
    exp_dir = Path('./log/')
    exp_dir.mkdir(exist_ok=True)
    exp_dir = exp_dir.joinpath('classification')
    exp_dir.mkdir(exist_ok=True)
    if args.log_dir is None:
        exp_dir = exp_dir.joinpath(timestr)
    else:
        exp_dir = exp_dir.joinpath(args.log_dir)
    exp_dir.mkdir(exist_ok=True)
    checkpoints_dir = exp_dir.joinpath('checkpoints/')
    checkpoints_dir.mkdir(exist_ok=True)
    log_dir = exp_dir.joinpath('logs/')
    log_dir.mkdir(exist_ok=True)

    '''LOG'''
    args = parse_args()
    logger = logging.getLogger("Model")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler = logging.FileHandler('%s/%s.txt' % (log_dir, args.model))
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    log_string('PARAMETER ...')
    log_string(args)

    '''DATA LOADING'''
    log_string('Load dataset ...')

    if args.dataset == 'modelnet40':
        num_class = 40
        data_path = '/home/zhaohaoze/point/VNPCCL2.0/data/modelnet40_normal_resampled'
        test_dataset = ModelNetDataLoader(root=data_path, args=args, split='test', process_data=args.process_data)
    elif args.dataset == 'scanobjectnn':
        num_class = 15
        test_dataset = ScanobjectNN(partition='test', num_points=1024)
    else:
        NotImplementedError

    testDataLoader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, drop_last=False)

    '''MODEL LOADING'''
    # num_class = args.num_category
    model = importlib.import_module(args.model)
    shutil.copy('./models/%s.py' % args.model, str(exp_dir))
    shutil.copy('models/pct.py', str(exp_dir))
    shutil.copy('./train_classification.py', str(exp_dir))

    # classifier = nn.DataParallel(model.get_model(args, num_class))
    classifier = model.get_model(args, num_class)
    if not args.use_cpu:
        classifier = classifier.cuda()

    checkpoint = torch.load('/home/zhaohaoze/yes/envs/vit/MSPCT1/log/classification/2022-11-06_03-00/checkpoints/best_model.pth')
    classifier.load_state_dict(checkpoint['model_state_dict'])
    log_string('Use trained model')

    with torch.no_grad():
        instance_acc, class_acc = test(args, classifier.eval(), testDataLoader, num_class=num_class)
        log_string('Test Instance Accuracy: %f, Class Accuracy: %f' % (instance_acc, class_acc))




if __name__ == '__main__':
    args = parse_args()
    main(args)
