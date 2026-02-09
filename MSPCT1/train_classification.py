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
from data_utils.Shrec15 import Shrec15
from data_utils.ShapenetCorev2DataLoader import ShapenetCorev2DataLoader
from data_utils.ShapenetCoreDataLoader import ShapeNetCoreDataLoader


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = BASE_DIR
sys.path.append(os.path.join(ROOT_DIR, 'models'))
# SEED = 10086
# np.random.seed(SEED)
# torch.manual_seed(SEED)
# torch.cuda.manual_seed_all(SEED)

def parse_args():
    '''PARAMETERS'''
    parser = argparse.ArgumentParser('training')
    parser.add_argument('--use_cpu', action='store_true', default=False, help='use cpu mode')
    parser.add_argument('--gpu', type=str, default='0', help='specify gpu device')
    parser.add_argument('--batch_size', type=int, default=24, help='batch size in training')
    parser.add_argument('--dim', type=int, default=768, help='feature dim')
    parser.add_argument('--heads', type=int, default=12, help='heads')
    parser.add_argument('--model', default='pointnet_cls', help='model name [default: pointnet_cls]')
    parser.add_argument('--num_category', default=40, type=int, choices=[10, 40],  help='training on ModelNet10/40')
    parser.add_argument('--epoch', default=200, type=int, help='number of epoch in training')
    parser.add_argument('--learning_rate', default=0.01, type=float, help='learning rate in training')
    parser.add_argument('--num_point', type=int, default=1024, help='Point Number')
    parser.add_argument('--optimizer', type=str, default='SGD', help='optimizer for training')
    parser.add_argument('--log_dir', type=str, default=None, help='experiment root')
    parser.add_argument('--pool', type=str, default='cls', help='classification', choices=['cls', 'max'])
    parser.add_argument('--decay_rate', type=float, default=1e-4, help='decay rate')
    parser.add_argument('--use_normals', action='store_true', default=False, help='use normals')
    parser.add_argument('--process_data', action='store_true', default=False, help='save data offline')
    parser.add_argument('--use_uniform_sample', action='store_true', default=False, help='use uniform sampiling')


    parser.add_argument('--dataset', type=str, default='modelnet40', help='choose dataset', choices=['modelnet40', 'scanobjectnn', 'shapenetcorev2','shrec15','shapenetcore'])
    parser.add_argument('--use_pretrain', action='store_true', default=False, help='use pretrained model')
    return parser.parse_args()


def inplace_relu(m):
    classname = m.__class__.__name__
    if classname.find('ReLU') != -1:
        m.inplace=True


def test(model, loader, num_class=40):
    mean_correct = []
    class_acc = np.zeros((num_class, 3))
    classifier = model.eval()

    for j, (points, target) in tqdm(enumerate(loader), total=len(loader)):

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
        num_class = args.num_category
        data_path = '/home/zhaohaoze/point/VNPCCL2.0/data/modelnet40_normal_resampled'
        train_dataset = ModelNetDataLoader(root=data_path, args=args, split='train', process_data=args.process_data)
        test_dataset = ModelNetDataLoader(root=data_path, args=args, split='test', process_data=args.process_data)
    elif args.dataset == 'modelnet10':
        num_class = 10
        data_path = '/home/zhaohaoze/point/VNPCCL2.0/data/modelnet40_normal_resampled'
        train_dataset = ModelNetDataLoader(root=data_path, args=args, split='train', process_data=args.process_data)
        test_dataset = ModelNetDataLoader(root=data_path, args=args, split='test', process_data=args.process_data)
    elif args.dataset == 'scanobjectnn':
        num_class = 15
        train_dataset = ScanobjectNN(partition='train', num_points=1024)
        test_dataset = ScanobjectNN(partition='test', num_points=1024)
    elif args.dataset == 'shapenetcorev2':
        num_class = 55
        data_path = '/home/zhaohaoze/point/biye/voerall_pct'
        train_dataset = ShapenetCorev2DataLoader(root=data_path, dataset_name=args.dataset, num_points=1024, split='train')
        test_dataset = ShapenetCorev2DataLoader(root=data_path, dataset_name=args.dataset, num_points=1024, split='test')
    elif args.dataset == 'shrec15':
        num_class = 50
        train_dataset = Shrec15(partition='train', num_points=1024)
        test_dataset = Shrec15(partition='test', num_points=1024)
    elif args.dataset == 'shapenetcore':
        num_class = 16
        data_path = '/dataset/shapenetcore_partanno_segmentation_benchmark_v0_normal'
        train_dataset = ShapeNetCoreDataLoader(root=data_path, args=args, split='train',num_point = args.num_point)
        test_dataset = ShapeNetCoreDataLoader(root=data_path, args=args, split='test')
    else:
        NotImplementedError

    trainDataLoader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    testDataLoader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=False)

    '''MODEL LOADING'''
    # num_class = args.num_category
    model = importlib.import_module(args.model)
    shutil.copy('./models/%s.py' % args.model, str(exp_dir))
    shutil.copy('models/pct.py', str(exp_dir))
    shutil.copy('./train_classification.py', str(exp_dir))

    # classifier = nn.DataParallel(model.get_model(args, num_class))
    classifier = model.get_model(args, num_class)
    cudnn.bechmark = True
    criterion = model.get_loss()
    classifier.apply(inplace_relu)
    model_parameters = filter(lambda p: p.requires_grad, classifier.parameters())
    params = sum([np.prod(p.size()) for p in model_parameters])
    print('number of trainable parameters: ', params)

    if not args.use_cpu:
        classifier = classifier.cuda()
        criterion = criterion.cuda()

    # try:
    #     checkpoint = torch.load(str(exp_dir) + '/checkpoints/best_model.pth')
    #     start_epoch = checkpoint['epoch']
    #     classifier.load_state_dict(checkpoint['model_state_dict'])
    #     log_string('Use pretrain model')
    # except:
    #     log_string('No existing model, starting training from scratch...')
    #     start_epoch = 0
    if args.use_pretrain:
        checkpoint = torch.load('/home/zhaohaoze/point/biye/Pointnet_Pointnet2_1/PREMODEL/checkpoints/best_model.pth')
        start_epoch = 0
        classifier.load_state_dict(checkpoint['model_state_dict'])
        log_string('Use pretrain model')
    else:
        log_string('No existing model, starting training from scratch...')
        start_epoch = 0

    if args.optimizer == 'Adam':
        optimizer = torch.optim.Adam(
            classifier.parameters(),
            lr=args.learning_rate,
            betas=(0.9, 0.999),
            eps=1e-08,
            weight_decay=args.decay_rate
        )
    else:
        # optimizer = torch.optim.SGD(classifier.parameters(), lr=0.1, momentum=0.9, weight_decay=0.0005)
        # optimizer = torch.optim.SGD(classifier.parameters(), lr=args.learning_rate, momentum=0.9)
        optimizer = torch.optim.SGD(classifier.parameters(), lr=args.learning_rate, momentum=0.9, weight_decay=0.0005)  # 0.0001
        scheduler = CosineAnnealingLR(optimizer, args.epoch, eta_min=args.learning_rate / 100, last_epoch=start_epoch-1)

    def adjust_learning_rate(optimizer, warm_up_step, epoch, init_lr):
        if epoch < warm_up_step:
            lr = (epoch + 1) / warm_up_step * init_lr
        else:
            lr = init_lr * (0.7 ** (epoch // 25))
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epoch, eta_min=0.0001)
    # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.7)
    global_epoch = 0
    global_step = 0
    best_instance_acc = 0.0
    best_class_acc = 0.0

    '''TRANING'''
    logger.info('Start training...')
    lrs = []
    for epoch in range(start_epoch, args.epoch):
        log_string('Epoch %d (%d/%s):' % (global_epoch + 1, epoch + 1, args.epoch))
        mean_correct = []
        classifier = classifier.train()

        # scheduler.step()
        adjust_learning_rate(optimizer, 5, epoch, args.learning_rate)
        lrs.append(optimizer.param_groups[0]['lr'])
        print(lrs)
        for batch_id, (points, target) in tqdm(enumerate(trainDataLoader, 0), total=len(trainDataLoader), smoothing=0.9):  # tensor([ 0,  8, 10,  5,  5, 22,  5,  1,  2,  4, 12,  1], dtype=torch.int32)
            optimizer.zero_grad()
            # if args.dataset == 'modelnet40':
            points = points.data.numpy()
            points = provider.random_point_dropout(points)
            points[:, :, 0:3] = provider.random_scale_point_cloud(points[:, :, 0:3])
            points[:, :, 0:3] = provider.shift_point_cloud(points[:, :, 0:3])

            points = torch.Tensor(points)
            points = points.transpose(2, 1)


            if not args.use_cpu:
                points, target = points.cuda(), target.cuda()

            pred, trans_feat = classifier(points)
            loss = criterion(pred, target.long(), trans_feat)
            pred_choice = pred.data.max(1)[1]

            correct = pred_choice.eq(target.long().data).cpu().sum()
            mean_correct.append(correct.item() / float(points.size()[0]))
            loss.backward()
            # torch.nn.utils.clip_grad_norm_(classifier.parameters(), 0.5)
            optimizer.step()
            global_step += 1

        train_instance_acc = np.mean(mean_correct)
        log_string('Train Instance Accuracy: %f' % train_instance_acc)

        with torch.no_grad():
            instance_acc, class_acc = test(classifier.eval(), testDataLoader, num_class=num_class)

            if (instance_acc >= best_instance_acc):
                best_instance_acc = instance_acc
                best_epoch = epoch + 1

            if (class_acc >= best_class_acc):
                best_class_acc = class_acc
            log_string('Test Instance Accuracy: %f, Class Accuracy: %f' % (instance_acc, class_acc))
            log_string('Best Instance Accuracy: %f, Class Accuracy: %f' % (best_instance_acc, best_class_acc))

            if (instance_acc >= best_instance_acc):
                logger.info('Save model...')
                savepath = str(checkpoints_dir) + '/best_model.pth'
                log_string('Saving at %s' % savepath)
                state = {
                    'epoch': best_epoch,
                    'instance_acc': instance_acc,
                    'class_acc': class_acc,
                    'model_state_dict': classifier.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                }
                torch.save(state, savepath)
            global_epoch += 1

    logger.info('End of training...')


if __name__ == '__main__':
    args = parse_args()
    main(args)
