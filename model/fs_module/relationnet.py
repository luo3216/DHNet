import enum
import torch
from torch import nn
from torch import optim
from torch.autograd import Variable
from torch.nn import functional as F
import numpy as np

class RelationNetwork(nn.Module):
    """
        refer from : https://github.com/floodsung/LearningToCompare_FSL
    """

    def __init__(self, k_way, n_shot, query) -> None:
        super(RelationNetwork, self).__init__()
        self.class_num = k_way
        self.sample_num_per_class = n_shot
        self.batch_num_per_class = query
        self.feature_dim=768
        self.fc1 = nn.Sequential(
            nn.Linear(self.feature_dim * 2, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
        )
        self.fc2 = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )

        self.mse = nn.MSELoss()

    def forward(self, feat, label):  # [B, -1]
        """
    #             x is the feat from backbone.  [setsz+querysz, 256]
    #             setsz = self.k_way*self.n_shot
    #             querysz = self.k_way*self.query
    #             batchsz = 1, omit
    #       """
        sample_features = feat[:self.class_num * self.sample_num_per_class]  # [setsz, 256]  -> 25*256
        sample_features = sample_features.view(self.class_num, self.sample_num_per_class, self.feature_dim)
        sample_features = torch.sum(sample_features, 1).squeeze(1)  # [class_num, self.feature_dim] -> 5*256
        batch_features = feat[self.class_num * self.sample_num_per_class:]  # [querysz, 256] -> [15*256]

        sample_labels = label[0]
        batch_labels = label[1].to(feat.device)

        sample_features_ext = sample_features.unsqueeze(0).repeat(self.batch_num_per_class * self.class_num, 1,
                                                                  1)  # (15, 5, 256)
        batch_features_ext = batch_features.unsqueeze(0).repeat(self.class_num, 1, 1)  # (5, 15, 256)
        batch_features_ext = torch.transpose(batch_features_ext, 0, 1)  # (15, 5, 256)
        relation_pairs = torch.cat((sample_features_ext, batch_features_ext), 2).view(-1,
                                                                                      self.feature_dim * 2)  # [k_way*n_shot*query, feat*2]

        relations = self.fc1(relation_pairs)
        relations = self.fc2(relations)
        relations = relations.view(-1, self.class_num)

        one_hot_labels = torch.zeros(self.batch_num_per_class * self.class_num, self.class_num).to(feat.device)
        one_hot_labels=one_hot_labels.scatter_(1, batch_labels.view(-1, 1).to(feat.device), 1)
        loss = self.mse(relations, one_hot_labels)

        #_, pred = torch.max(relations.data, 1)
        return relations, loss





#backup202404
# import math
# import torch
# import torch.nn as nn
# from torch.autograd import Variable
# import numpy as np
# import torch.nn.functional as F
#
#
# # import utils
# def layerInitializer(L):
#     # Initialization using fan-in
#     if isinstance(L, nn.Conv2d):
#         n = L.kernel_size[0]*L.kernel_size[1]*L.out_channels
#         L.weight.data.normal_(0, math.sqrt(2.0/float(n)))
#     elif isinstance(L, nn.BatchNorm2d):
#         L.weight.data.fill_(1)
#         L.bias.data.fill_(0)
#
#
# class RelationNetwork(nn.Module):
#     """docstring for RelationNetwork"""
#     def __init__(self,input_size,hidden_size):
#         super(RelationNetwork, self).__init__()
#         self.layer1 = nn.Sequential(
#                         nn.Conv2d(64*2,64,kernel_size=3,padding=0),
#                         nn.BatchNorm2d(64, momentum=1, affine=True),
#                         nn.ReLU(),
#                         nn.MaxPool2d(2))
#         self.layer2 = nn.Sequential(
#                         nn.Conv2d(64,64,kernel_size=3,padding=0),
#                         nn.BatchNorm2d(64, momentum=1, affine=True),
#                         nn.ReLU(),
#                         nn.MaxPool2d(2))
#         self.fc1 = nn.Linear(input_size*3*3,hidden_size)
#         self.fc2 = nn.Linear(hidden_size,1)
#
#     def forward(self,x):
#         out = self.layer1(x)
#         out = self.layer2(out)
#         out = out.view(out.size(0),-1)
#         out = F.relu(self.fc1(out))
#         out = F.sigmoid(self.fc2(out))
#         return out