import torch
import numpy as np
import torch.nn as nn
from hyptorch.nn import ToPoincare
from hyptorch.pmath import poincare_mean, dist_matrix
from manifolds import Oblique
import torch.nn.functional as F
from util.dist import cos_sim
from util.attention import SelfAttention
# import geotorch


class protonet_top(nn.Module):
    def __init__(self, k_way, n_shot, query, c=0.02, train_c=False, train_x=False, temperature=1):
        super().__init__()
        self.loss_fn = nn.CrossEntropyLoss()
        # self.loss_fn = torch.nn.NLLLoss()

        self.k = k_way
        self.n = n_shot
        self.query = query
        # self.c0 = torch.randn(1).cuda()
        # self.linear_c = nn.Linear(1, 1)
        self.temperature = temperature

        self.cosine_w = torch.randn(1).cuda()
        self.linear_cw = nn.Linear(1, 1)

        self.dis_w = torch.randn(1).cuda()
        self.linear_dw = nn.Linear(1, 1)

    def get_dist(self, feat):
        # c = torch.sigmoid(self.linear_c(self.c0))
        # self.e2p = ToPoincare(c=0.02, train_c=False, train_x=False)

        support = feat[:self.n * self.k]  # 5*512
        queries = feat[self.n * self.k:]  # 50*512

        # support_p = self.e2p(support)
        # queries_p = self.e2p(queries)
        # prototype_p = support_p.reshape(self.k, self.n, -1)
        # proto = poincare_mean(prototype_p, dim=1, c=self.e2p.c)
        # distance_p = dist_matrix(queries_p, proto, c=self.e2p.c) / self.temperature

        prototype_e = support.reshape(self.k, self.n, -1).mean(1)  # 5*1*1024 ---> 5*1024
        norm_p = F.normalize(prototype_e, p=2, dim=1, eps=1e-12)  # 5*1024
        norm_q = F.normalize(queries, p=2, dim=1, eps=1e-12)  # 50*1024
        norm_p = norm_p.transpose(0, 1)
        sims = torch.matmul(norm_q, norm_p)
        std = torch.std(sims)  # 约束类间余弦方差损失，尽可能大，后续增加类内方差约束损失，越小越好

        len_q = len(queries)
        support_ = support.reshape(self.k, self.n, -1)
        queries_ = queries.reshape(len_q, 1, -1)

        proto_e = support.reshape(self.k, self.n, -1).mean(1)  # 5*1*1024 ---> 5*512
        distance_e = torch.cdist(queries.unsqueeze(0), proto_e.unsqueeze(0)).squeeze(0)
        pred = torch.argmax(-distance_e, 1)
        s0 = support_[0]
        s1 = support_[1]
        s2 = support_[2]
        s3 = support_[3]
        s4 = support_[4]
        for i in range(len_q):
            if pred[i] == 0:
                s0 = torch.cat((s0, queries_[i]), 0)
            elif pred[i] == 1:
                s1 = torch.cat((s1, queries_[i]), 0)
            elif pred[i] == 2:
                s2 = torch.cat((s2, queries_[i]), 0)
            elif pred[i] == 3:
                s3 = torch.cat((s3, queries_[i]), 0)
            else:
                s4 = torch.cat((s4, queries_[i]), 0)

        s0_new = support_[0]
        s1_new = support_[1]
        s2_new = support_[2]
        s3_new = support_[3]
        s4_new = support_[4]

        s0_ = s0.mean(0).reshape(1, -1)  # 1*512
        s0_std = torch.std(s0, dim=0).reshape(1, -1)  # 1*512
        s1_ = s1.mean(0).reshape(1, -1)
        s1_std = torch.std(s1, dim=0).reshape(1, -1)  # 1*512
        s2_ = s2.mean(0).reshape(1, -1)
        s2_std = torch.std(s2, dim=0).reshape(1, -1)  # 1*512
        s3_ = s3.mean(0).reshape(1, -1)
        s3_std = torch.std(s3, dim=0).reshape(1, -1)  # 1*512
        s4_ = s4.mean(0).reshape(1, -1)
        s4_std = torch.std(s4, dim=0).reshape(1, -1)  # 1*512

        # s0_new = torch.normal(mean=s0_, std=s0_std)
        # s1_new = torch.normal(mean=s1_, std=s1_std)
        # s2_new = torch.normal(mean=s2_, std=s2_std)
        # s3_new = torch.normal(mean=s3_, std=s3_std)
        # s4_new = torch.normal(mean=s4_, std=s4_std)
        # original settings choose 8 from 20,now settings choose 15 from 20
        for i in range(70):
            if s0.shape[0] > 1:
                s0_new = torch.cat((s0_new, torch.normal(mean=s0_, std=s0_std)), dim=0)  # 101*512
            if s1.shape[0] > 1:
                s1_new = torch.cat((s1_new, torch.normal(mean=s1_, std=s1_std)), dim=0)
            if s2.shape[0] > 1:
                s2_new = torch.cat((s2_new, torch.normal(mean=s2_, std=s2_std)), dim=0)
            if s3.shape[0] > 1:
                s3_new = torch.cat((s3_new, torch.normal(mean=s3_, std=s3_std)), dim=0)
            if s4.shape[0] > 1:
                s4_new = torch.cat((s4_new, torch.normal(mean=s4_, std=s4_std)), dim=0)

        if s0_new.shape[0] > 1:
            distance_new0 = -torch.cdist(s0_new.unsqueeze(0), proto_e[0].reshape(1, -1).unsqueeze(0)).squeeze(0)  # 101*1
            _, indices_0 = distance_new0.topk(50, dim=0, largest=True, sorted=True)
            s0_new = s0_new[indices_0.squeeze(1)]  # 本来是20 top 8-->20-->15-->120 select 100
        if s1_new.shape[0] > 1:
            distance_new1 = -torch.cdist(s1_new.unsqueeze(0), proto_e[1].reshape(1, -1).unsqueeze(0)).squeeze(0)
            _, indices_1 = distance_new1.topk(50, dim=0, largest=True, sorted=True)
            s1_new = s1_new[indices_1.squeeze(1)]
        if s2_new.shape[0] > 1:
            distance_new2 = -torch.cdist(s2_new.unsqueeze(0), proto_e[2].reshape(1, -1).unsqueeze(0)).squeeze(0)
            _, indices_2 = distance_new2.topk(50, dim=0, largest=True, sorted=True)
            s2_new = s2_new[indices_2.squeeze(1)]
        if s3_new.shape[0] > 1:
            distance_new3 = -torch.cdist(s3_new.unsqueeze(0), proto_e[3].reshape(1, -1).unsqueeze(0)).squeeze(0)
            _, indices_3 = distance_new3.topk(50, dim=0, largest=True, sorted=True)
            s3_new = s3_new[indices_3.squeeze(1)]
        if s4_new.shape[0] > 1:
            distance_new4 = -torch.cdist(s4_new.unsqueeze(0), proto_e[4].reshape(1, -1).unsqueeze(0)).squeeze(0)
            _, indices_4 = distance_new4.topk(50, dim=0, largest=True, sorted=True)
            s4_new = s4_new[indices_4.squeeze(1)]

        # s0_new = torch.cat((support_[0], s0_new[indices_0.squeeze(1)]), dim=0)
        # s0_new = torch.cat((support_[1], s0_new[indices_1.squeeze(1)]), dim=0)
        # s0_new = torch.cat((support_[2], s0_new[indices_2.squeeze(1)]), dim=0)
        # s0_new = torch.cat((support_[3], s0_new[indices_3.squeeze(1)]), dim=0)
        # s0_new = torch.cat((support_[4], s0_new[indices_4.squeeze(1)]), dim=0)

        s0_new = s0_new.mean(0).reshape(1, -1)
        s1_new = s1_new.mean(0).reshape(1, -1)
        s2_new = s2_new.mean(0).reshape(1, -1)
        s3_new = s3_new.mean(0).reshape(1, -1)
        s4_new = s4_new.mean(0).reshape(1, -1)

        proto_new = torch.cat((s0_new, s1_new, s2_new, s3_new, s4_new), 0)
        distance_new = torch.cdist(queries.unsqueeze(0), proto_new.unsqueeze(0)).squeeze(0)

        # s_i0 = torch.norm(s0 - s0_, dim=1).reshape(1, -1)  # 1*3
        # s_i1 = torch.norm(s1 - s1_, dim=1).reshape(1, -1)
        # s_i2 = torch.norm(s2 - s2_, dim=1).reshape(1, -1)
        # s_i3 = torch.norm(s3 - s3_, dim=1).reshape(1, -1)
        # s_i4 = torch.norm(s4 - s4_, dim=1).reshape(1, -1)
        #
        # intra_loss = torch.std(torch.cat((s_i0,s_i1,s_i2,s_i3,s_i4),1))  # 6.1432
        #
        # s = torch.zeros(10)
        # s[0] = torch.norm(s0_-s1_)
        # s[1] = torch.norm(s0_-s2_)
        # s[2] = torch.norm(s0_-s3_)
        # s[3] = torch.norm(s0_-s4_)
        # s[4] = torch.norm(s1_-s2_)
        # s[5] = torch.norm(s1_-s3_)
        # s[6] = torch.norm(s1_-s4_)
        # s[7] = torch.norm(s2_-s3_)
        # s[8] = torch.norm(s2_-s4_)
        # s[9] = torch.norm(s3_-s4_)
        #
        # inter_loss = torch.std(s)
        # proto_ = torch.cat((s0, s1, s2, s3, s4), 0)

        # distance_ = torch.cdist(queries.unsqueeze(0),prototype_e.unsqueeze(0)).squeeze(0)

        return distance_e, distance_new, std

    def forward(self, feat, label):

        dist, dist_new, std = self.get_dist(feat)
        # dis_w = 2.5*torch.sigmoid(self.linear_dw(self.dis_w))
        # dis_loss = dis_w*intra_loss/inter_loss

        # cosine_w = torch.sigmoid(self.linear_cw(self.cosine_w))
        cosine_loss = 0.02 / std  # modelnet 0.02, scannet 0.09, modelnet_C 0.04

        y_pred = (-dist_new).softmax(1)
        # y_pred_ = (-dist_).softmax(1)
        log_p_y = (-dist).log_softmax(dim=1)

        loss = self.loss_fn(log_p_y, label[1].to(feat.device))
        loss = loss

        return y_pred, loss


if __name__ == '__main__':
    sample_inpt = torch.randn((20, 256))
    q_label = torch.arange(5).repeat_interleave(3)
    s_label = torch.arange(5)
    net = protonet_top(k_way=5, n_shot=1, query=3)
    pred, loss = net(sample_inpt, [s_label, q_label])
