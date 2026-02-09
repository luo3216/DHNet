import torch
import numpy as np
import torch.nn as nn
from hyptorch.nn import ToPoincare
from hyptorch.pmath import poincare_mean, dist_matrix


class hyperproto(nn.Module):
    def __init__(self, k_way, n_shot, query, c=0.02, train_c=False, train_x=False, temperature=1):  # c=0.02为最佳
        super().__init__()
        self.loss_fn = nn.CrossEntropyLoss()
        # self.loss_fn = torch.nn.NLLLoss()

        self.k = k_way
        self.n = n_shot
        self.query = query

    def get_dist(self, feat):
        self.e2p = ToPoincare(c=0.01, train_c=False, train_x=False)  # 5shot 采用0.005,1shot 采用0.01

        support = feat[:self.n * self.k]  # 25*512
        queries = feat[self.n * self.k:]  # 50*512

        support_p = self.e2p(support)
        queries_p = self.e2p(queries)  # 50*512
        support_p_ = support_p.reshape(self.k, self.n, -1)  # 5*5*512
        proto_p = poincare_mean(support_p_, dim=1, c=self.e2p.c)  # 5*512

        distance_p = dist_matrix(queries_p, proto_p, c=self.e2p.c) / self.temperature  # 50*5

        return distance_p

    def forward(self, feat, label):
        dist = self.get_dist(feat)

        y_pred = (-dist).softmax(1)
        log_p_y = (-dist).log_softmax(dim=1)

        loss = self.loss_fn(log_p_y, label[1].to(feat.device))

        return y_pred, loss


if __name__ == '__main__':
    sample_inpt = torch.randn((20, 256))
    q_label = torch.arange(5).repeat_interleave(3)
    s_label = torch.arange(5)
    net = hyperproto(k_way=5, n_shot=1, query=3)
    pred, loss = net(sample_inpt, [s_label, q_label])
