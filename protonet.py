import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F


class ori_protonet(nn.Module):
    def __init__(self, k_way, n_shot, query):
        super().__init__()
        self.loss_fn = torch.nn.NLLLoss()

        self.k = k_way
        self.n = n_shot
        self.query = query

    def get_dist(self, feat):
        support = feat[:self.n * self.k]
        queries = feat[self.n * self.k:]

        # prototype = support.reshape(self.k, self.n, -1).mean(1)  # 5*1*1024 ---> 5*1024
        # norm_p = F.normalize(prototype, p=2, dim=1, eps=1e-12)  # 5*1024
        # norm_q = F.normalize(queries, p=2, dim=1, eps=1e-12)  # 50*1024
        # norm_p = norm_p.transpose(0, 1)
        # sims = torch.matmul(norm_q, norm_p)
        # std = torch.std(sims)  # 约束类间余弦方差损失，

        prototype = support.reshape(self.k, self.n, -1).mean(1)
        distance = torch.cdist(queries.unsqueeze(0), prototype.unsqueeze(0)).squeeze(0)
        return distance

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
    net = ori_protonet(k_way=5, n_shot=1, query=3)
    pred, loss = net(sample_inpt, [s_label, q_label])