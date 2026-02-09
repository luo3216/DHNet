"""Self Attention Module

Author: Zhao Na, 2020
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from manifolds import Oblique
from hyptorch.nn import ToPoincare
from hyptorch.pmath import mobius_matvec

class SelfAttention(nn.Module):
    def __init__(self, in_channel, out_channel=None, attn_dropout=0.1,c=0.005,train_c=False,train_x=False):
        """
        :param in_channel: previous layer's output feature dimension
        :param out_channel: size of output vector, defaults to in_channel
        """
        super(SelfAttention, self).__init__()
        self.in_channel = in_channel

        if out_channel is not None:
            self.out_channel = out_channel
        else:
            self.out_channel = in_channel

        self.temperature = self.out_channel ** 0.5

        self.q_map = nn.Conv1d(in_channel, self.out_channel, 1, bias=False)
        self.k_map = nn.Conv1d(in_channel, self.out_channel, 1, bias=False)
        self.v_map = nn.Conv1d(in_channel, self.out_channel, 1, bias=False)

        self.dropout = nn.Dropout(attn_dropout)
        self.e2p = ToPoincare(c=c, train_c=train_c, train_x=train_x)

    def forward(self, x):
        """
        :param x: the feature maps from previous layer,
                      shape: (batch_size, in_channel, num_points)   # (batch_size,1024,1024)
        :return: y: attentioned features maps,
                        shape： (batch_size, out_channel, num_points)
        """

        qkv = self.v_map(x)  # (batch_size, out_channel, num_points)

        # q_p = self.e2p(q)
        # k_p = self.e2p(k)
        # # attn = mobius_matvec(q_p.transpose(-1, -2)/self.temperature, k_p.transpose(-1, -2))
        attn = torch.matmul(x.transpose(1,2) / self.temperature, x)

        attn = self.dropout(F.softmax(attn, dim=-1))
        y = torch.matmul(attn, qkv.transpose(1,2)) # (batch_size, num_points, out_channel)

        return y.transpose(1,2)  # (batch,512,1024)
