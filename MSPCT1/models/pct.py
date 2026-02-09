import torch
import torch.nn as nn
import ot
import random
import numpy as np
import torch.nn.functional as F
from timm.models.layers import DropPath
# from knn_cuda import KNN
from pointnet2_ops import pointnet2_utils
from core.manifolds import Oblique
import time
from models.util import LabelSmoothingCrossEntropy
from utils import misc

from core.optimalTransport.quantizedGW import compressed_gw_point_cloud
from sklearn.metrics.pairwise import euclidean_distances

def square_distance(src, dst):
    """
    Calculate Euclid distance between each two points.
    src^T * dst = xn * xm + yn * ym + zn * zm；
    sum(src^2, dim=-1) = xn*xn + yn*yn + zn*zn;
    sum(dst^2, dim=-1) = xm*xm + ym*ym + zm*zm;
    dist = (xn - xm)^2 + (yn - ym)^2 + (zn - zm)^2
         = sum(src**2,dim=-1)+sum(dst**2,dim=-1)-2*src^T*dst
    Input:
        src: source points, [B, N, C]
        dst: target points, [B, M, C]
    Output:
        dist: per-point square distance, [B, N, M]
    """
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist
def index_points(points, idx):
    """
    Input:
        points: input points data, [B, N, C]
        idx: sample index data, [B, S]
    Return:
        new_points:, indexed points data, [B, S, C]
    """
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points
def knn_point(nsample, xyz, new_xyz):
    """
    Input:
        nsample: max sample number in local region
        xyz: all points, [B, N, C]
        new_xyz: query points, [B, S, C]
    Return:
        group_idx: grouped points index, [B, S, nsample]
    """
    sqrdists = square_distance(new_xyz, xyz)
    _, group_idx = torch.topk(sqrdists, nsample, dim=-1, largest=False, sorted=False)
    return group_idx

# def gwdist(X1,X2):
#     ot.gromov_wasserstein()


def computeQGW(X1,X2,sample_size):
    """
    Input:
        X1: ndarray point cloud n*3
        X2: ndarray point cloud n*3
        sample_size: sample rate
    Return:
        qGwDistence: GW Distence, n*n
    """
    # X1Array = X1.cpu().numpy()
    # X2Array = X2.cpu().numpy()
    # Dist1 = euclidean_distances(X1Array)
    # Dist2 = euclidean_distances(X2Array)
    Dist1_torch = torch.cdist(X1,X1,p=2.0).cuda()
    Dist2_torch = torch.cdist(X2,X2,p=2.0).cuda()
    # p1 = ot.unif(len(X1))
    # p2 = ot.unif(len(X2))
    a1 = torch.tensor(ot.unif(len(X1))).float().cuda()

    a2 = torch.tensor(ot.unif(len(X2))).float().cuda()

    samples1 = int(sample_size * len(X1))
    samples2 = int(sample_size * len(X2))
    node_subset1 = list(set(random.sample(list(range(X1.shape[0])), samples1)))
    node_subset2 = list(set(random.sample(list(range(X2.shape[0])), samples2)))
    # epsilon = 100

    # gw_dist, log = ot.gromov.gromov_wasserstein2(Dist1_torch, Dist2_torch, a1, a2,loss_fun='square_loss',log=True)

    # gw_dist, log = ot.gromov.entropic_gromov_wasserstein(Dist1_torch, Dist2_torch, a1, a2,
    #                                                      'square_loss', epsilon=100,
    #                                                      log=True, verbose=False)
    gw_dist = compressed_gw_point_cloud(Dist1_torch, Dist2_torch, a1, a2,
                                         node_subset1, node_subset2,
                                         verbose=False, return_dense=True)

    # qGwDistence = np.linalg.norm(coup_er, ord=2)
    qgwDist = torch.norm(gw_dist)
    return qgwDist

def computeQGWFromNeighbor(neighborhood):
    qgwML = torch.Tensor(neighborhood.shape[0],neighborhood.shape[1],neighborhood.shape[1]).cuda()
    for index in range(0,neighborhood.shape[0]):
        batch = neighborhood[index]
        qgwM = torch.Tensor(batch.shape[0],batch.shape[0]).cuda()

        for i in range(0,batch.shape[0]):
            for j in range(0, batch.shape[0]):
                start = time.time()
                qgw = computeQGW(batch[i],batch[j],1)
                qgwM[i][j] = qgw
                print('Time for Single patch:', time.time() - start)
        qgwML[index] = qgwM
    return qgwML
def computeCov(point_groups):
    bs, g, n, _ = point_groups.shape
    mean = torch.mean(point_groups, dim=0, keepdim=True)
    minus = point_groups - mean
    results = []
    for batch in range(0, bs):
        for gs in range(0, g):
            for ns in range(0, n):
                point = point_groups[batch, gs]
                covariance_matrix = torch.matmul(minus[batch, gs].t(), minus[batch, gs]) / \
                                    n

                # 计算特征值和特征向量
                eigvals, _ = torch.symeig(covariance_matrix, eigenvectors=True)

                # 计算主曲率和次曲率
                curvature = eigvals[0] / (eigvals[0] + eigvals[1])
    return results

class Encoder(nn.Module):   ## Embedding module
    def __init__(self, use_normals, encoder_channel):
        super().__init__()
        self.use_normals = use_normals
        self.encoder_channel = encoder_channel
        self.first_conv = nn.Sequential(
            nn.Conv1d(64, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, 1)
        )
        self.second_conv = nn.Sequential(
            nn.Conv1d(512, 512, 1),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, self.encoder_channel, 1)
        )

        # self.act = nn.ReLU(inplace=True)
        # self.embedding = nn.Sequential(
        #     nn.Conv1d(in_channels=3, out_channels=64, kernel_size=1, bias=False),
        #     nn.BatchNorm1d(64),
        #     self.act
        # )
        self.affine_alpha = nn.Parameter(torch.ones([1, 1, 1, 64]))
        self.affine_beta = nn.Parameter(torch.zeros([1, 1, 1, 64]))
        self.affine_thita = nn.Parameter(torch.zeros([1, 1, 1, 64]))
        self.act = nn.ReLU(inplace=True)
        self.in_channel = 3 if not self.use_normals else 6
        self.embedd = nn.Sequential(
            nn.Conv1d(in_channels=self.in_channel, out_channels=64, kernel_size=1, bias=False),
            nn.BatchNorm1d(64),
            self.act
        )

    def forward(self, point_groups, center):
        '''
            point_groups : B G N 3
            -----------------
            feature_global : B G C
        '''
        bs, g, n, _ = point_groups.shape
        point_groups = point_groups.reshape(bs * g, n, self.in_channel)
        # encoder

        point_groups = self.embedd(point_groups.permute(0, 2, 1)).permute(0, 2, 1).contiguous()
        point_groups = point_groups.reshape(bs, g, n, -1)
        mean = torch.mean(point_groups, dim=2, keepdim=True)
        # # std = torch.std((point_groups - mean).reshape(bs, -1), dim=-1, keepdim=True).unsqueeze(dim=-1).unsqueeze(dim=-1)
        #
        # # point_groups = (point_groups - mean) / (std + 1e-5)
        # # distances = torch.cdist(point_groups.view(-1, n, point_groups.shape[3]), point_groups.view(-1, n, point_groups.shape[3]), p=2)
        # # distances = distances.view(bs, g, n, n)
        # # mean_distances = torch.mean(distances, dim=-1 ,keepdim=True)
        point_groups_minus = point_groups - mean
        # point_groups_total = torch.zeros(point_groups.shape).cuda()
        # for s in range(0, g):
        #     temp = point_groups.index_select(1,torch.tensor([s]).cuda()) - mean
        #     point_groups_total = point_groups_total + ((point_groups_minus * (temp))/(torch.abs(point_groups - mean) * torch.abs(temp)+1e-5))
        # point_groups_total = point_groups_total/g
        #
        # # v = (point_groups[:, :, None, :] - point_groups[:, :, :, None]) \
        # #     / torch.norm(point_groups[:, :, None, :] - point_groups[:, :, :, None], dim=3)[:, :, :, None]
        # #
        # # # 计算每个点的平均方向向量
        # # avg_v = torch.mean(v, dim=2)
        #
        # # point_groups = point_groups_minus / ( torch.abs(point_groups_minus) + 1e-5 )
        # # point_groups = self.affine_alpha * point_groups + self.affine_beta * point_groups_total + self.affine_thita
        point_groups = self.affine_beta * ((point_groups_minus) / (torch.abs(point_groups_minus + 1e-5)))  +  self.affine_thita

        # -----角度
        # point_groups = self.embedd(point_groups.permute(0, 2, 1)).permute(0, 2, 1).contiguous()
        # point_groups = point_groups.reshape(bs, g, n, -1)
        # mean = torch.mean(point_groups, dim=2, keepdim=True)
        # point_groups_minus = point_groups - mean
        # point_groups_total = torch.zeros(point_groups.shape).cuda()
        # for s in range(0, g):
        #     temp = point_groups.index_select(1,torch.tensor([s]).cuda()) - mean
        #     point_groups_total = point_groups_total + ((point_groups_minus * (temp))/(torch.abs(point_groups - mean) * torch.abs(temp)+1e-5))
        # point_groups_total = point_groups_total/g
        #
        #
        # point_groups = (point_groups - mean) / (torch.abs(point_groups - mean + 1e-5))
        # point_groups = self.affine_alpha * point_groups + self.affine_beta * point_groups_total + self.affine_thita
        #                # self.affine_beta * point_groups_total +\


        # point_groups = self.embedd(point_groups.permute(0, 2, 1)).permute(0, 2, 1).contiguous()
        # point_groups = point_groups.reshape(bs, g, n, -1)
        # mean = torch.mean(point_groups, dim=2, keepdim=True)
        # std = torch.std((point_groups - mean).reshape(bs, -1), dim=-1, keepdim=True).unsqueeze(dim=-1).unsqueeze(dim=-1)
        # point_groups = (point_groups - mean) / (torch.abs(point_groups - mean + 1e-5))
        # point_groups = self.affine_alpha * point_groups + self.affine_beta  * std + self.affine_thita

        # point_groups = self.embedd(point_groups.permute(0, 2, 1)).permute(0, 2, 1).contiguous()
        # point_groups = point_groups.reshape(bs, g, n, -1)
        # mean = torch.mean(point_groups, dim=2, keepdim=True)
        # std = torch.std((point_groups - mean).reshape(bs, -1), dim=-1, keepdim=True).unsqueeze(dim=-1).unsqueeze(dim=-1)
        # point_groups = (point_groups - mean) / (std + 1e-5)
        # point_groups = self.affine_alpha * point_groups + self.affine_beta

        # self.fstn = STNkd(k=64)

        point_groups = point_groups.reshape(bs * g, n, -1)
        feature = self.first_conv(point_groups.transpose(2, 1))  # BG 256 n
        feature_global = torch.max(feature, dim=2, keepdim=True)[0]  # BG 256 1
        feature = torch.cat([feature_global.expand(-1, -1, n), feature], dim=1)  # BG 512 n
        feature = self.second_conv(feature)  # BG 1024 n
        # feature1 = feature.view(bs, g, self.encoder_channel, 32).permute(0, 1, 3, 2)
        feature_global = torch.max(feature, dim=2, keepdim=False)[0]  # BG 1024
        return feature_global.reshape(bs, g, self.encoder_channel)




class Group(nn.Module):  # FPS + KNN
    def __init__(self, num_group, group_size):
        super().__init__()
        self.num_group = num_group
        self.group_size = group_size
        # self.knn1 = KNN(k=32, transpose_mode=True)  # k:group_size
        # self.knn2 = KNN(k=128, transpose_mode=True)

        self.act = nn.ReLU(inplace=True)
        self.embedding = nn.Sequential(
            nn.Conv1d(in_channels=3, out_channels=64, kernel_size=1, bias=False),
            nn.BatchNorm1d(64),
            self.act
        )

    def forward(self, xyz):
        '''
            input: B N 3
            ---------------------------
            output: B G M 3
            center : B G 3
        '''
        # use normal or not
        in_channel = 3
        # xyz64 = self.embedding(xyz)
        num_center1 = 64
        num_center2 = 8
        num_center3 = 4
        num_patches_point1 = 32
        num_patches_point2 = 256
        num_patches_point3 = 512

        xyz = xyz.permute(0, 2, 1).contiguous()
        batch_size, num_points, c = xyz.shape
        # fps the centers out
        center, fps_idx= misc.fps(xyz, num_center1) # B G 3/6
        center2, fps_idx= misc.fps(xyz, num_center2) # B G 3/6
        center3, fps_idx= misc.fps(xyz, num_center3) # B G 3/6
        # center2 = center[:, :num_center2, :]
        # center3 = center[:, :num_center3, :]

        # _, idx1 = self.knn1(xyz, center[..., :3].contiguous())   # knn_point(self.group_size, xyz, center)
        idx1 = knn_point(num_patches_point1, xyz[..., :in_channel], center[..., :in_channel])
        idx2 = knn_point(num_patches_point2, xyz[..., :in_channel], center2[..., :in_channel])
        idx3 = knn_point(num_patches_point3, xyz[..., :in_channel], center3[..., :in_channel])
        # _, idx2 = self.knn2(xyz, center2[..., :3].contiguous())

        assert idx1.size(1) == num_center1
        assert idx1.size(2) == num_patches_point1
        assert idx2.size(1) == num_center2
        assert idx2.size(2) == num_patches_point2
        assert idx3.size(1) == num_center3
        assert idx3.size(2) == num_patches_point3
        idx_base = torch.arange(0, batch_size, device=xyz.device).view(-1, 1, 1) * num_points
        idx = idx1 + idx_base
        idx = idx.view(-1)
        neighborhood = xyz.contiguous().view(batch_size * num_points, -1)[idx, :]
        neighborhood = neighborhood.view(batch_size, num_center1, num_patches_point1, c).contiguous()
        # normalize
        normal = neighborhood[..., in_channel:]
        neighborhood = neighborhood[..., :in_channel] - center[..., :in_channel].unsqueeze(2)
        neighborhood = torch.cat((neighborhood, normal), dim=3)
        ####
        idx2 = idx2 + idx_base
        idx2 = idx2.view(-1)
        neighborhood2 = xyz.contiguous().view(batch_size * num_points, -1)[idx2, :]
        neighborhood2 = neighborhood2.view(batch_size, num_center2, num_patches_point2, c).contiguous()
        # normalize
        normal2 = neighborhood2[..., in_channel:]
        neighborhood2 = neighborhood2[..., :in_channel] - center2[..., :in_channel].unsqueeze(2)
        neighborhood2 = torch.cat((neighborhood2, normal2), dim=3)

        ####
        idx3 = idx3 + idx_base
        idx3 = idx3.view(-1)
        neighborhood3 = xyz.contiguous().view(batch_size * num_points, -1)[idx3, :]
        neighborhood3 = neighborhood3.view(batch_size, num_center3, num_patches_point3, c).contiguous()
        # normalize
        normal3= neighborhood3[..., 6:]
        neighborhood3 = neighborhood3[..., :in_channel] - center3[..., :in_channel].unsqueeze(2)
        neighborhood3 = torch.cat((neighborhood3, normal3), dim=3)
        return neighborhood, center, fps_idx, idx1, neighborhood2,  center2, neighborhood3, center3

## Transformers
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x
class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        v = self.qkv(x)
        M = Oblique()
        xM = M.proj(x)
        attn = (M.dist(xM, xM).neg())
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = attn @ v
        x = self.proj(x)
        x = self.proj_drop(x)
        return x, attn

# class Attention(nn.Module):
#     def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
#         super().__init__()
#         self.num_heads = num_heads
#         head_dim = dim // num_heads
#         # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
#         self.scale = qk_scale or head_dim ** -0.5
#         self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
#         self.attn_drop = nn.Dropout(attn_drop)
#         self.proj = nn.Linear(dim, dim)
#         self.proj_drop = nn.Dropout(proj_drop)
#
#     def kernel(self, x):
#         x = torch.sigmoid(x)
#         return x
#
#     def my_sum(self, a, b):
#         # "nhld,nhd->nhl"
#         return torch.sum(a * b[:, :, None, :], dim=-1)
#
#     def forward(self, x):    # 代码中用经典的softmax
#         B, N, C = x.shape
#         qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
#         q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)
#         # kernel
#         q, k = self.kernel(q), self.kernel(k)
#
#         # normalizer
#         sink_incoming = 1.0 / (self.my_sum(q + 1e-6, k.sum(dim=2) + 1e-6) + 1e-6)
#         source_outgoing = 1.0 / (self.my_sum(k + 1e-6, q.sum(dim=2) + 1e-6) + 1e-6)
#         conserved_sink = self.my_sum(q + 1e-6, (k * source_outgoing[:, :, :, None]).sum(dim=2) + 1e-6) + 1e-6
#         conserved_source = self.my_sum(k + 1e-6, (q * sink_incoming[:, :, :, None]).sum(dim=2) + 1e-6) + 1e-6
#         conserved_source = torch.clamp(conserved_source, min=-1.0, max=1.0)  # for stability
#         # allocation
#         sink_allocation = torch.sigmoid(conserved_sink * (float(q.shape[2]) / float(k.shape[2])))
#         # competition
#         source_competition = torch.softmax(conserved_source, dim=-1) * float(k.shape[2])
#         # multiply
#         kv = k.transpose(-2, -1) @ (v * source_competition[:, :, :, None])
#         x_update = ((q @ kv) * sink_incoming[:, :, :, None]) * sink_allocation[:, :, :, None]
#
#         x = (x_update).transpose(1, 2).reshape(B, N, C)
#         x = self.proj(x)
#         x = self.proj_drop(x)
#
#         # attn = (q @ k.transpose(-2, -1)) * self.scale
#         # attn = attn.softmax(dim=-1)
#         # attn = self.attn_drop(attn)
#         #
#         # x = (attn @ v).transpose(1, 2).reshape(B, N, C)
#         # x = self.proj(x)
#         # x = self.proj_drop(x)
#         return x

class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

    def forward(self, x):
        pre, attn = self.attn(self.norm1(x))
        x = x + self.drop_path(pre)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x
# class Block(nn.Module):
#     def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
#                  drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
#         super().__init__()
#         self.norm1 = norm_layer(dim)
#
#         # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
#         self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
#         self.norm2 = norm_layer(dim)
#         mlp_hidden_dim = int(dim * mlp_ratio)
#         self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
#
#         self.attn = Attention(
#             dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
#
#     def forward(self, x):
#         x = x + self.drop_path(self.attn(self.norm1(x)))
#         x = x + self.drop_path(self.mlp(self.norm2(x)))
#         return x

class TransformerEncoder(nn.Module):
    def __init__(self, embed_dim=768, depth=4, num_heads=12, mlp_ratio=4., qkv_bias=False, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.):
        super(TransformerEncoder, self).__init__()

        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate,
                drop_path=drop_path_rate[i] if isinstance(drop_path_rate, list) else drop_path_rate
            )
            for i in range(depth)])
        self.proj = nn.Linear(embed_dim+3, embed_dim)
        self.relu = nn.ReLU()

    def forward(self, x, pos):

        for _, block in enumerate(self.blocks):
            x = block(x + pos)
            # x = torch.cat((x, pos), dim=2)
            # # x= self.relu(self.proj(x))
            # x = block(x)
        return x

class Transformer(nn.Module):
    def __init__(self, dim=768, heads=12, use_normals=False):
        super(Transformer, self).__init__()
        self.depth = 12
        self.num_heads = heads
        self.use_normals = use_normals
        self.encoder1 = Encoder(self.use_normals, encoder_channel=dim)
        self.encoder2 = Encoder(self.use_normals, encoder_channel=dim)
        self.encoder3 = Encoder(self.use_normals, encoder_channel=dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.in_channel = 3 if not self.use_normals else 6
        self.cls_pos = nn.Parameter(torch.randn(1, 1, self.in_channel))
        self.norm = nn.LayerNorm(dim)
        self.pos_embed = nn.Sequential(
            nn.Linear(self.in_channel, 128),
            nn.GELU(),
            nn.Linear(128, dim),
        )
        dpr = [x.item() for x in torch.linspace(0, 0.1, self.depth)]
        self.blocks = TransformerEncoder(
            embed_dim=dim,
            depth=self.depth,
            drop_path_rate=dpr,
            num_heads=self.num_heads,
        )
        # self.affine_alpha = nn.Parameter(torch.ones([1, 1, 1, dim]))
        # self.affine_beta = nn.Parameter(torch.zeros([1, 1, 1, dim]))
        # self.map_change = nn.Linear(dim*2, dim)


    def forward(self, neighborhood, center, fps_idx, idx1,neighborhood2, center2, neighborhood3, center3):
        # covs = computeCov(neighborhood)
        group_input_tokens = self.encoder1(neighborhood, center)
        group_input_tokens2 = self.encoder2(neighborhood2, center2)
        group_input_tokens3 = self.encoder3(neighborhood3, center3)

        # mix1 = computeQGWFromNeighbor(neighborhood)

        b, n, c = group_input_tokens.shape

        cls_token = self.cls_token.repeat(b, 1, 1)
        group_input_tokens = torch.cat((cls_token, group_input_tokens,group_input_tokens2,group_input_tokens3), dim=1)
        # group_input_tokens = torch.cat((cls_token, group_input_tokens), dim=1)
        batch_size, seq_len, C = group_input_tokens.size()
        x_vis = group_input_tokens.reshape(batch_size, -1, C)
        # pos = self.pos_embed(center)
        pos = self.pos_embed(torch.cat((self.cls_pos.repeat(b, 1, 1), center,center2,center3), dim=1))
        # pos = self.pos_embed(torch.cat((self.cls_pos.repeat(b, 1, 1), center), dim=1))
        x_vis = self.blocks(x_vis, pos)
        x_vis = self.norm(x_vis)

        return x_vis

# class get_model(nn.Module):
#     def __init__(self, args, num_class, normal_channel=True):
#         super(get_model, self).__init__()
#         self.pool = args.pool
#         self.dataset = args.dataset
#         self.num_group = 64
#         self.group_size = 32
#         self.PCT_encoder = Transformer(args.dim, args.heads, args.use_normals)
#         self.fc = nn.Linear(args.dim, 256)
#         self.bn = nn.BatchNorm1d(256)
#         self.dropout = nn.Dropout(p=0.4)
#         self.to_latent = nn.Identity()
#
#         # self.group_divider1 = Group(num_group=self.num_group, group_size=self.group_size)
#         self.group_divider = Group(num_group=64, group_size=32)
#         # self.group_divider2 = Group(num_group=16, group_size=128)
#
#         self.mlp_head = nn.Sequential(
#             nn.LayerNorm(args.dim),
#             nn.Linear(args.dim, 256),
#             nn.Dropout(p=0.4),
#             nn.ReLU(),
#             nn.Linear(256, 40)
#         )
#
#         self.mlp_head1 = nn.Sequential(
#             nn.LayerNorm(args.dim),
#             nn.Linear(args.dim, 256),
#             nn.Dropout(p=0.4),
#             nn.ReLU(),
#             nn.Linear(256, 55)
#         )
#
#         self.mlp_head2 = nn.Sequential(
#             nn.LayerNorm(args.dim),
#
#             nn.Linear(args.dim, 256),
#             nn.Dropout(p=0.4),
#             nn.ReLU(),
#             nn.Linear(256, 15)
#         )
# #
#     def forward(self, xyz, vis = False):
#         # neighborhood1, neighborhood64_1, center1, fps_idx1, idx1_1, center64_1 = self.group_divider1(xyz)
#         # neighborhood2, neighborhood64_2, center2, fps_idx2, idx1_2, center64_2 = self.group_divider2(xyz)
#         neighborhood, center, fps_idx, idx1, neighborhood2, center2, neighborhood3, center3 = self.group_divider(xyz)
#         x_vis = self.PCT_encoder(neighborhood, center, fps_idx, idx1, neighborhood2, center2, neighborhood3, center3)
#         B, _, C = x_vis.shape  # B VIS C
#         x = torch.max(x_vis, 1, keepdim=True)[0].squeeze(1) if self.pool == 'cls' else x_vis[:, 0]
#
#         #x = F.relu(self.bn(self.dropout(self.fc(x))))
#         x = self.to_latent(x)
#
#         if self.dataset == 'modelnet40':
#             x = self.mlp_head(x)
#         elif self.dataset == 'shapenetcorev2':
#             x = self.mlp_head1(x)
#         elif self.dataset == 'scanobjectnn':
#             x = self.mlp_head2(x)
#         else:
#             raise NotImplementedError
#
#
#         # x = F.log_softmax(x, -1)
#         return x, None
#


class get_model(nn.Module):
    def __init__(self, args, num_class, normal_channel=True):
        super(get_model, self).__init__()
        self.pool = args.pool
        self.dataset = args.dataset
        self.num_group = 64
        self.group_size = 32
        self.PCT_encoder = Transformer(args.dim, args.heads, args.use_normals)
        self.fc = nn.Linear(args.dim, 256)
        self.bn = nn.BatchNorm1d(256)
        self.dropout = nn.Dropout(p=0.4)
        self.to_latent = nn.Identity()

        # self.group_divider1 = Group(num_group=self.num_group, group_size=self.group_size)
        self.group_divider = Group(num_group=64, group_size=32)
        # self.group_divider2 = Group(num_group=16, group_size=128)

        self.mlp_head = nn.Sequential(
            nn.LayerNorm(args.dim),
            nn.Linear(args.dim, 256),
            nn.Dropout(p=0.4),
            nn.ReLU(),
            nn.Linear(256, 40)
        )

        self.mlp_head1 = nn.Sequential(
            nn.LayerNorm(args.dim),
            nn.Linear(args.dim, 256),
            nn.Dropout(p=0.4),
            nn.ReLU(),
            nn.Linear(256, 55)
        )

        self.mlp_head2 = nn.Sequential(
            nn.LayerNorm(args.dim),

            nn.Linear(args.dim, 256),
            nn.Dropout(p=0.4),
            nn.ReLU(),
            nn.Linear(256, 15)
        )

        self.mlp_head3 = nn.Sequential(
            nn.LayerNorm(args.dim),

            nn.Linear(args.dim, 256),
            nn.Dropout(p=0.4),
            nn.ReLU(),
            nn.Linear(256, 50)
        )

        self.mlp_head4 = nn.Sequential(
            nn.LayerNorm(args.dim),

            nn.Linear(args.dim, 256),
            nn.Dropout(p=0.4),
            nn.ReLU(),
            nn.Linear(256, 16)
        )

    #
    def forward(self, xyz, vis = False):
        # neighborhood1, neighborhood64_1, center1, fps_idx1, idx1_1, center64_1 = self.group_divider1(xyz)
        # neighborhood2, neighborhood64_2, center2, fps_idx2, idx1_2, center64_2 = self.group_divider2(xyz)
        neighborhood, center, fps_idx, idx1, neighborhood2, center2, neighborhood3, center3 = self.group_divider(xyz)
        x_vis = self.PCT_encoder(neighborhood, center, fps_idx, idx1, neighborhood2, center2, neighborhood3, center3)
        B, _, C = x_vis.shape  # B VIS C
        x = torch.max(x_vis, 1, keepdim=True)[0].squeeze(1) if self.pool == 'cls' else x_vis[:, 0]

        #x = F.relu(self.bn(self.dropout(self.fc(x))))
        x = self.to_latent(x)

        if self.dataset == 'modelnet40':
            x = self.mlp_head(x)
        elif self.dataset == 'shapenetcorev2':
            x = self.mlp_head1(x)
        elif self.dataset == 'scanobjectnn':
            x = self.mlp_head2(x)
        elif self.dataset == 'shrec15':
            x = self.mlp_head3(x)
        elif self.dataset == 'shapenetcore':
            x = self.mlp_head4(x)
        else:
            raise NotImplementedError


        # x = F.log_softmax(x, -1)
        return x, None


class get_loss(nn.Module):
    def __init__(self):
        super(get_loss, self).__init__()
        self.criteruin_ce_smooth = LabelSmoothingCrossEntropy()

    def forward(self, pred, target, trans_feat):
        # total_loss = F.nll_loss(pred, target)
        total_loss = self.criteruin_ce_smooth(pred, target, 0.1)

        return total_loss