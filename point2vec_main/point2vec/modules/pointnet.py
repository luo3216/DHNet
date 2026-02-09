from typing import Tuple

import torch
import torch.nn as nn
from pytorch3d.ops import ball_query, knn_gather, knn_points, sample_farthest_points
from pytorch3d.ops.utils import masked_gather
from torch import nn


def fill_empty_indices(idx: torch.Tensor) -> torch.Tensor:
    """
    replaces all empty indices (-1) with the first index from its group
    """
    B, G, K = idx.shape

    mask = idx == -1
    first_idx = idx[:, :, 0].unsqueeze(-1).expand(-1, -1, K)
    idx[mask] = first_idx[mask]  # replace -1 index with first index
    # print(f"DEBUG: {(len(idx[mask].view(-1)) / len(idx.view(-1))) * 100:.1f}% of ball query indices are empty")

    return idx


class PointcloudGrouping(nn.Module):
    def __init__(self, num_groups: int, group_size: int, group_radius: float | None):
        super().__init__()
        self.num_groups = num_groups
        self.group_size = group_size
        self.group_radius = group_radius

    def forward(self, points: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # points: (B, N, C)
        group_centers, _ = sample_farthest_points(
            points[:, :, :3].float(), K=self.num_groups, random_start_point=True
        )  # (B, G, 3)
        if self.group_radius is None:
            _, idx, _ = knn_points(
                group_centers.float(),
                points[:, :, :3].float(),
                K=self.group_size,
                return_sorted=False,
                return_nn=False,
            )  # (B, G, K)
            groups = knn_gather(points, idx)  # (B, G, K, C)
        else:
            _, idx, _ = ball_query(
                group_centers.float(),
                points[:, :, :3].float(),
                K=self.group_size,
                radius=self.group_radius,
                return_nn=False,
            )  # (B, G, K)
            groups = masked_gather(points, fill_empty_indices(idx))  # (B, G, K, C)

        groups[:, :, :, :3] = groups[:, :, :, :3] - group_centers.unsqueeze(2)

        if self.group_radius is not None:
            groups = (
                groups / self.group_radius
            )  # proposed by PointNeXT to make relative coordinates less small
        return groups, group_centers  # (B, G, K, C), (B, G, 3)


class MiniPointNet(nn.Module):
    def __init__(self, channels: int, feature_dim: int):
        super().__init__()
        self.first_conv = nn.Sequential(
            nn.Conv1d(channels, 128, 1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, 1),
        )

        self.second_conv = nn.Sequential(
            nn.Conv1d(512, 512, 1, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, feature_dim, 1),
        )

    def forward(self, points) -> torch.Tensor:
        # points: (B, N, C)
        feature = self.first_conv(points.transpose(2, 1))  # (B, 256, N)
        feature_global = torch.max(feature, dim=2, keepdim=True).values  # (B, 256, 1)
        # concating global features to each point features
        feature = torch.cat(
            [feature_global.expand(-1, -1, feature.shape[2]), feature], dim=1
        )  # (B, 512, N)
        feature = self.second_conv(feature)  # (B, feature_dim, N)
        feature_global = torch.max(feature, dim=2).values  # (B, feature_dim)
        return feature_global


class PointcloudTokenizer(nn.Module):
    def __init__(
        self,
        num_groups1: int,
        group_size1: int,
        num_groups2: int,
        group_size2: int,
        num_groups3: int,
        group_size3: int,
        num_groups4: int,
        group_size4: int,
        group_radius: float | None,
        token_dim: int,
    ) -> None:
        super().__init__()
        self.token_dim = token_dim
        self.grouping1 = PointcloudGrouping(
            num_groups=num_groups1, group_size=group_size1, group_radius=group_radius
        )

        # self.grouping2 = PointcloudGrouping(
        #     num_groups=num_groups2, group_size=group_size2, group_radius=group_radius
        # )
        #
        # self.grouping3 = PointcloudGrouping(
        #     num_groups=num_groups3, group_size=group_size3, group_radius=group_radius
        # )
        #
        # self.grouping4 = PointcloudGrouping(
        #     num_groups=num_groups4, group_size=group_size4, group_radius=group_radius
        # )



        self.embedding = MiniPointNet(3, self.token_dim)


        self.encoder_embedding = Encoder(False,self.token_dim)
        self.affine_alpha = nn.Parameter(torch.ones([1, 1, 384]))
        self.affine_beta = nn.Parameter(torch.zeros([1, 1, 384]))
        self.affine_thita = nn.Parameter(torch.zeros([1, 1, 384]))

    def forward(self, points: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # points: (B, N, 3)
        group: torch.Tensor
        group_center: torch.Tensor
        tokens: torch.Tensor

        group, group_center = self.grouping1(points)  # (B, G, K, C), (B, G, 3)
        # group2, group_center2 = self.grouping2(group_center1)  # (B, G, K, C), (B, G, 3)
        # group3, group_center3 = self.grouping3(group_center2)  # (B, G, K, C), (B, G, 3)
        # group4, group_center4 = self.grouping4(group_center3)
        #
        # group=torch.cat((group1,group2,group3,group4),dim=1)


        B, G, S, C = group.shape
        tokens = self.embedding(group.reshape(B * G, S, C)).reshape(
            B, G, self.token_dim
        )  # (B, G, C')

        # group_center = torch.cat((group_center1, group_center2, group_center3,group_center4), dim=1)

        return tokens, group_center

class Encoder(nn.Module):   ## Embedding module
    def __init__(self, use_normals,feature_dim):
        super().__init__()
        self.use_normals = use_normals
        self.encoder_channel = feature_dim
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

    def forward(self, point_groups):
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
        std = torch.std((point_groups - mean).reshape(bs, -1), dim=-1, keepdim=True).unsqueeze(dim=-1).unsqueeze(dim=-1)
        point_groups = (point_groups - mean) / (std + 1e-5)
        point_groups = self.affine_alpha * point_groups + self.affine_beta


        point_groups = point_groups.reshape(bs * g, n, -1)
        feature = self.first_conv(point_groups.transpose(2, 1))  # BG 256 n
        feature_global = torch.max(feature, dim=2, keepdim=True)[0]  # BG 256 1
        feature = torch.cat([feature_global.expand(-1, -1, n), feature], dim=1)  # BG 512 n
        feature = self.second_conv(feature)  # BG 1024 n
        # feature1 = feature.view(bs, g, self.encoder_channel, 32).permute(0, 1, 3, 2)
        feature_global = torch.max(feature, dim=2, keepdim=False)[0]  # BG 1024
        return feature_global.reshape(bs, g, self.encoder_channel)