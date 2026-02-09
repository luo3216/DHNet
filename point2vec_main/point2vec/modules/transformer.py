from dataclasses import dataclass
from typing import List, Optional
from point2vec_main.point2vec.core.manifolds import Oblique
import torch
import torch.nn as nn
from timm.models.layers import DropPath
from torch import nn
from hyptorch.nn import ToPoincare
from hyptorch.pmath import mobius_matvec
import torch.nn.functional as F

class Mlp(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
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

class MaskAttention(nn.Module):

    def __init__(self, feature_dim, local_window):
        super().__init__()
        self.feature_dim = feature_dim
        self.local_window = local_window
        self.query_layer = torch.nn.Linear(feature_dim, feature_dim)
        self.key_layer = torch.nn.Linear(feature_dim, feature_dim)
        self.value_layer = torch.nn.Linear(feature_dim, feature_dim)

        self.query_conv = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.key_conv = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.value_conv = nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        batch_size, seq_len, _ = x.size()

        q = self.query_layer(x)
        k = self.key_layer(x)
        v = self.value_layer(x)

        # 创建局部遮蔽矩阵
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=self.local_window // 2 + 1) + \
               torch.tril(torch.ones(seq_len, seq_len), diagonal=-self.local_window // 2 - 1)
        mask = mask.bool().to(x.device)  # 转为布尔类型并移至设备

        # 计算注意力分数
        scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.feature_dim, dtype=torch.float32))
        scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float('-inf'))

        # 计算注意力权重
        attention_weights = F.softmax(scores, dim=-1)

        # 应用注意力权重
        output = torch.matmul(attention_weights, v)

        return output.squeeze(0),attention_weights

class Attention(nn.Module):
    def __init__(
        self,
        dim,
        c,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        # self.qkv = nn.Linear(dim, dim , bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.linear_c = nn.Linear(1, 1)
        self.c0 = torch.randn(1).cuda()
        self.c=c
        self.e2p=ToPoincare(self.c, train_c=False, train_x=False)

    def forward(self, x):
        # B, N, C = x.shape
        # qkv = (
        #     self.qkv(x)
        #     .reshape(B, N, 3, self.num_heads, C // self.num_heads)
        #     .permute(2, 0, 3, 1, 4)
        # )
        # q, k, v = qkv[0], qkv[1], qkv[2]
        #
        # attn = (q @ k.transpose(-2, -1)) * self.scale
        # attn = attn.softmax(dim=-1)
        # _attn = attn
        # attn = self.attn_drop(attn)
        #
        # x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        # x = self.proj(x)
        # x = self.proj_drop(x)
        # return x, _attn


        B, N, C = x.shape
        qkv = (
            self.qkv(x)
                .reshape(B, N, 3, self.num_heads, C // self.num_heads)
                .permute(2, 0, 3, 1, 4)
        )
        q, k, v = self.e2p(qkv[0]), self.e2p(qkv[1]), qkv[2]
       #q, k, v = qkv[0], qkv[1], qkv[2]

        attn = mobius_matvec(k, q,self.c).softmax(dim=-1)
        # attn = torch.matmul(k, q.transpose(-2, -1)).softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)#这一步还可双曲改写
        x = self.proj(x)
        x = self.proj_drop(x)
        return x, attn

class Attentionwangmuyu(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        # self.qkv = nn.Linear(dim, dim , bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.linear_c = nn.Linear(1, 1)
        self.c0 = torch.randn(1).cuda()

    def forward(self, x):
        # B, N, C = x.shape
        # qkv = (
        #     self.qkv(x)
        #     .reshape(B, N, 3, self.num_heads, C // self.num_heads)
        #     .permute(2, 0, 3, 1, 4)
        # )
        # q, k, v = qkv[0], qkv[1], qkv[2]
        #
        # attn = (q @ k.transpose(-2, -1)) * self.scale
        # attn = attn.softmax(dim=-1)
        # _attn = attn
        # attn = self.attn_drop(attn)
        #
        # x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        # x = self.proj(x)
        # x = self.proj_drop(x)
        # return x, _attn


        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]
        # v = self.qkv(x)
        M = Oblique()
        qM = M.proj(q)
        kM = M.proj(k)
        attn = (M.dist(qM, kM).neg())
        _attn = attn.softmax(dim=-1)
        attn = self.attn_drop(_attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x, _attn


        # B, N, C = x.shape
        # qkv = (
        #     self.qkv(x)
        #     .reshape(B, N, 3, self.num_heads, C // self.num_heads)
        #     .permute(2, 0, 3, 1, 4)
        # )
        # q, k, v = qkv[0], qkv[1], qkv[2]
        # c = torch.sigmoid(self.linear_c(self.c0))
        # self.e2p = ToPoincare(c=c, train_c=False, train_x=False)  # 5shot 采用0.005,1shot 采用0.01
        # v = self.qkv(x)
        #
        # qM = self.e2p(q)  # x维度为3维
        # kM = self.e2p(k)  # x维度为3维
        # attn = mobius_matvec(qM, kM)
        #
        # attn = attn.softmax(dim=-1)
        # attn = self.attn_drop(attn)
        #
        # x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        # x = self.proj(x)
        # x = self.proj_drop(x)
        # return x, attn


class Block(nn.Module):
    def __init__(
        self,
        dim,
        c,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
    ):

        super().__init__()

        mlp_hidden_dim = int(dim * mlp_ratio)
        self.c=c

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        # ATTENTION BLOCK
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            c=self.c,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
        )

        #Novel Attention
        # self.attn=MaskAttention(feature_dim=256, local_window=16)

        # MLP BLOCK
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

    def forward(self, x) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _x, attn = self.attn(self.norm1(x))
        x = x + self.drop_path(_x)
        ffn = self.mlp(self.norm2(x))
        x = x + self.drop_path(ffn)
        return x, attn, ffn


@dataclass()
class TransformerEncoderOutput:
    last_hidden_state: torch.Tensor  # (B, T, C)
    hidden_states: Optional[List[torch.Tensor]] = None  # [(B, T, C)]
    attentions: Optional[List[torch.Tensor]] = None  # [(B, H, T)]
    ffns: Optional[List[torch.Tensor]] = None  # [(B, T, C)]


class TransformerEncoder(nn.Module):
    def __init__(
        self,
        c,
        embed_dim=768,
        depth=4,
        num_heads=12,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate: float | List[float] = 0.0,
        add_pos_at_every_layer=False,
    ):
        super().__init__()
        self.c=c
        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    c=self.c,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=drop_path_rate[i]
                    if isinstance(drop_path_rate, list)
                    else drop_path_rate,
                )
                for i in range(depth)
            ]
        )

        # output norm
        self.norm = nn.LayerNorm(embed_dim)

        self.add_pos_at_every_layer = add_pos_at_every_layer

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        return_hidden_states: bool = False,
        return_attentions: bool = False,
        return_ffns: bool = False,
    ) -> TransformerEncoderOutput:
        hidden_states = [] if return_hidden_states else None
        attentions = [] if return_attentions else None
        ffns = [] if return_ffns else None
        if not self.add_pos_at_every_layer:
            x = x + pos
        for block in self.blocks:
            if self.add_pos_at_every_layer:
                x = x + pos
            x, attn, ffn = block(x)
            if return_hidden_states:
                assert hidden_states is not None
                hidden_states.append(x)
            if return_attentions:
                assert attentions is not None
                attentions.append(attn)
            if return_ffns:
                assert ffns is not None
                ffns.append(ffn)
        x = self.norm(x)
        return TransformerEncoderOutput(x, hidden_states, attentions, ffns)
