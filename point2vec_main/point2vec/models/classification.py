from typing import List, Optional, Tuple

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F


from pl_bolts.optimizers.lr_scheduler import LinearWarmupCosineAnnealingLR
from pytorch_lightning.loggers import WandbLogger
from torchmetrics import Accuracy

from point2vec_main.point2vec.modules.pointnet import PointcloudTokenizer
from point2vec_main.point2vec.modules.transformer import TransformerEncoder
from point2vec_main.point2vec.utils import transforms
from point2vec_main.point2vec.utils.checkpoint import extract_model_checkpoint
from hyptorch.nn import ToPoincare
from hyptorch.pmath import poincare_mean, dist_matrix


class Point2VecClassification(pl.LightningModule):
    def __init__(
        self,
        c_value,
        num_points: int = 1024,
        tokenizer_num_groups: int = 64,
        tokenizer_group_size: int = 32,
        tokenizer_group_radius: float | None = None,
        tokenizer_num_groups2: int = 32,
        tokenizer_group_size2: int = 64,
        tokenizer_group_radius2: float | None = None,
        tokenizer_num_groups3: int = 16,
        tokenizer_group_size3: int = 128,
        tokenizer_group_radius3: float | None = None,
        tokenizer_unfreeze_epoch: int = 0,
        positional_encoding_unfreeze_epoch: int = 0,
        encoder_dim: int = 256,
        encoder_depth: int = 12,
        encoder_heads: int = 6,
        encoder_dropout: float = 0,
        encoder_attention_dropout: float = 0,
        encoder_drop_path_rate: float = 0.2,
        encoder_add_pos_at_every_layer: bool = True,
        encoder_qkv_bias: bool = True,
        encoder_freeze_layers: Optional[List[int]] = None,
        encoder_unfreeze_epoch: int = 0,
        encoder_unfreeze_layers: Optional[List[int]] = None,
        encoder_unfreeze_stepwise: bool = False,
        encoder_unfreeze_stepwise_num_layers: int = 2,
        encoder_learning_rate: Optional[float] = None,
        cls_head: str = "mlp",  # mlp, linear
        cls_head_dim: int = 256,
        cls_head_dropout: float = 0.5,
        cls_head_pooling: str = "mean+max",  # mean+max+cls_token, mean+max, mean, max, cls_token
        loss_label_smoothing: float = 0.2,
        learning_rate: float = 0.001,
        optimizer_adamw_weight_decay: float = 0.05,
        lr_scheduler_linear_warmup_epochs: int = 10,
        lr_scheduler_linear_warmup_start_lr: float = 1e-6,
        lr_scheduler_cosine_eta_min: float = 1e-6,
        pretrained_ckpt_path: str | None = None,
        pretrained_ckpt_ignore_encoder_layers: List[int] = [],
        train_transformations: List[str] = [
            "center",
            "unit_sphere",
        ],  # scale, center, unit_sphere, rotate, translate, height_norm
        val_transformations: List[str] = ["center", "unit_sphere"],
        transformation_scale_min: float = 0.8,
        transformation_scale_max: float = 1.2,
        transformation_scale_symmetries: Tuple[int, int, int] = (1, 0, 1),
        transformation_rotate_dims: List[int] = [1],
        transformation_rotate_degs: Optional[int] = None,
        transformation_translate: float = 0.2,
        transformation_height_normalize_dim: int = 1,
        log_tsne: bool = False,
        log_confusion_matrix: bool = False,
        vote: bool = False,
        vote_num: int = 10,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.train_acc = Accuracy()
        self.val_acc = Accuracy()
        if vote:
            self.val_vote_acc = Accuracy()

        self.val_top_3_acc = Accuracy(top_k=3)
        self.c=c_value

        def build_transformation(name: str) -> transforms.Transform:
            if name == "scale":
                return transforms.PointcloudScaling(
                    min=transformation_scale_min, max=transformation_scale_max
                )
            elif name == "center":
                return transforms.PointcloudCentering()
            elif name == "unit_sphere":
                return transforms.PointcloudUnitSphere()
            elif name == "rotate":
                return transforms.PointcloudRotation(
                    dims=transformation_rotate_dims, deg=transformation_rotate_degs
                )
            elif name == "translate":
                return transforms.PointcloudTranslation(transformation_translate)
            elif name == "height_norm":
                return transforms.PointcloudHeightNormalization(
                    transformation_height_normalize_dim
                )
            else:
                raise RuntimeError(f"No such transformation: {name}")

        self.train_transformations = transforms.Compose(
            [transforms.PointcloudSubsampling(num_points)]
            + [build_transformation(name) for name in train_transformations]
        )
        self.val_transformations = transforms.Compose(
            [transforms.PointcloudSubsampling(num_points)]
            + [build_transformation(name) for name in val_transformations]
        )

        self.tokenizer = PointcloudTokenizer(
            # num_groups=tokenizer_num_groups,
            # group_size=tokenizer_group_size,
            num_groups1=256,
            group_size1=24,
            num_groups2=64,
            group_size2=24,
            num_groups3=32,
            group_size3=24,
            num_groups4=16,
            group_size4=24,
            group_radius=tokenizer_group_radius,
            token_dim=encoder_dim,
        )
        #
        # self.tokenizer2 = PointcloudTokenizer(
        #     num_groups=tokenizer_num_groups2,
        #     group_size=tokenizer_group_size2,
        #     group_radius=tokenizer_group_radius2,
        #     token_dim=encoder_dim,
        # )
        #
        # self.tokenizer3 = PointcloudTokenizer(
        #     num_groups=tokenizer_num_groups3,
        #     group_size=tokenizer_group_size3,
        #     group_radius=tokenizer_group_radius3,
        #     token_dim=encoder_dim,
        # )


        self.positional_encoding = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, encoder_dim),
        )

        dpr = [
            x.item() for x in torch.linspace(0, encoder_drop_path_rate, encoder_depth)
        ]
        self.encoder = TransformerEncoder(
            c=self.c,
            embed_dim=encoder_dim,
            depth=encoder_depth,
            num_heads=encoder_heads,
            qkv_bias=encoder_qkv_bias,
            drop_rate=encoder_dropout,
            attn_drop_rate=encoder_attention_dropout,
            drop_path_rate=dpr,
            add_pos_at_every_layer=encoder_add_pos_at_every_layer,
        )



        self.first_cls_head_dim = 2 * encoder_dim
        self.loss_func = nn.CrossEntropyLoss(label_smoothing=loss_label_smoothing)

        self.max_acc = 0
        self.max_macc = 0
    def setup(self, stage: Optional[str] = None) -> None:
        if self.hparams.cls_head == "mlp":  # type: ignore
            self.cls_head = nn.Sequential(
                nn.Linear(
                    self.first_cls_head_dim, self.hparams.cls_head_dim, bias=False  # type: ignore
                ),  # bias can be False because of batch norm following
                nn.BatchNorm1d(self.hparams.cls_head_dim),  # type: ignore
                nn.ReLU(),
                nn.Dropout(self.hparams.cls_head_dropout),  # type: ignore
                nn.Linear(self.hparams.cls_head_dim, self.hparams.cls_head_dim, bias=False),  # type: ignore
                nn.BatchNorm1d(self.hparams.cls_head_dim),  # type: ignore
                nn.ReLU(),
                nn.Dropout(self.hparams.cls_head_dropout),  # type: ignore
                nn.Linear(self.hparams.cls_head_dim, self.trainer.datamodule.num_classes),  # type: ignore
            )
        elif self.hparams.cls_head == "linear":  # type: ignore
            self.cls_head = nn.Linear(self.first_cls_head_dim, self.trainer.datamodule.num_classes)  # type: ignore

        self.val_macc = Accuracy(num_classes=self.trainer.datamodule.num_classes, average="macro")  # type: ignore

        if self.hparams.pretrained_ckpt_path is not None:  # type: ignore
            self.load_pretrained_checkpoint(self.hparams.pretrained_ckpt_path)  # type: ignore

        # freeze encoder here, will unfreeze again in `on_train_epoch_start`
        if self.hparams.encoder_freeze_layers is not None:  # type:ignore
            assert self.hparams.encoder_unfreeze_stepwise == False  # type: ignore
            assert isinstance(self.encoder, TransformerEncoder)
            for i in self.hparams.encoder_freeze_layers:  # type:ignore
                self.encoder.blocks[i].requires_grad_(False)
        else:
            self.encoder.requires_grad_(False)

        self.tokenizer.requires_grad_(False)
        self.positional_encoding.requires_grad_(False)

        for logger in self.loggers:
            if isinstance(logger, WandbLogger):
                logger.watch(self)
                logger.experiment.define_metric("val_acc", summary="last,max")
                logger.experiment.define_metric("val_top_3_acc", summary="last,max")
                logger.experiment.define_metric("val_macc", summary="last,max")


    def forward(self, points: torch.Tensor) -> torch.Tensor:
        # points: (B, N, 3)
        tokens: torch.Tensor  # (B, T, C)
        centers: torch.Tensor  # (B, T, 3)

        tokens, centers = self.tokenizer(points)
        # tokens2, centers2 = self.tokenizer2(points)
        # tokens3, centers3 = self.tokenizer3(points)  # (B, T, C), (B, T, 3)
        #
        # total_token = torch.cat((tokens, tokens2, tokens3), dim=1)
        # total_center = torch.cat((centers, centers2, centers3), dim=1)
        # tokens = total_token
        # centers = total_center
        pos_embeddings = self.positional_encoding(centers)

        if self.hparams.cls_head_pooling in ["cls_token", "mean+max+cls_token"]:  # type: ignore
            B, T, C = tokens.shape
            tokens = torch.cat(
                [self.cls_token.reshape(1, 1, C).expand(B, -1, -1), tokens], dim=1
            )
            pos_embeddings = torch.cat(
                [self.cls_pos.reshape(1, 1, C).expand(B, -1, -1), pos_embeddings], dim=1
            )
        # pos_embeddings = torch.cat((pos_embeddings,pos_embeddings),dim=2)

        # T0
        # tokens = self.encoder(tokens, pos_embeddings).last_hidden_state
        # max_features = torch.max(tokens, dim=1).values
        # mean_features = torch.mean(tokens, dim=1)
        # embedding = torch.cat([max_features, mean_features], dim=-1)

        # na+res
        res = torch.max(tokens, dim=1).values
        tokens = self.encoder(tokens, pos_embeddings).last_hidden_state
        EA = torch.max(tokens, dim=1).values
        embedding = torch.cat([EA, res], dim=-1)

        return embedding



