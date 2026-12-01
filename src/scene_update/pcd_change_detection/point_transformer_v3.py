# Modified from pointcept/models/point_transformer_v3/point_transformer_v3m1_base.py

from functools import partial

import numpy as np
import spconv.pytorch as spconv
import torch.nn as nn
from pointcept.models.modules import PointModule, PointSequential
from pointcept.models.utils.structure import Point
from pointcept.models.point_transformer_v3.point_transformer_v3m1_base import (
    Block,
    SerializedPooling,
    SerializedUnpooling,
)

#############
# EMBEDDING #
#############


class EmbeddingSPConv(PointModule):

    def __init__(self, in_channels, embed_channels):

        super().__init__()

        self.stem = PointSequential(
            conv=spconv.SubMConv3d(
                in_channels,
                embed_channels,
                kernel_size=5,
                padding=1,
                bias=False,
                indice_key="stem",
            ),
            norm=nn.BatchNorm1d(
                embed_channels,
                eps=1e-3,
                momentum=0.01,
            ),
            act=nn.GELU(),
        )

    def forward(self, point):
        point = self.stem(point)
        return point


class Encoder(PointModule):

    def __init__(
        self,
        order=["z", "z-trans"],
        stride=(2, 2, 2, 2),
        enc_depths=(2, 2, 2, 6, 2),
        enc_channels=(64, 64, 64, 128, 256),
        enc_num_head=(2, 4, 8, 16, 32),
        enc_patch_size=(512, 512, 512, 512, 512),
    ):

        super().__init__()

        num_stages = len(enc_channels)
        num_blocks = sum(enc_depths)
        cum_blocks = np.r_[0, np.cumsum(enc_depths)]
        drop_rates = np.linspace(0, 0.3, num_blocks)

        bn_layer = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)

        encs = []
        for ith_stage in range(num_stages):

            _s = cum_blocks[ith_stage]
            _e = cum_blocks[ith_stage + 1]
            _drop_rates = drop_rates[_s:_e]

            enc = []
            if ith_stage > 0:
                pool = SerializedPooling(
                    in_channels=enc_channels[ith_stage - 1],
                    out_channels=enc_channels[ith_stage],
                    stride=stride[ith_stage - 1],
                    norm_layer=bn_layer,
                    act_layer=nn.GELU,
                )
                enc.append(pool)

            for ith_block in range(enc_depths[ith_stage]):

                blk = Block(
                    channels=enc_channels[ith_stage],
                    num_heads=enc_num_head[ith_stage],
                    patch_size=enc_patch_size[ith_stage],
                    mlp_ratio=4,
                    qkv_bias=True,
                    qk_scale=None,
                    attn_drop=0.0,
                    proj_drop=0.0,
                    drop_path=_drop_rates[ith_block],
                    norm_layer=nn.LayerNorm,
                    act_layer=nn.GELU,
                    pre_norm=True,
                    order_index=ith_block % len(order),
                    cpe_indice_key=f"stage{ith_stage}",
                    enable_rpe=False,
                    enable_flash=True,
                    upcast_attention=False,
                    upcast_softmax=False,
                )
                enc.append(blk)
            enc = PointSequential(*enc)
            encs.append(enc)

        self.encs = PointSequential(*encs)

    def forward(self, point):
        point = self.encs(point)
        return point


class Decoder(PointModule):

    def __init__(
        self,
        order=["z", "z-trans"],
        dec_depths=(2, 2, 2, 2),
        enc_channels=(64, 64, 64, 128, 256),
        dec_channels=(64, 64, 128, 256, 256),
        dec_num_head=(4, 4, 8, 16),
        dec_patch_size=(512, 512, 512, 512),
    ):

        super().__init__()

        # decoder

        num_stages = len(dec_channels)
        num_blocks = sum(dec_depths)
        cum_blocks = np.r_[0, np.cumsum(dec_depths)]
        drop_rates = np.linspace(0.3, 0, num_blocks)

        bn_layer = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)

        decs = []
        for ith_stage in range(num_stages - 2, -1, -1):

            _s = cum_blocks[ith_stage]
            _e = cum_blocks[ith_stage + 1]
            _drop_rates = drop_rates[_s:_e]

            dec = []
            unpool = SerializedUnpooling(
                in_channels=dec_channels[ith_stage + 1],
                skip_channels=enc_channels[ith_stage],
                out_channels=dec_channels[ith_stage],
                norm_layer=bn_layer,
                act_layer=nn.GELU,
            )
            dec.append(unpool)

            for ith_block in range(dec_depths[ith_stage]):
                blk = Block(
                    channels=dec_channels[ith_stage],
                    num_heads=dec_num_head[ith_stage],
                    patch_size=dec_patch_size[ith_stage],
                    mlp_ratio=4,
                    qkv_bias=True,
                    qk_scale=None,
                    attn_drop=0.0,
                    proj_drop=0.0,
                    drop_path=_drop_rates[ith_block],
                    norm_layer=nn.LayerNorm,
                    act_layer=nn.GELU,
                    pre_norm=True,
                    order_index=ith_block % len(order),
                    cpe_indice_key=f"stage{ith_stage}",
                    enable_rpe=False,
                    enable_flash=True,
                    upcast_attention=False,
                    upcast_softmax=False,
                )
                dec.append(blk)
            dec = PointSequential(*dec)
            decs.append(dec)

        self.decs = PointSequential(*decs)

    def forward(self, point):
        point = self.decs(point)
        return point


class PointTransformerV3(PointModule):

    def __init__(
        self,
        in_channels=3,
        order=["z", "z-trans"],
        stride=(2, 2, 2, 2),
        enc_depths=(2, 2, 2, 6, 2),
        enc_channels=(64, 64, 64, 128, 256),
        enc_num_head=(2, 4, 8, 16, 32),
        enc_patch_size=(512, 512, 512, 512, 512),
        dec_depths=(2, 2, 2, 2),
        dec_channels=(64, 64, 128, 256, 256),
        dec_num_head=(4, 4, 8, 16),
        dec_patch_size=(512, 512, 512, 512),
    ):

        super().__init__()

        self.order = order
        self.embedding = EmbeddingSPConv(in_channels, enc_channels[0])
        self.encoder = Encoder(
            order=order,
            stride=stride,
            enc_depths=enc_depths,
            enc_channels=enc_channels,
            enc_num_head=enc_num_head,
            enc_patch_size=enc_patch_size,
        )
        self.decoder = Decoder(
            order,
            dec_depths=dec_depths,
            enc_channels=enc_channels,
            dec_channels=dec_channels,
            dec_num_head=dec_num_head,
            dec_patch_size=dec_patch_size,
        )

    def forward(self, data_dict):

        point = Point(data_dict)

        point.serialization(
            order=self.order,
            shuffle_orders=False,
        )
        point.sparsify()

        point = self.embedding(point)
        point = self.encoder(point)
        point = self.decoder(point)
        return point
