import typing as tp

import numpy as np
import torch.nn as nn
import torch
from torch.nn import functional as F

from src.SEAnet_for_summary.causal_layers_for_summary import (SConv1d,SConvTranspose1d,SConv2d,SConvTranspose2d,SLSTM,
    CausalConv1d,CausalConv2d,CausalConvTranspose1d,CausalConvTranspose2d)

from .activations import get_activation


class SEANetResnetBlock(nn.Module):
    def __init__(self, dim: int, kernel_sizes: tp.List[int] = [3, 1], dilations: tp.List[int] = [1, 1],
                 activation: str = 'ELU', activation_params: dict = {'alpha': 1.0},
                 norm: str = 'weight_norm', norm_params: tp.Dict[str, tp.Any] = {}, causal: bool = False,
                 pad_mode: str = 'reflect', compress: int = 2, true_skip: bool = True,conv_group_ratio=-1):
        super().__init__()
        assert len(kernel_sizes) == len(dilations), 'Number of kernel sizes should match number of dilations'
        act = getattr(nn, activation)
        hidden = dim // compress
        block = []
        for i, (kernel_size, dilation) in enumerate(zip(kernel_sizes, dilations)):
            in_chs = dim if i == 0 else hidden
            out_chs = dim if i == len(kernel_sizes) - 1 else hidden
            block += [
                act(**activation_params),
                SConv1d(in_chs, out_chs, kernel_size=kernel_size, dilation=dilation,
                        groups=max(min(in_chs, out_chs) // conv_group_ratio,1) if conv_group_ratio > 0 else 1,
                        norm=norm),
            ]
        self.block = nn.Sequential(*block)
        self.shortcut: nn.Module
        if true_skip:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = SConv1d(dim, dim, kernel_size=1, norm=norm)

    def reset_cache(self):
        for single_block in self.block:
            if isinstance(single_block, CausalConv1d):
                single_block.reset_cache()

    def forward(self, x):
        return self.shortcut(x) + self.block(x)

