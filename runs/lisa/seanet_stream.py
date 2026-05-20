import typing as tp

import numpy as np
import torch.nn as nn
import torch
from torch.nn import functional as F
import sys
sys.path.insert(0, "/root/hjk/lisa_release_root/")
from src.SEAnet_for_summary.causal_layers_for_summary import (SConv1d,SConvTranspose1d,SConv2d,SConvTranspose2d,SLSTM,
    CausalConv1d,CausalConv2d,CausalConvTranspose1d,CausalConvTranspose2d)

from src.my_modules.my_block import Cross_Connect_Block

from src.SEAnet_for_summary.activations import get_activation

class ReshapeModule_Encoder(nn.Module):
    def __init__(self, dim=2):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return torch.squeeze(x, dim=self.dim)


class SEANetEncoder2d(nn.Module):
    def __init__(self, input_size: int = 1, dimension: int = 128, n_filters: int = 32, n_residual_layers: int = 1,
                 ratios: tp.List[tp.Tuple[int, int]] = [(4, 1), (4, 1), (4, 2), (4, 1)],
                 activation: str = 'ELU', activation_params: dict = {'alpha': 1.0},
                 norm: str = 'weight_norm', norm_params: tp.Dict[str, tp.Any] = {}, kernel_size: int = 7,
                 last_kernel_size: int = 5, residual_kernel_size: int = 3, dilation_base: int = 2, causal: bool = False,
                 pad_mode: str = 'reflect', true_skip: bool = False, compress: int = 2,
                 seq_model: str = "lstm", seq_layer_num: int = 2, res_seq=True, conv_group_ratio: int = -1,
                 dw_conv_group_ratio: int = -1,last_conv_group_ratio=-1):
        super().__init__()
        self.channels = input_size
        self.dimension = dimension
        self.n_filters = n_filters
        self.ratios = list(reversed(ratios))
        del ratios
        self.n_residual_layers = n_residual_layers
        self.hop_length = np.prod([x[1] for x in self.ratios])

        mult = 1
        self.first_conv = SConv2d(input_size, mult * n_filters, kernel_size, norm=norm)

        mult = 1
        blocks: tp.List[nn.Module] = []

        for i,(freq_ratio, time_ratio) in enumerate(self.ratios):
            if i == 1: #单独改变某一层的通道数
                for j in range(n_residual_layers):
                    blocks += [
                        Cross_Connect_Block(mult * n_filters,conv_group_ratio=conv_group_ratio)]
            else:
                for j in range(n_residual_layers):
                    blocks += [
                        Cross_Connect_Block(mult * n_filters,conv_group_ratio=conv_group_ratio)]
            mult *= 2
        self.blocks = nn.ModuleList(blocks)


        mult = 1
        downsamples = []
        for i,(freq_ratio, time_ratio) in enumerate(self.ratios):
            if i==1: #单独改变某一层的通道数
                downsamples += [
                    nn.Sequential(
                    get_activation(activation, **{**activation_params, "channels": mult * n_filters}),
                    SConv2d(mult * n_filters, mult * n_filters * 2,
                            kernel_size=(freq_ratio*2, time_ratio*2),
                            stride=(freq_ratio, time_ratio), norm=norm,
                            groups=max(mult * n_filters // 2 // dw_conv_group_ratio,1) if dw_conv_group_ratio > 0 else 1),
                            )
                ]
            else:
                downsamples += [
                    nn.Sequential(
                    get_activation(activation, **{**activation_params, "channels": mult * n_filters}),
                    SConv2d(mult * n_filters, mult * n_filters * 2,
                            kernel_size=(freq_ratio*2, time_ratio*2),
                            stride=(freq_ratio, time_ratio), norm=norm,
                            groups=max(mult * n_filters // 2 // dw_conv_group_ratio,1) if dw_conv_group_ratio > 0 else 1),
                            )
                ]
            mult *= 2
        self.downsamples = nn.ModuleList(downsamples)

        self.reshape = ReshapeModule_Encoder(dim=2)

        if seq_model == "lstm":
            # lstm 通道减半，用于控制参数量
            self.seq_model = SLSTM(mult * n_filters//2, num_layers=seq_layer_num, skip=res_seq)
        else:
            self.seq_model = None

        self.linear1=nn.Sequential(nn.Linear(mult * n_filters, mult * n_filters//2),
                              nn.LayerNorm(mult * n_filters//2))
        self.linear2=nn.Sequential(nn.Linear(mult * n_filters//2, mult * n_filters),
                              nn.LayerNorm(mult * n_filters))

        self.last_conv = nn.Sequential(
            get_activation(activation, **{**activation_params, "channels": mult * n_filters}),
            SConv1d(mult * n_filters, dimension,
                    kernel_size=last_kernel_size,
                    norm=norm,
                    groups=max(min(mult * n_filters,dimension) // last_conv_group_ratio,1) if last_conv_group_ratio > 0 else 1
                    ),
                    )

    @property
    def input_size(self):
        return self.channels

    def output_size(self):
        return self.dimension

    def reset_cache(self):
        self.first_conv.reset_cache()
        for block in self.blocks:
            block.reset_cache()
        for downsample in self.downsamples:
            downsample[1].reset_cache()
        if self.seq_model is not None:
            self.seq_model.reset_cache()
        self.last_conv[1].reset_cache()

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)

        x = self.first_conv(x)
        for i in range(len(self.ratios)):
            
            for j in range(self.n_residual_layers):
                x = self.blocks[self.n_residual_layers * i + j](x)
            x = self.downsamples[i](x)

        x = self.reshape(x)
        if self.seq_model is not None:
            x = x.permute(0,2,1)
            x = self.linear1(x)
            x = x.permute(0,2,1)

            x = self.seq_model(x)

            x = x.permute(0,2,1)
            x = self.linear2(x)
            x = x.permute(0,2,1)

        x = self.last_conv(x)

        return x
    
    def get_feature(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)

        x = self.first_conv(x)
        for i in range(len(self.ratios)):
            if i == 3:
                for j in range(self.n_residual_layers):
                    x_out,x_out_0,x_out_1,x_out_2,x_out_3 = self.blocks[self.n_residual_layers * i + j].get_feature(x)
                    return x_out,x_out_0,x_out_1,x_out_2,x_out_3
            else:
                for j in range(self.n_residual_layers):
                    x = self.blocks[self.n_residual_layers * i + j](x)
            x = self.downsamples[i](x)


        x = self.reshape(x)
        if self.seq_model is not None:

            x = x.permute(0,2,1)
            x = self.linear1(x)
            x = x.permute(0,2,1)

            x = self.seq_model(x)

            x = x.permute(0,2,1)
            x = self.linear2(x)
            x = x.permute(0,2,1)

        x = self.last_conv(x)

        return x

class ReshapeModule_Decoder(nn.Module):
    def __init__(self, dim=2):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return torch.unsqueeze(x, dim=self.dim)

class Freq_Padding_Module_Decoder(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        x = F.pad(x, (0, 0, 0, 1))
        return x

class Freq_Cutting_Module_Decoder(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        x = x[:,:,:-1,:]
        return x

class SEANetDecoder2d(nn.Module):
    def __init__(self, input_size: int = 128, channels: int = 1, n_filters: int = 32, n_residual_layers: int = 1,
                 ratios: tp.List[tp.Tuple[int, int]] = [(4, 1), (4, 1), (4, 2), (4, 1)],
                 activation: str = 'ELU', activation_params: dict = {'alpha': 1.0},
                 final_activation: tp.Optional[str] = None, final_activation_params: tp.Optional[dict] = None,
                 norm: str = 'weight_norm', norm_params: tp.Dict[str, tp.Any] = {}, kernel_size: int = 5,
                 last_kernel_size: int = 7, residual_kernel_size: int = 3, dilation_base: int = 2, causal: bool = False,
                 pad_mode: str = 'reflect', true_skip: bool = False, compress: int = 2,
                 seq_model: str = 'lstm', seq_layer_num: int = 2, trim_right_ratio: float = 1.0, res_seq=True,
                 last_out_padding: tp.List[tp.Union[int, int]] = [(0, 1), (0, 0)],
                 tr_conv_group_ratio: int = -1, conv_group_ratio: int = -1,first_conv_group_ratio=-1,
                 freq_pad = True,freq_cut=False):
        super().__init__()
        self.dimension = input_size
        self.channels = channels
        self.n_filters = n_filters
        self.ratios = ratios
        del ratios
        self.n_residual_layers = n_residual_layers
        self.hop_length = np.prod([x[1] for x in self.ratios])

        self.freq_pad = freq_pad
        self.freq_cut = freq_cut


        mult = int(2 ** len(self.ratios))

        self.first_conv = SConv1d(input_size, mult * n_filters, kernel_size, norm=norm,
                                  groups=max(min(mult * n_filters,input_size) // first_conv_group_ratio,1) if first_conv_group_ratio > 0 else 1)
        if seq_model == 'lstm':
            # lstm 通道减半，用于控制参数量
            self.seq_model = SLSTM(mult * n_filters//2, num_layers=seq_layer_num, skip=res_seq)
        else:
            self.seq_model = None

        self.linear1=nn.Sequential(nn.Linear(mult * n_filters, mult * n_filters//2),
                              nn.LayerNorm(mult * n_filters//2))
        self.linear2=nn.Sequential(nn.Linear(mult * n_filters//2, mult * n_filters),
                              nn.LayerNorm(mult * n_filters))

        self.reshape = ReshapeModule_Decoder(dim=2)

        

        upsamples = []
        mult = int(2 ** len(self.ratios))
        for i, (freq_ratio, time_ratio) in enumerate(self.ratios):
            if i==1: #单独改变某一层通道
                upsamples += [nn.Sequential(
                    get_activation(activation, **{**activation_params, "channels": mult * n_filters}),
                    SConvTranspose2d(mult * n_filters, mult * n_filters // 2,
                                    kernel_size=(freq_ratio * 2, time_ratio * 2),
                                    stride=(freq_ratio, time_ratio),
                                    norm=norm,
                                    output_padding=0,
                                    groups=max(mult * n_filters // 2 // tr_conv_group_ratio,1) if tr_conv_group_ratio > 0 else 1),
                                    )
                ]
            else:
                upsamples += [nn.Sequential(
                    get_activation(activation, **{**activation_params, "channels": mult * n_filters}),
                    SConvTranspose2d(mult * n_filters, mult * n_filters // 2,
                                    kernel_size=(freq_ratio * 2, time_ratio * 2),
                                    stride=(freq_ratio, time_ratio),
                                    norm=norm,
                                    output_padding=0,
                                    groups=max(mult * n_filters // 2 // tr_conv_group_ratio,1) if tr_conv_group_ratio > 0 else 1),
                                    )
                ]
            mult //= 2
        self.upsamples = nn.ModuleList(upsamples)

        blocks = []
        mult = int(2 ** len(self.ratios))
        for i, (freq_ratio, time_ratio) in enumerate(self.ratios):
            if i==1:   #单独改变某一层通道
                for j in range(n_residual_layers):
                    blocks += [
                        Cross_Connect_Block(mult * n_filters//2,conv_group_ratio=conv_group_ratio)]
            else:
                for j in range(n_residual_layers):
                    blocks += [
                        Cross_Connect_Block(mult * n_filters//2,conv_group_ratio=conv_group_ratio)]
            mult //= 2
        self.blocks = nn.ModuleList(blocks)

        self.freq_padding = Freq_Padding_Module_Decoder()
        self.freq_cutting = Freq_Cutting_Module_Decoder()

        self.last_conv = nn.Sequential(
            get_activation(activation, **{**activation_params, "channels": n_filters}),
            SConv2d(n_filters, channels, last_kernel_size, norm=norm),
            )


    def output_size(self):
        return self.channels

    def reset_cache(self):
        self.first_conv.reset_cache()
        if self.seq_model is not None:
            self.seq_model.reset_cache()
        for upsample in self.upsamples:
            upsample[1].reset_cache()
        for block in self.blocks:
            block.reset_cache()
        self.last_conv[1].reset_cache()


    def forward(self, z):
        x = z
        x = self.first_conv(x)
        if self.seq_model is not None:
            x = x.permute(0,2,1)
            x = self.linear1(x)
            x = x.permute(0,2,1)

            x = self.seq_model(x)

            x = x.permute(0,2,1)
            x = self.linear2(x)
            x = x.permute(0,2,1)

        x = self.reshape(x)
        for i in range(len(self.ratios)):

            x = self.upsamples[i](x)
            if i == len(self.ratios) - 1 and self.freq_pad:
                x = self.freq_padding(x)
            if i == len(self.ratios) - 2 and self.freq_cut:
                x = self.freq_cutting(x)
            for j in range(self.n_residual_layers):
                x = self.blocks[self.n_residual_layers * i + j](x)

        y = self.last_conv(x)

        return y
