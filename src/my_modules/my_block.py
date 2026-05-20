import torch
import torch.nn as nn
import torch.nn.functional as F


from src.SEAnet_for_summary.causal_layers_for_summary import (SConv1d,SConvTranspose1d,SConv2d,SConvTranspose2d,SLSTM,
    CausalConv1d,CausalConv2d,CausalConvTranspose1d,CausalConvTranspose2d)


class Cross_Connect_Block(nn.Module):
    def __init__(self, dim ,kernel_size=3,conv_group_ratio: int = -1,norm: str = 'weight_norm'):
        super().__init__()
        if dim//4//conv_group_ratio<1:
            conv_group_ratio = -1
        self.conv_0 = SConv2d(dim, dim//2, kernel_size=kernel_size, norm=norm,
                              groups=dim //2// conv_group_ratio if conv_group_ratio > 0 else 1)
        self.conv_1 = SConv2d(dim//2, dim//2, kernel_size=kernel_size, norm=norm,
                              groups=dim //2// conv_group_ratio if conv_group_ratio > 0 else 1)
        self.conv_2 = SConv2d(dim//2, dim//4, kernel_size=1,dilation=1, norm=norm,
                              groups=dim //4// conv_group_ratio if conv_group_ratio > 0 else 1)
        self.conv_3 = SConv2d(dim//2, dim//4, kernel_size=kernel_size,dilation=2, norm=norm,
                              groups=dim //4// conv_group_ratio if conv_group_ratio > 0 else 1)
        
        self.act = nn.SiLU()
    
    def reset_cache(self):
        self.conv_0.reset_cache()
        self.conv_1.reset_cache()
        # self.conv_2.reset_cache()
        self.conv_3.reset_cache()


    def forward(self, x):
        x_out_0 = self.act(self.conv_0(x))
        x_out_1 = self.act(self.conv_1(x_out_0))
        x_out_2 = self.act(self.conv_2(x_out_0))
        x_out_3 = self.act(self.conv_3(x_out_0))
        x_out = x + torch.cat([x_out_1,x_out_2,x_out_3],dim=1) 
        
        return x_out

    def get_feature(self, x):
        x_out_0 = self.act(self.conv_0(x))
        x_out_1 = self.act(self.conv_1(x_out_0))
        x_out_2 = self.act(self.conv_2(x_out_0))
        x_out_3 = self.act(self.conv_3(x_out_0))
        x_out = x + torch.cat([x_out_1,x_out_2,x_out_3],dim=1) 
        
        return x_out,x_out_0,x_out_1,x_out_2,x_out_3
