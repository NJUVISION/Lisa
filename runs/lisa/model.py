import os
import math
import torch
import time
from torch import nn
import torch.nn.functional as F
import copy
import torchaudio

import sys
sys.path.insert(0, "/root/hjk/lisa_release_root/")

from seanet_stream import SEANetEncoder2d ,SEANetDecoder2d
from src.SEAnet_for_summary.causal_layers_for_summary import STFT

from src.my_modules.my_quant import Conv_Rvq_2_Flex

class Audio_Codec(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.encoder = SEANetEncoder2d(ratios = [[4, 1], [4, 2],[4, 2], [5, 1]],
                                        n_filters=32,
                                        dilation_base= 1,
                                        conv_group_ratio=16,
                                        dw_conv_group_ratio=8,
                                        input_size= 3,
                                        last_kernel_size = 3,
                                        causal= True,
                                        seq_model = "lstm",
                                        dimension=128)
        self.decoder = SEANetDecoder2d(ratios = [[4, 1], [4, 2],[4, 2], [5, 1]],
                                        n_filters=32,
                                        dilation_base= 1,
                                        conv_group_ratio=-1,
                                        tr_conv_group_ratio=16,
                                        last_out_padding = [(0, 0), (0, 0)],
                                        kernel_size=3,
                                        causal= True,
                                        channels= 3,
                                        seq_model = "lstm",
                                        input_size=128,
                                        freq_pad=False)

        self.stft = STFT(n_fft=self.config.n_fft, hop_size=self.config.hop_length,win_size=self.config.win_length,win_type="hann")



        self.quantizer = Conv_Rvq_2_Flex(dim=128,num=self.config.nq,conv_group_ratio=-1,
                 codebook_size=1024,num_quantizers=2,sampling_rate=16000,
                 rand_num_quant= [1,1,1,2],encoder_hop_length= 640)


    def enc_trans_func(self,x):
        x = x.squeeze(1)
        x = self.stft.causal_forward(x)
        x = x.unsqueeze(1)
        return x
    
    def dec_trans_func(self,x):
        x = x.squeeze(1)
        x = self.stft.inverse(x)
        x = x.unsqueeze(1)
        return x

    def quantize_ste(self, x):
        return x.round()-x.detach()+x

    def reset_cache(self):
        """ 清除缓存，通常在一个 batch 开始或 stream 结束时调用 """
        self.encoder.reset_cache()
        self.decoder.reset_cache()
        self.stft.reset_cache()
        self.quantizer.reset_cache()

    def forward(self,x,bandwidth=None):
        l2Loss = torch.nn.MSELoss(reduction='mean')

        x = x.unsqueeze(dim=1)

        # mag_phase
        x_complex = self.enc_trans_func(x)
        x_mag = torch.abs(x_complex)
        x_log_mag = torch.log(torch.clamp(x_mag, min=1e-6))
        x_phase = x_complex / torch.clamp(x_mag, min=1e-6)
        x = torch.cat([x_log_mag, x_phase.real, x_phase.imag], dim=1)

        # encoder
        y = self.encoder(x)
        
        # quantize
        if bandwidth is not None:
            bandwidth = bandwidth//self.config.nq
        y_hat,vq_loss = self.quantizer(y,bandwidth)

        # decoder
        x_hat = self.decoder(y_hat)

        # mag_phase
        x_hat_list = torch.split(x_hat, x_hat.shape[1] // 3, dim=1)
        x_mag = F.softplus(x_hat_list[0])
        x_phase = torch.complex(x_hat_list[1], x_hat_list[2])
        x_hat = x_mag * x_phase

        x_hat = self.dec_trans_func(x_hat)

        x_hat = x_hat.squeeze(1)

        return x_hat , vq_loss


    def encode(self,x):

        x = x.unsqueeze(dim=1)

        # mag_phase
        x_complex = self.enc_trans_func(x)
        x_mag = torch.abs(x_complex)
        x_log_mag = torch.log(torch.clamp(x_mag, min=1e-6))
        x_phase = x_complex / torch.clamp(x_mag, min=1e-6)
        x = torch.cat([x_log_mag, x_phase.real, x_phase.imag], dim=1)

        # encoder
        y = self.encoder(x) # 8,3,257,8->8,128,4
        return y
    
    def quant(self,y,bandwidth):
        # quantize
        if bandwidth is not None:
            bandwidth = bandwidth//self.config.nq
        y_hat, vq_loss = self.quantizer(y,bandwidth)
        return y_hat,vq_loss
    
    def quant_encode(self,y,bandwidth):
        if bandwidth is not None:
            bandwidth = bandwidth//self.config.nq
        indices = self.quantizer.encode(y,bandwidth)
        return indices

    def quant_decode(self,indices):
        y_hat = self.quantizer.decode(indices)
        return y_hat
    
    def quant_inference(self,y,bandwidth):
        # quantize
        y_hat, indices, sub_quants = self.quantizer.inference(y,bandwidth)
        return y_hat, indices, sub_quants
    

    def decode(self,y_hat):
        # decoder
        x_hat = self.decoder(y_hat)

        # mag_phase
        x_hat_list = torch.split(x_hat, x_hat.shape[1] // 3, dim=1)
        x_mag = F.softplus(x_hat_list[0])
        x_phase = torch.complex(x_hat_list[1], x_hat_list[2])
        x_hat = x_mag * x_phase

        x_hat = self.dec_trans_func(x_hat)

        x_hat = x_hat.squeeze(1)

        return x_hat