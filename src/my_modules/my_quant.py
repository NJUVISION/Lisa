import torch

import random
import torch
import torch.nn as nn
from torch import Tensor

from src.RVQ.costume_quantizer import CostumeQuantizer
from src.SEAnet_for_summary.seanet_stream_flexible_for_summary import SEANetResnetBlock

class Conv_Rvq_2_Flex(nn.Module):
    def __init__(self,dim=128,num=2,conv_group_ratio=-1,
                 codebook_size=1024,num_quantizers=2,sampling_rate=16000,rand_num_quant= [1,1,2],encoder_hop_length= 640):
        super().__init__()
        rvqs = []
        for i in range(num):
            rvqs += [CostumeQuantizer(input_size = dim,
                                        codebook_size= codebook_size,
                                        num_quantizers= num_quantizers,
                                        ema_decay= 0.99,
                                        kmeans_init= True,
                                        sampling_rate=sampling_rate,
                                        quantize_dropout= True,
                                        rand_num_quant= rand_num_quant,
                                        use_ddp= True,
                                        encoder_hop_length= encoder_hop_length)]
        self.rvqs = nn.ModuleList(rvqs)

        blocks = []
        for i in range(num):
            blocks += [SEANetResnetBlock(dim, kernel_sizes=[3, 1],
                                        dilations=[1, 1],
                                        conv_group_ratio=conv_group_ratio,
                                        true_skip=True)]
        self.blocks = nn.ModuleList(blocks)

        blocks_2 = []
        for i in range(num):
            blocks_2 += [SEANetResnetBlock(dim, kernel_sizes=[3, 1],
                                        dilations=[1, 1],
                                        conv_group_ratio=conv_group_ratio,
                                        true_skip=True)]
        self.blocks_2 = nn.ModuleList(blocks_2)

    def reset_cache(self):
        for block in self.blocks:
            block.reset_cache()
        for block in self.blocks_2:
            block.reset_cache()

    def decode(self,x,bandwidth=None):
        l2Loss = torch.nn.MSELoss(reduction='mean')
        recons = []
        vq_losses = []
        residual = x

        for rvq, block,block_2 in zip(self.rvqs, self.blocks,self.blocks_2):

            processed = block(residual)

            x_hat, indices, commit_loss, _ = rvq(processed, bandwidth)

            enc_quant_loss = l2Loss(x_hat, processed) ** 2
            total_vq_loss = commit_loss + enc_quant_loss

            recon = block_2(x_hat)

            residual = processed - recon

            recons.append(recon)
            vq_losses.append(total_vq_loss)

        full_recon = torch.sum(torch.stack(recons,dim=0), dim=0)
        mean_vq_loss = torch.mean(torch.stack(vq_losses))
        return full_recon, mean_vq_loss
        
    def forward(self,x,bandwidth=None):
        l2Loss = torch.nn.MSELoss(reduction='mean')
        recons = []
        vq_losses = []
        residual = x

        for rvq, block,block_2 in zip(self.rvqs, self.blocks,self.blocks_2):

            processed = block(residual)

            x_hat, indices, commit_loss, _ = rvq(processed, bandwidth)

            enc_quant_loss = l2Loss(x_hat, processed) ** 2
            total_vq_loss = commit_loss + enc_quant_loss

            recon = block_2(x_hat)

            residual = processed - recon

            recons.append(recon)
            vq_losses.append(total_vq_loss)

        full_recon = torch.sum(torch.stack(recons,dim=0), dim=0)
        mean_vq_loss = torch.mean(torch.stack(vq_losses))
        return full_recon, mean_vq_loss

