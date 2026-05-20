import os
import argparse
import inspect
import torch
import torch.nn as nn
import torch.optim as optim
import time
from torch.utils.data import DataLoader
import torchaudio
from torchaudio.transforms import MelSpectrogram, Spectrogram
from types import SimpleNamespace

import numpy as np
import torch.nn.functional as F
import math
import sys

try:
    from visqol import visqol_lib_py
    from visqol.pb2 import visqol_config_pb2
    from visqol.pb2 import similarity_result_pb2
    from pystoi import stoi
    from pesq import pesq
except:
    print("no test env")


def test_visqol(x,x_hat):
    config = visqol_config_pb2.VisqolConfig()

    mode = "speech"
    if mode == "audio":
        config.audio.sample_rate = 48000
        config.options.use_speech_scoring = False
        svr_model_path = "libsvm_nu_svr_model.txt"
    elif mode == "speech":
        config.audio.sample_rate = 16000
        config.options.use_speech_scoring = True
        svr_model_path = "lattice_tcditugenmeetpackhref_ls2_nl60_lr12_bs2048_learn.005_ep2400_train1_7_raw.tflite"
    else:
        raise ValueError(f"Unrecognized mode: {mode}")

    config.options.svr_model_path = os.path.join(
        os.path.dirname(visqol_lib_py.__file__), "model", svr_model_path)

    api = visqol_lib_py.VisqolApi()

    api.Create(config)

    similarity_result = api.Measure(x, x_hat)

    return similarity_result.moslqo


def test_si_snr(reference, estimate):
    """
    计算 SI-SNR
    :param reference: 干净语音 (tensor)
    :param estimate: 增强语音 (tensor)
    :return: SI-SNR 分数
    """
    assert reference.shape == estimate.shape, "reference 和 estimate 形状必须一致"

    # 对语音进行归一化处理（防止能量过大影响数值稳定性） 可选，不影响最终效果
    reference = reference - torch.mean(reference)
    estimate = estimate - torch.mean(estimate)

    # 计算比例因子 alpha
    alpha = torch.sum(estimate * reference, dim=-1, keepdim=True) / (torch.norm(reference, p=2, dim=-1, keepdim=True)**2 + 1e-8)

    # 得到目标语音部分和噪声部分
    target = alpha * reference
    noise = estimate - target

    # 计算 SNR
    snr = 10 * torch.log10((torch.norm(target, p=2, dim=-1)**2) / (torch.norm(noise, p=2, dim=-1)**2 + 1e-8))
    return snr.item()


def test_metrics(x,x_hat,total_metrics_list,args,x_hat_path=None,loss_function=None): #码率另外计算，这里只考虑非码率部分
    # SI-SNR 尺度不变信噪比，客观指标，类似psnr，越高越好，单位dB
    if 1:
        si_snr_score = test_si_snr(reference=x, estimate=x_hat)

    # stoi 不需要重采样
    if 1:
        resampled_x = x.squeeze().cpu()
        resampled_x_hat = x_hat.squeeze().cpu()
        reference = resampled_x.detach().numpy().astype(np.float64)
        degraded = resampled_x_hat.detach().numpy().astype(np.float64)
        stoi_score = stoi(reference, degraded, args.sample_rate, extended=False)

    # 转换成numpy数组到cpu,采样率转到16000
    if args.sample_rate !=16000:
        resample = torchaudio.transforms.Resample(orig_freq=args.sample_rate,new_freq=16000).to(args.device)
        x = resample(x)
        x_hat = resample(x_hat)
    resampled_x = x.squeeze().cpu()
    resampled_x_hat = x_hat.squeeze().cpu()
    reference = resampled_x.detach().numpy().astype(np.float64)
    degraded = resampled_x_hat.detach().numpy().astype(np.float64)

    
    # PESQ 分数
    if 1:
        if 1:
            pesq_wb_score = pesq(16000, reference, degraded, 'wb')
            pesq_nb_score = pesq(8000, reference, degraded, 'nb')
            if 0:
                resampler = torchaudio.transforms.Resample(orig_freq=args.sample_rate,new_freq=8000).to(args.device)
                x_rs = resampler(x)
                x_hat_rs = resampler(x_hat)
                x_rs = x_rs.squeeze().cpu()
                x_hat_rs = x_hat_rs.squeeze().cpu()
                x_rs = x_rs.detach().numpy().astype(np.float64)
                x_hat_rs = x_hat_rs.detach().numpy().astype(np.float64)
                pesq_nb_rs_score = pesq(8000, x_rs, x_hat_rs, 'nb')
        elif args.sample_rate ==16000:
            pesq_score = pesq(args.sample_rate, reference, degraded, 'wb')  # 'wb' 表示 wide band，适用于 16kHz
        elif args.sample_rate ==8000:
            pesq_score = pesq(args.sample_rate, reference, degraded, 'nb')
        else:
            pesq_score = 0.0
    
    # visqol
    if 1:
        target_length = 11200 #visqol最小测试长度为11000，不足的需要补0。11200留一定余量
        if x.shape[-1]<target_length:
            pad_size = target_length - x.size(-1)
            x = F.pad(x, (0, pad_size))  
            x_hat = F.pad(x_hat, (0, pad_size))
            resampled_x = x.squeeze().cpu()
            resampled_x_hat = x_hat.squeeze().cpu()
            reference = resampled_x.detach().numpy().astype(np.float64)
            degraded = resampled_x_hat.detach().numpy().astype(np.float64)
        visqol = test_visqol(reference,degraded)
    
    # 单步metrics汇总,在算完所有metrics后做,引入新的metrics时只要在这里改即可
    metrics_dict = {
        "visqol":visqol, # 1~5, ↑
        "stoi":stoi_score, # 0~1, ↑
        "pesq_wb":pesq_wb_score, # -0.5~4.5, ↑
        "pesq_nb":pesq_nb_score, # -0.5~4.5, ↑
        "si_snr":si_snr_score, # ↑
    }

    metrics_names , single_metrics_list = zip(*metrics_dict.items()) # *是解包操作符

    if not total_metrics_list:
        total_metrics_list = [0] * len(metrics_names)
    assert len(single_metrics_list) == len(total_metrics_list) and len(total_metrics_list) == len(metrics_names)

    # 累加metrics
    total_metrics_list = [x + y for x, y in zip(total_metrics_list, single_metrics_list)]

    return metrics_names , total_metrics_list ,  single_metrics_list
