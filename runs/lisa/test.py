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

import copy

os.environ['CUDA_VISIBLE_DEVICES']= '0,1,2,3'

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = "/root/hjk/lisa_release_root/"
sys.path.insert(0, current_dir)
sys.path.insert(0, project_root)

exp_name = os.path.basename(current_dir)
save_dir = os.path.join(project_root, "saves", exp_name)

from common.dataset import Test_Flex
from model import Audio_Codec

from common.metrics import test_metrics

from ptflops import get_model_complexity_info

model_src = inspect.getmodule(Audio_Codec).__name__
global global_step

# 参数解析
def parse_args():
    parser = argparse.ArgumentParser(description="Train a model for audio reconstruction.")
    n_fft=640
    hop=160
    win_length=640
    parser.add_argument("--root_dir", type=str, default="/root/hjk/new_audio/data/ref_wav_test_16khz",
                        help="Root directory of the dataset.")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for training.")
    parser.add_argument("--wav_length", type=int, default=hop*32, help="Target length of audio signals.")
    parser.add_argument("--hop", type=int, default=hop*32, help="")
    parser.add_argument("--left_pad", type=int, default=0, help="0")

    parser.add_argument("--n_fft", type=int, default=n_fft, help="384 512 640.")
    parser.add_argument("--stft_hop", type=int, default=hop, help="128 160.")
    parser.add_argument("--win_length", type=int, default=win_length, help="128 160.")
    parser.add_argument("--device", type=str, default="cuda:0",)
    parser.add_argument("-p","--pretrain", type=str, default=None,)
    parser.add_argument("--sample_rate", type=float, default=16000,help="8000 16000 24000")
    parser.add_argument("-b","--bandwidth", type=float, default=1500.0,help="")

    parser.add_argument("--model_src", default=model_src)

    parser.add_argument("--test_from", type=str, default="forward",help="model forward")

    parser.add_argument("--flex_cfg", type=str, default="None",help="flex cfg to control model")
    parser.add_argument("--notice", type=str, default="")
    return parser.parse_args()

# 获取 global_step
def get_global_step(model_path):
    if model_path == None:
        return 0
    if not os.path.exists(model_path):
        return 0

    # 获取文件名部分
    model_name = os.path.basename(model_path)
    
    # 提取 global step
    try:
        step = int(model_name.split("_")[1].split(".")[0])
    except (IndexError, ValueError):
        # 如果解析失败，返回默认值 0
        return 0
    return step

def test_forward(model, dataloader, device,wav_dir, global_step):
    model.to(device)
    model.eval()

    cnt = 0

    for batch_idx, (segments , audio_length , ori_audio_tensor) in enumerate(dataloader):
        # 跑模型
        audio_length = audio_length.to(args.device)
        x_hat_segments = []
        
        model.reset_cache()

        last_padding = torch.zeros_like(segments[0])
        segments.append(last_padding)

        # 分小段处理
        for x in segments:
            
            x = x.to(device)  # 将数据移动到指定设备
            # 前向传播
            if args.bandwidth is not None:
                x_hat,*_ = model(x,args.bandwidth)
            else:
                x_hat,*_ = model(x)
            
            # 小段累加
            x_hat_segments.append(x_hat)

        # 拼接，生成x，x_hat
        x=ori_audio_tensor.squeeze(0).to(args.device) # x shape [1,length]
        x_hat=torch.cat(x_hat_segments,dim=1)
        # nfft-hop
        shift = args.n_fft - args.stft_hop
        x_hat=x_hat[:,shift:shift+audio_length] # x_hat shape [1,length]

        assert x.shape[-1] == x_hat.shape[-1]

        save_path = None
        if len(dataloader)<50 or 1:
            save_path = os.path.join(wav_dir,f"x_hat_{global_step+1}.wav")
            torchaudio.save(save_path, x_hat.cpu(), sample_rate=args.sample_rate,bits_per_sample=16)

        print(f"done {cnt+1}")
        cnt+=1
        global_step+=1

# 测试函数,测试单位应该以frame为单位考虑还是以一条语音来考虑？ 以条为考虑
def test_from_model(model, dataloader, loss_function,  device, log_file,wav_dir, global_step):
    model.to(device)
    model.eval()
    
    total_metrics_list = []
    total_kbps_list = []

    cnt = 0.0
    start_time = time.time()  # 开始计时

    for batch_idx, (segments , audio_length , ori_audio_tensor) in enumerate(dataloader):
        # 跑模型
        audio_length = audio_length.to(args.device)
        x_hat_segments = []

        sample_rate = args.sample_rate        ########
        
        model.reset_cache()

        # 最后多加一段。因为stft存在nfft-hop=384延迟
        last_padding = torch.zeros_like(segments[0])
        segments.append(last_padding)

        # 分小段处理

        # torch.cuda.synchronize()
        # t0 = time.time()

        for x in segments:
            
            x = x.to(device)  # 将数据移动到指定设备
            # 前向传播
            if args.bandwidth is not None:
                x_hat,*_ = model(x,args.bandwidth)
            else:
                x_hat,*_ = model(x)
            

            # 小段累加
            x_hat_segments.append(x_hat)


        # 拼接，生成x，x_hat
        x=ori_audio_tensor.squeeze(0).to(args.device) # x shape [1,length]
        x_hat=torch.cat(x_hat_segments,dim=1)

        shift = args.n_fft - args.stft_hop
        x_hat=x_hat[:,shift:shift+audio_length] # x_hat shape [1,length]

        # torch.cuda.synchronize()
        # t1 = time.time()
        # print(f"batch_idx:{batch_idx},audio_length:{audio_length},time:{t1-t0:.2f}s")

        assert x.shape[-1] == x_hat.shape[-1]


        # 保存测试输出样本(并不一定会全部保存)
        save_path = None
        if len(dataloader)<50:
            save_path = os.path.join(wav_dir,f"x_hat_{global_step+1}.wav")
            torchaudio.save(save_path, x_hat.cpu(), sample_rate=args.sample_rate,bits_per_sample=16)

        # 更新步数
        cnt += 1
        global_step += 1
        
        # 各指标测试
        try:
            metrics_names , total_metrics_list ,  single_metrics_list = test_metrics(x,x_hat,total_metrics_list,
                                                                                args=args,loss_function=loss_function,
                                                                                x_hat_path=None,)
        except Exception as e:
            print("error:",global_step,e)
            with open(log_file, "a") as f:
                f.write(f"notice: global_step={global_step}, error={e} \n")
            continue
        # 组合成dict
        single_metrics_dict = dict(zip(metrics_names, single_metrics_list))

        # 生成单步输出logstr
        log_parts = []
        log_parts.append(f"Global Step: {global_step}")
        for name, value in single_metrics_dict.items():
            log_parts.append(f"{name}: {value:.6f}")
        log_str = ", ".join(log_parts) + ",\n"

        # 单步结果写入以及打印
        with open(log_file, "a") as f:
            f.write(log_str)
        print(f"\rcnt:{cnt},visqol:{single_metrics_dict['visqol']:.3f},stoi:{single_metrics_dict['stoi']:.3f},pesq_wb:{single_metrics_dict['pesq_wb']:.3f}", end="")

        # 平均输出
        if cnt % len(dataloader) == 0:
            end_time = time.time()  # 结束计时
            elapsed_time = end_time - start_time  # 计算所用时间

            # 平均
            avg_kbps_list = [ x / cnt for x in total_kbps_list]
            avg_metrics_list = [ x / cnt for x in total_metrics_list]

            # 组合成dict
            avg_metrics_dict = dict(zip(metrics_names, avg_metrics_list))

            # 生成平均输出logstr
            log_parts = []
            log_parts.append(f"Average Infos")
            log_parts.append(f"Total Step: {global_step}")
            for name, value in avg_metrics_dict.items():
                log_parts.append(f"{name}: {value:.6f}")
            log_parts.append(f"Time: {elapsed_time:.2f}s")
            log_str = ", ".join(log_parts) + ",\n"

            print("\n")
            print(log_str, end="")

            # 写入日志文件
            with open(log_file, "a") as f:
                f.write(log_str)

            # cnt = 0.0
            start_time = time.time()  # 重新开始计时

        # if global_step > 1000:
        #     return global_step

    # 最后保证做一次平均输出
    end_time = time.time()  # 结束计时
    elapsed_time = end_time - start_time  # 计算所用时间
    # 平均
    avg_metrics_list = [ x / cnt for x in total_metrics_list]
    # 组合成dict
    avg_metrics_dict = dict(zip(metrics_names, avg_metrics_list))
    # 生成平均输出logstr
    log_parts = []
    log_parts.append(f"Average Infos")
    log_parts.append(f"Total Step: {global_step}")
    for name, value in avg_metrics_dict.items():
        log_parts.append(f"{name}: {value:.6f}")
    log_parts.append(f"Time: {elapsed_time:.2f}s")
    log_str = ", ".join(log_parts) + ",\n"
    print("\n")
    print(log_str, end="")
    # 写入日志文件
    with open(log_file, "a") as f:
        f.write(log_str)
    cnt = 0.0
    start_time = time.time()  # 重新开始计时

    return global_step

def tree_layer_info(
        total_flops: int,
        total_params: int,
        layer_info: dict,
        depth=0,
        ignore_list=["discriminator", "enc_trans_func", "dec_trans_func", "mel_spec_transforms"]
) -> str:
    if len(layer_info) == 0:
        return ""

    ret_str = ""
    for key, value in layer_info.items():
        if key in ignore_list:
            continue
        cur_flop, cur_param = value[:2]
        clv_flop, clv_param = clever_format([cur_flop, cur_param], "%.2f")
        ret_str += "{}{}: macs {}({:.2f}%), param. {}({:.2f}%)\n".format(
            "  " * depth, key,
            clv_flop, (cur_flop/total_flops*100.0),
            clv_param, (cur_param/total_params*100.0),
        )

        ret_str += tree_layer_info(total_flops, total_params, value[2], depth+1)

    return ret_str

def count_model(model,log_file):

    input_length = args.wav_length 
    scale = input_length / args.sample_rate

    log_parts = []

    if 1:
        macs, params = get_model_complexity_info(
            model,
            (input_length,),  # 模型输入shape：(1, wav_length) → input_shape写(wav_length,)
            verbose=False,  # 关闭详细日志
            print_per_layer_stat=False,  # 输出每层统计（替代你的tree_layer_info）
            as_strings=False,      # 返回 float，方便计算
        )

        log_parts.append(f"MACs: {macs / 1e9 /scale:.6} G")
        log_parts.append(f"Params: {params / 1e6} M")

    log_str = ",\n ".join(log_parts) + ",\n"
    print(log_str)
    with open(log_file, "a") as f:
        f.write(log_str)

def prepare_output():
    root_path = os.path.join(save_dir,"output")

    time_now = time.strftime("%m-%d_%H-%M", time.localtime())
    if args.bandwidth is not None:
        rate = args.bandwidth
    else:
        rate = 0
        print("warning,no bandwidth")
    print("rate:",rate)
    output_dir = os.path.join(root_path,str(global_step)+"_"+str(rate))
    os.makedirs(output_dir, exist_ok=True)

    log_file = os.path.join(output_dir,f"log_{global_step}_{rate}_{time_now}.txt")
    wav_dir = output_dir

    with open(log_file, "w") as f:
        f.write("\nCommand Line Arguments:\n")
        for key, value in vars(args).items():
            f.write(f"{key}: {value}\n")
        f.write("\nTest Logs:\n")

    return log_file , wav_dir

def prepare_model_test():
    global global_step

    n_fft = args.n_fft          # FFT 窗口大小
    hop_length = args.stft_hop     # 帧之间的步长
    win_length = args.win_length     # 窗口长度

    sample_rate = args.sample_rate
    wav_length = args.wav_length

    nq = int(args.bandwidth//250.0)


    flex_cfg = args.flex_cfg

    config_dict= {
        "n_fft":n_fft,
        "hop_length":hop_length,
        "win_length":win_length,
        "sample_rate":sample_rate,
        "wav_length":wav_length,
        "nq":nq,
        "flex_cfg":flex_cfg,
    }
    config = SimpleNamespace(**config_dict)

    dataset = dataset = Test_Flex(
            root_dir=args.root_dir,
            wav_length=args.wav_length,hop=args.hop,left_pad=args.left_pad,
                                    model_sample_rate = args.sample_rate,)

    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    # 模型、损失函数和优化器
    model = Audio_Codec(config).to(args.device)

    distortion_loss = None

    if args.pretrain is not None:
        print(f"Loading pre-trained model from '{args.pretrain}'...")
        pretrained_dict = torch.load(args.pretrain, map_location=args.device)

        #部分加载
        # 获取当前模型的状态字典
        model_dict = model.state_dict()

        # 过滤掉不匹配的键
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}

        # 更新当前模型的权重
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)

        # model.load_state_dict(checkpoint)
        print("Pre-trained model loaded successfully.")

    global_step = get_global_step(args.pretrain)
    print("global_step:",global_step)

    return model , dataloader , distortion_loss



def test(args):
    if args.test_from == "forward":
        model , dataloader , distortion_loss = prepare_model_test()
        log_file , wav_dir = prepare_output()

        # 开始测试
        with torch.no_grad():
            global_step = test_forward(
                model=model,
                dataloader=dataloader,
                device=args.device,
                wav_dir = wav_dir,
                global_step = 0,
                )

    elif args.test_from == "model":
        model , dataloader , distortion_loss = prepare_model_test()
        log_file , wav_dir = prepare_output()

        # 开始测试
        with torch.no_grad():
            global_step = test_from_model(
                model=model,
                dataloader=dataloader,
                loss_function=distortion_loss,
                device=args.device,
                log_file=log_file,
                wav_dir = wav_dir,
                global_step = 0,
                )

        count_model(model=model,log_file=log_file)
    

# 主函数
if __name__ == "__main__":
    # 解析参数
    global args
    args = parse_args()
    test(args)

