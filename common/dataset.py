import os
import torch
import torchaudio
from scipy.io import wavfile
from torch.utils.data import Dataset
import numpy as np
import random
from typing import List, Union, Tuple

class Train_Flex(Dataset):
    def __init__(self, root_dir="./data/LibriTTS/LibriTTS/",
                wav_length=16000, transform=None, mode = "train",orig_freq=24000,sample_rate=16000):
        """
        初始化数据集。
        
        参数:
        - root_dir (str): 数据集根目录路径。
        - wav_length (int): 每个音频片段的目标长度（采样点数）。
        - transform (callable, optional): 可选的数据变换函数。
        """
        self.mode = mode
        self.root_dir = root_dir
        self.wav_files_path_txt = os.path.join(self.root_dir,"wav_files.txt")
        self.wav_length = wav_length
        self.true_wav_length = wav_length
        self.transform = None
        self.resampler = torchaudio.transforms.Resample(orig_freq=orig_freq,new_freq=sample_rate)
        self.orig_freq = orig_freq
        self.wav_files = self._find_all_wav_files()
        self.sample_rate = sample_rate
        print("dataset len:",len(self.wav_files))

    def _find_all_wav_files(self):
        """
        遍历目录结构，找到所有音频文件路径：
        1. 首次运行：生成相对于root_dir的相对路径并写入txt
        2. 后续运行：从txt读取相对路径，拼接root_dir得到完整路径
        3. 返回值：拼合好的完整路径列表（可直接用于读取文件）
        """
        # 最终要返回的拼合后的完整路径列表
        full_wav_files = []
        # 临时存储相对路径的列表
        rel_wav_files = []

        # 第一步：处理txt文件的读取/生成
        if os.path.exists(self.wav_files_path_txt):
            # 读取txt中的相对路径
            with open(self.wav_files_path_txt, 'r', encoding='utf-8') as f:
                rel_wav_files = [line.strip() for line in f.readlines()]
        else:
            # 遍历目录，生成相对于root_dir的相对路径
            for root, dirs, files in os.walk(self.root_dir):
                for file in files:
                    if file.lower().endswith((".wav", ".mp3", ".flac", ".aac")):
                        # 拼接绝对路径
                        abs_file_path = os.path.join(root, file)
                        # 转换为相对于root_dir的相对路径
                        rel_file_path = os.path.relpath(abs_file_path, self.root_dir)
                        rel_wav_files.append(rel_file_path)
            # 将相对路径写入txt（仅首次运行）
            with open(self.wav_files_path_txt, 'w', encoding='utf-8') as f:
                for rel_file in rel_wav_files:
                    f.write(rel_file + '\n')

        # 第二步：将相对路径拼合为完整路径（核心逻辑）
        # 先确保root_dir是绝对路径，避免拼接出错
        abs_root_dir = os.path.abspath(self.root_dir)
        for rel_path in rel_wav_files:
            # 拼接：绝对根目录 + 相对路径 = 完整的文件路径
            full_path = os.path.join(abs_root_dir, rel_path)
            # 规范化路径（处理../、./等特殊符号）
            full_path = os.path.normpath(full_path)
            full_wav_files.append(full_path)

        # 返回拼合好的完整路径，可直接用于读取文件
        return full_wav_files

    def __len__(self):
        """
        返回数据集中音频文件的数量。
        """
        return len(self.wav_files)

    def __getitem__(self, idx):
        """
        根据索引加载并处理音频文件。
        
        参数:
        - idx (int): 数据集中音频文件的索引。
        
        返回:
        - audio_tensor (torch.Tensor): 裁剪后的音频张量。
        - file_path (str): 音频文件的路径。
        """
        # 获取音频文件路径
        file_path = self.wav_files[idx]
        
        # 读取 .wav 文件
        
        audio_tensor, data_ori_sample_rate = torchaudio.load(file_path)
        try:
            assert data_ori_sample_rate == self.orig_freq
        except:
            print("warning : wrong orig_freq")

        # 如果是多通道音频，取第一个通道
        if audio_tensor.shape[0] > 1:  # 多通道音频
            audio_tensor = audio_tensor[0, :]  # 取第一个通道
        
        # 应用可选的变换,先做resample
        if data_ori_sample_rate != self.sample_rate:
            audio_tensor = self.resampler(audio_tensor)
        audio_tensor = audio_tensor.squeeze(dim = 0)
        
        # 裁剪或填充音频到目标长度
        if audio_tensor.shape[0] >= self.wav_length:
            # 裁剪到目标长度
            if self.mode == "test":
                start_idx = 0
            else:
                start_idx = torch.randint(0, audio_tensor.shape[0] - self.wav_length + 1, (1,)).item()
            audio_tensor = audio_tensor[start_idx:start_idx + self.wav_length]
        else:
            # 填充到目标长度
            padding_length = self.wav_length - audio_tensor.shape[0]
            audio_tensor = torch.nn.functional.pad(audio_tensor, (0, padding_length), "constant", 0)
        
        return audio_tensor,audio_tensor # (batch,t)


class Test_Flex(Dataset):
    def __init__(self, root_dir="", wav_length=1024,hop=1024,left_pad=0, transform=None,model_sample_rate = 16000,
                 ref_dir=None , wav_files_basename = "wav_files.txt",return_file_path=False):
        """
        初始化数据集。
        参数:
        - root_dir (str): 数据集根目录路径。
        - wav_length (int): 每个音频片段的目标长度（采样点数）。
        - transform (callable, optional): 可选的数据变换函数。
        """
        self.root_dir = root_dir
        self.wav_files_path_txt = os.path.join(self.root_dir,wav_files_basename)
        self.wav_length = wav_length
        self.hop = hop
        self.left_pad = left_pad
        self.wav_files = self._find_all_wav_files()
        self.transform = transform
        self.sample_rate = model_sample_rate
        self.ref_wav_file=self._get_ref_wav_files(ref_dir)
        self.return_file_path = return_file_path
        print("dataset len:",len(self.wav_files))

    def _get_ref_wav_files(self, ref_wav_file_path):
        """
        读取参考目录下的wav_files.txt（存储相对路径），并拼接为完整路径返回。
        参数:
            ref_wav_file_path (str): 参考数据集的根目录路径（绝对/相对路径均可）
        返回:
            list: 拼合后的完整音频路径列表；若路径无效/文件不存在则返回None
        """
        # 1. 校验参考路径是否有效
        if ref_wav_file_path is None or not os.path.exists(ref_wav_file_path):
            print(f"参考路径无效或不存在: {ref_wav_file_path}，使用输入路径作为参考")
            return None
        
        # 2. 拼接参考目录下的wav_files.txt路径
        ref_wav_file_txt = os.path.join(ref_wav_file_path, wav_files_basename)
        if not os.path.exists(ref_wav_file_txt):
            print(f"参考路径下未找到wav_files.txt: {ref_wav_file_txt}")
            return None
        
        # 3. 读取相对路径并拼接为完整路径（核心逻辑）
        try:
            # 读取参考txt中的相对路径
            with open(ref_wav_file_txt, 'r', encoding='utf-8') as f:
                rel_wav_files = [line.strip() for line in f.readlines()]
            
            # 确保参考根目录是绝对路径，避免拼接基准混乱
            abs_ref_root = os.path.abspath(ref_wav_file_path)
            # 拼接相对路径为完整路径
            full_wav_files = []
            for rel_path in rel_wav_files:
                if not rel_path:  # 跳过空行
                    continue
                full_path = os.path.join(abs_ref_root, rel_path)
                full_path = os.path.normpath(full_path)  # 规范化路径（处理../、./等）
                full_wav_files.append(full_path)
            
            return full_wav_files
        except Exception as e:
            print(f"读取参考wav_files.txt失败: {e}")
            return None


    def _find_all_wav_files(self):
        """
        遍历目录结构，找到所有音频文件路径：
        1. 首次运行：生成相对于root_dir的相对路径并写入txt
        2. 后续运行：从txt读取相对路径，拼接root_dir得到完整路径
        3. 返回值：拼合好的完整路径列表（可直接用于读取文件）
        """
        # 最终要返回的拼合后的完整路径列表
        full_wav_files = []
        # 临时存储相对路径的列表
        rel_wav_files = []

        # 第一步：处理txt文件的读取/生成
        if os.path.exists(self.wav_files_path_txt):
            # 读取txt中的相对路径
            with open(self.wav_files_path_txt, 'r', encoding='utf-8') as f:
                rel_wav_files = [line.strip() for line in f.readlines()]
        else:
            # 遍历目录，生成相对于root_dir的相对路径
            for root, dirs, files in os.walk(self.root_dir):
                for file in files:
                    if file.lower().endswith((".wav", ".mp3", ".flac", ".aac")):
                        # 拼接绝对路径
                        abs_file_path = os.path.join(root, file)
                        # 转换为相对于root_dir的相对路径
                        rel_file_path = os.path.relpath(abs_file_path, self.root_dir)
                        rel_wav_files.append(rel_file_path)
            # 将相对路径写入txt（仅首次运行）
            with open(self.wav_files_path_txt, 'w', encoding='utf-8') as f:
                for rel_file in rel_wav_files:
                    f.write(rel_file + '\n')

        # 第二步：将相对路径拼合为完整路径（核心逻辑）
        # 先确保root_dir是绝对路径，避免拼接出错
        abs_root_dir = os.path.abspath(self.root_dir)
        for rel_path in rel_wav_files:
            # 拼接：绝对根目录 + 相对路径 = 完整的文件路径
            full_path = os.path.join(abs_root_dir, rel_path)
            # 规范化路径（处理../、./等特殊符号）
            full_path = os.path.normpath(full_path)
            full_wav_files.append(full_path)

        # 返回拼合好的完整路径，可直接用于读取文件
        return full_wav_files


    def __len__(self):
        """
        返回数据集中音频文件的数量。
        """
        return len(self.wav_files)

    def __getitem__(self, idx):
        """
        根据索引加载并处理音频文件。
        
        参数:
        - idx (int): 数据集中音频文件的索引。
        
        返回:
        - audio_tensor (torch.Tensor): 裁剪后的音频张量。
        - file_path (str): 音频文件的路径。
        """
        # 获取音频文件路径
        file_path = self.wav_files[idx]
        
        # 读取 .wav 文件
        audio_tensor, data_ori_sample_rate = torchaudio.load(file_path)
        if self.sample_rate != data_ori_sample_rate:
            resampler = torchaudio.transforms.Resample(orig_freq=data_ori_sample_rate,new_freq=self.sample_rate)# 数据适应模型
            audio_tensor = resampler(audio_tensor)

        if self.ref_wav_file is not None:
            ref_audio_tensor,ref_sr = torchaudio.load(self.ref_wav_file[idx])
            if self.sample_rate != ref_sr:
                resampler = torchaudio.transforms.Resample(orig_freq=ref_sr,new_freq=self.sample_rate)# 数据适应模型
                ref_audio_tensor = resampler(ref_audio_tensor)
            ori_audio_tensor = ref_audio_tensor
        else:
            ori_audio_tensor = audio_tensor

        # 如果是多通道音频，取第一个通道
        if audio_tensor.shape[0] > 1:  # 多通道音频
            # print("多声道")
            audio_tensor = audio_tensor[0, :]  # 取第一个通道
        
        audio_tensor = audio_tensor.squeeze(dim = 0)
        
        # 原长度
        audio_length = audio_tensor.shape[0] #原长度

        # num_segments = (audio_tensor.shape[0] // valid_segment_length) + (1 if audio_length_for_cal_num_seg % valid_segment_length != 0 else 0)
        data_segments = []
        for i in range(0,audio_length,self.hop):
            start_idx = i
            end_idx = min(start_idx + self.wav_length, audio_tensor.shape[0])
            segment = audio_tensor[start_idx:end_idx]
                
            # 如果片段不足目标长度，进行零填充
            if segment.shape[0] < self.wav_length:
                padding = torch.zeros(self.wav_length - segment.shape[0])
                segment = torch.cat([segment, padding])
            else:
                segment = segment
                
            # 将片段和文件路径添加到列表中
            data_segments.append(segment)
        
        if self.return_file_path:
            return data_segments , audio_length , ori_audio_tensor , file_path
        
        return data_segments , audio_length , ori_audio_tensor #, file_path