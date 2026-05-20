import typing as tp
import math

import torch
import typing
from torch import Tensor, nn, jit
from torch.nn import functional as F
from torch.nn.utils import weight_norm

import torchaudio.functional as AF


def calculate_window_square_inverse(window: Tensor, N: int, hop_size: int) -> Tensor:
    # window: [N]
    T = (N + hop_size - 1) // hop_size      # <=> ceil(N / hop_size)
    window_square = window.square().view(-1, 1).expand(-1, T)
    window_square = F.fold(
        window_square,
        output_size = (1, hop_size*T + (N-hop_size)),
        kernel_size = (1, N),
        stride = (1, hop_size),
        padding = (0, 0)
    ).view(1, -1)    # [1, hop_size * T + (N-hop_size)]
    window_square = window_square[:, -N:-N+hop_size]  # [1, hop_size]
    assert torch.all(torch.ne(window_square, 0.0))
    return torch.reciprocal(window_square)  # 1 / window_square


class STFT(nn.Module):
    '''Short-Time Fourier Transform
    forward(x):
        x: [B, 1, hop_size*L] or [B, hop_size*L]
        output: [B, N//2+1, L, 2]
    inverse(x):
        x: [B, N//2+1, L, 2]
        output: [B, 1, hop_size*L]'''

    __constants__ = ["n_fft", "hop_size", "cache_len", "norm"]

    def __init__(self, n_fft: int, hop_size: int, win_size: tp.Optional[int] = None,
                 win_type: tp.Optional[str] = "hann", window: tp.Optional[Tensor] = None,
                 norm: tp.Optional[str] = "backward",  # "forward" / "backward" / "ortho"
                 magnitude: bool = False,
                 device=None, dtype=None):
        super().__init__()
        self.n_fft = n_fft
        self.hop_size = hop_size
        self.cache_len = n_fft - hop_size
        self.norm = norm
        self.magnitude = magnitude

        factory_kwargs = {'device': device, 'dtype': dtype}

        if win_size is None:
            win_size = n_fft
        
        if window is not None:
            win_size = window.size(-1)
            if win_size < n_fft:
                padding = n_fft - win_size
                window = F.pad(window, (padding//2, padding - padding//2))
        elif win_type is None:
            window = torch.ones(n_fft, dtype=torch.float32, device=device)
        else:
            window: Tensor = getattr(torch, f"{win_type}_window")(win_size, device=device)
            if win_size < n_fft:
                padding = n_fft - win_size
                window = F.pad(window, (padding//2, padding - padding//2))
        assert n_fft >= win_size, f"n_fft({n_fft}) must be bigger than win_size({win_size})"
        self.register_buffer("window", window.to(**factory_kwargs))
        self.window: Tensor

        inverse_window_square = calculate_window_square_inverse(window, n_fft, hop_size)
        inverse_window_square = inverse_window_square.to(**factory_kwargs)
        self.register_buffer('inverse_window_square', inverse_window_square)    # [1, hop_size]
        self.inverse_window_square: Tensor

        self.cache_input=None
        self.cache_output=None
    
    def initialize_cache(self, x: Tensor):
        cache_input = torch.zeros(x.size(0), self.cache_len, dtype=x.dtype, device=x.device)
        cache_output = torch.zeros(x.size(0), self.cache_len, dtype=x.dtype, device=x.device)
        return cache_input, cache_output
    
    def reset_cache(self):
        self.cache_input = None
        self.cache_output = None

    def set_cache(self, cache_input: Tensor, cache_output: Tensor):
        self.cache_input = cache_input
        self.cache_output = cache_output

    def get_cache(self):
        return self.cache_input , self.cache_output

    def forward(self, x: Tensor) -> Tensor:
        print("using forward, non causal")
        # x: [B, 1, H*L + N-H] or [B, H*L + N-H] where H = hop_size
        # output: [B, N//2+1, L]
        if x.dim() == 3:
            x = x.squeeze(1)  # [B, HL + N-H]
        x = x.unfold(size=self.n_fft, step=self.hop_size, dimension=1)  # [B, L, N]
        x = x * self.window.view(1, 1, -1)      # [B, L, N]
        x = torch.fft.rfft(x, norm=self.norm)   # [B, L, N//2+1]
        x = x.transpose(1, 2)       # [B, N//2+1, L]

        if self.magnitude:
            x = torch.view_as_real(x)
            x = torch.linalg.norm(x, dim=-1)
        return x

    def causal_forward(self, x: Tensor) -> Tensor:
        # x: [B, 1, H*L] or [B, H*L] where H = hop_size
        # output: [B, N//2+1, L]
        if x.dim() == 3:
            x = x.squeeze(1)  # [B, HL]
        #
        if self.cache_input == None:
            self.cache_input = torch.zeros(x.size(0), self.cache_len, dtype=x.dtype, device=x.device)
        #
        x = torch.cat([self.cache_input, x], dim=1)  # [B, N-H + HL]
        self.cache_input = x[:, -self.cache_len:]    # [B, N-H]
        x = x.unfold(size=self.n_fft, step=self.hop_size, dimension=1)  # [B, L, N]
        x = x * self.window.view(1, 1, -1)      # [B, L, N]
        x = torch.fft.rfft(x, norm=self.norm)   # [B, L, N//2+1]
        x = x.transpose(1, 2)       # [B, N//2+1, L]
        if self.magnitude:
            x = x.abs()
        return x

    def inverse(self, x: Tensor) -> Tensor:
        '''x: [B, N//2+1, L] / cache_output: [B, N-H] where H = hop_size
        output: [B, H*L]'''
        #
        x = torch.fft.irfft(x, norm=self.norm, dim=1)  # [B, N, L]
        x = x * self.window.view(1, -1, 1)             # [B, N, L]

        # overlap-and-add
        L = x.size(2)
        x = torch.nn.functional.fold(
            x,
            output_size=(1, L * self.hop_size + self.cache_len),
            kernel_size=(1, self.n_fft),
            stride=self.hop_size
        ).squeeze(1).squeeze(1)         # [B, N-H + H*L]

        # 因为inverse时输入的是时频域tensor，所以要等到这里才能初始化cache
        if self.cache_output == None: 
            self.cache_output = torch.zeros(x.size(0), self.cache_len, dtype=x.dtype, device=x.device)
        #
        x[:, :self.cache_len] += self.cache_output

        self.cache_output = x[:, -self.cache_len:]

        # output = wav / window**2
        x = x[:, :-self.cache_len] * self.inverse_window_square.repeat(1, L) #原来的

        return x

# 将cache作为类里面的一个变量，不再显式输入与返回。调用这个类时不要做额外的padding！
class CausalConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 dilation=1, groups=1, bias=True, padding_mode='zeros'):
        super().__init__()

        # 处理参数为整数或元组
        if isinstance(kernel_size, int):
            self.kernel_size = kernel_size
        else:
            self.kernel_size = kernel_size[0]  # Conv1d 只有一个维度

        if isinstance(stride, int):
            self.stride = stride
        else:
            self.stride = stride[0]

        if isinstance(dilation, int):
            self.dilation = dilation
        else:
            self.dilation = dilation[0]

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.groups = groups

        # 计算因果 padding（时间维度前置补零）
        self.causal_padding = self.dilation * (self.kernel_size - 1) - (self.stride - 1)
        assert self.causal_padding >= 0, (
            f"Causal padding is negative: {self.causal_padding}. "
            f"Check dilation={self.dilation}, kernel_size={self.kernel_size}, stride={self.stride}"
        )

        # 定义实际的 Conv1d 层，手动处理 padding，所以这里 padding=0
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size, stride=stride,
            padding=0,  # 手动处理因果 padding
            dilation=dilation, groups=groups, bias=bias
        )

        # 缓存历史输入，用于流式推理
        self.cache = None

    def reset_cache(self):
        self.cache = None

    def set_cache(self, cache: Tensor):
        self.cache = cache

    def get_cache(self):
        return self.cache

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, C_in, T)
        B, C_in, T = x.shape
        if self.causal_padding>0:
            # --- 初始化缓存 ---
            if self.cache is None:
                # 创建与输入 dtype/device 匹配的零缓存
                cache_shape = (B, C_in, self.causal_padding)
                self.cache = torch.zeros(cache_shape, dtype=x.dtype, device=x.device)

            # --- 拼接缓存与当前输入 ---
            x = torch.cat([self.cache, x], dim=2)  # (B, C_in, T + causal_padding)

            # --- 更新缓存：保留最后 self.causal_padding 个时间步 ---
            self.cache = x[:, :, -self.causal_padding:]

        # --- 执行卷积 ---
        y = self.conv(x)

        return y

class CausalConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, 
                 dilation=1, groups=1, bias=True, padding_mode='zeros'):
        super().__init__()

        # 处理 kernel_size、stride、dilation 等参数为元组
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if isinstance(stride, int):
            stride = (stride, stride)
        if isinstance(dilation, int):
            dilation = (dilation, dilation)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.groups = groups

        # 定义实际的 Conv2d 层（不启用自动 padding）
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=stride, 
            padding=0,  # 手动处理 padding
            dilation=dilation, groups=groups, bias=bias
        )

        # 时间维度（dim=-1）因果卷积所需的前置 padding
        d_t, k_t, s_t = dilation[1], kernel_size[1], stride[1]
        self.causal_padding = d_t * (k_t - 1) - (s_t - 1)

        # 频率维度（dim=-2）对称 padding
        d_f, k_f, s_f = dilation[0], kernel_size[0], stride[0]
        total_freq_pad = d_f * (k_f - 1) - (s_f - 1)
        assert total_freq_pad >= 0, "Frequency padding is negative. Check parameters."
        self.non_causal_padding = total_freq_pad
        self.freq_pad_half = self.non_causal_padding // 2

        # 缓存用于流式推理（自回归生成）
        self.cache = None

    def reset_cache(self):
        self.cache = None

    def set_cache(self, cache: Tensor):
        self.cache = cache

    def get_cache(self):
        return self.cache

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, C_in, F, T)
        B, C_in, F_in, T = x.shape
        if self.causal_padding>0:
            # --- 处理时间维度因果缓存 ---
            if self.cache is None:
                # 初始化缓存（历史帧）
                cache_shape = (B, C_in, F_in, self.causal_padding)
                self.cache = torch.zeros(cache_shape, dtype=x.dtype, device=x.device)
            
            # 拼接缓存（历史）与当前输入
            x = torch.cat([self.cache, x], dim=-1)  # (B, C_in, F, T + causal_padding)

            # 更新缓存：保留最后 self.causal_padding 帧
            self.cache = x[:, :, :, -self.causal_padding:]

        # --- 频率维度对称 padding ---
        if self.non_causal_padding > 0:
            pad = (0, 0, self.freq_pad_half, self.freq_pad_half)  # (pad_left, pad_right, pad_top, pad_bottom)
            x = F.pad(x, pad)

        # --- 卷积计算 ---
        y = self.conv(x)

        return y

class CausalConvTranspose1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 output_padding=0, groups=1, bias=True, dilation=1, padding_mode='zeros'):
        super().__init__()

        # 处理参数
        if isinstance(kernel_size, int):
            self.kernel_size_val = kernel_size
        else:
            self.kernel_size_val = kernel_size[0]

        if isinstance(stride, int):
            self.stride_val = stride
        else:
            self.stride_val = stride[0]

        if isinstance(dilation, int):
            self.dilation_val = dilation
        else:
            self.dilation_val = dilation[0]

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.groups = groups

        # 计算感受野和因果 padding
        receptive_field = self.dilation_val * (self.kernel_size_val - 1)
        self.causal_padding = receptive_field // self.stride_val  # 向下取整

        # ConvTranspose1d 所需的 padding 参数
        self.padding_val = self.causal_padding * self.stride_val

        # output_padding 用于解决 stride 导致的尺寸歧义
        self.output_padding_val = (self.stride_val - 1 + self.padding_val - receptive_field)

        # 定义实际的转置卷积层
        self.conv_transpose = nn.ConvTranspose1d(
            in_channels, out_channels, kernel_size, stride=stride,
            padding=self.padding_val,
            output_padding=self.output_padding_val,
            groups=groups, bias=bias, dilation=dilation
        )

        # 缓存历史输入（用于流式推理）
        self.cache = None

    def reset_cache(self):
        self.cache = None

    def set_cache(self, cache: Tensor):
        self.cache = cache

    def get_cache(self):
        return self.cache

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, C_in, T)
        B, C_in, T = x.shape
        if self.causal_padding>0:
        # --- 初始化缓存 ---
            if self.cache is None:
                cache_shape = (B, C_in, self.causal_padding)
                self.cache = torch.zeros(cache_shape, dtype=x.dtype, device=x.device)

            # --- 拼接缓存（历史）与当前输入 ---
            x = torch.cat([self.cache, x], dim=2)  # (B, C_in, T + causal_padding)

            # --- 更新缓存：保留最后 self.causal_padding 个时间步 ---
            self.cache = x[:, :, -self.causal_padding:]

        # --- 执行转置卷积 ---
        y = self.conv_transpose(x)

        return y

class CausalConvTranspose2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 output_padding=0, groups=1, bias=True, dilation=1, padding_mode='zeros'):
        super().__init__()

        # 处理 kernel_size, stride, dilation 为元组
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if isinstance(stride, int):
            stride = (stride, stride)
        if isinstance(dilation, int):
            dilation = (dilation, dilation)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.groups = groups

        k_t, d_t, s_t = kernel_size[1], dilation[1], stride[1]
        k_f, d_f, s_f = kernel_size[0], dilation[0], stride[0]

        # --- 时间维度（因果）---
        receptive_field_t = d_t * (k_t - 1)
        self.causal_padding = receptive_field_t // s_t  # 向下取整
        assert self.causal_padding >= 0, f"Causal padding negative: {self.causal_padding}"

        self.t_padding_val = self.causal_padding * s_t
        self.t_output_padding_val = s_t - 1 + self.t_padding_val - receptive_field_t

        # --- 频率维度（非因果，对称 padding）---
        total_freq_pad = d_f * (k_f - 1) - (s_f - 1)
        assert total_freq_pad >= 0, f"Frequency padding negative: {total_freq_pad}"
        self.non_causal_padding = total_freq_pad // 2  # 左右各一半

        # --- 整合 ConvTranspose2d 的 padding 参数 ---
        # PyTorch padding: (left, right, top, bottom) → 我们只在 freq 维度做对称 pad
        # 所以是 (left_freq, right_freq) = (self.non_causal_padding, self.non_causal_padding)
        conv_transpose_padding = (self.non_causal_padding, self.t_padding_val)

        # 定义实际的转置卷积层
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride=stride,
            padding=conv_transpose_padding,
            output_padding=(0, self.t_output_padding_val),  # output_padding 只作用于时间维度
            groups=groups, bias=bias, dilation=dilation
        )

        # 缓存用于流式推理（历史时间帧）
        self.cache = None

    def reset_cache(self):
        self.cache = None

    def set_cache(self, cache: Tensor):
        self.cache = cache

    def get_cache(self):
        return self.cache

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, C_in, F, T)
        B, C_in, F_in, T = x.shape

        if self.causal_padding>0:
            # --- 初始化缓存 ---
            if self.cache is None:
                cache_shape = (B, C_in, F_in, self.causal_padding)
                self.cache = torch.zeros(cache_shape, dtype=x.dtype, device=x.device)

            # --- 拼接缓存（历史）与当前输入 ---
            x = torch.cat([self.cache, x], dim=3)  # 在时间维度拼接 (..., T + causal_padding)

            # --- 更新缓存：保留最后 self.causal_padding 帧 ---
            self.cache = x[:, :, :, -self.causal_padding:]

        # --- 执行转置卷积 ---
        y = self.conv_transpose(x)

        return y

def SConv1d(
    in_channels: int, out_channels: int,
    kernel_size: int, stride: int = 1, dilation: int = 1,
    groups: int = 1, bias: bool = True,
    norm: str = 'weight_norm'
) -> nn.Module:
    _Conv = nn.Conv1d if kernel_size == 1 else CausalConv1d
    conv = _Conv(in_channels, out_channels, kernel_size, stride,
                 dilation=dilation, groups=groups, bias=bias)
    if norm == 'weight_norm':
        if isinstance(conv, CausalConv1d):
            # 对内部的 conv 做 weight_norm
            conv.conv = weight_norm(conv.conv)
        else:
            conv = weight_norm(conv)
    else:
        raise ValueError(f"Unknown norm: {norm}")
    return conv

def SConv2d(
    in_channels: int, out_channels: int,
    kernel_size: int, stride: int = 1, dilation: int = 1,
    groups: int = 1, bias: bool = True,
    norm: str = 'weight_norm'
) -> nn.Module:
    _Conv = nn.Conv2d if (kernel_size == 1 or kernel_size == (1,1)) else CausalConv2d
    conv = _Conv(in_channels, out_channels, kernel_size, stride,
                 dilation=dilation, groups=groups, bias=bias)
    if norm == 'weight_norm':
        if isinstance(conv, CausalConv2d):
            # 对内部的 conv 做 weight_norm
            conv.conv = weight_norm(conv.conv)
        else:
            conv = weight_norm(conv)
    else:
        raise ValueError(f"Unknown norm: {norm}")
    return conv


def SConvTranspose1d(
    in_channels: int, out_channels: int,
    kernel_size: int, stride: int = 1, dilation: int = 1,
    groups: int = 1, bias: bool = True,
    norm: str = 'weight_norm',
) -> nn.Module:
    _Conv = nn.ConvTranspose1d if kernel_size == 1 else CausalConvTranspose1d
    conv = _Conv(in_channels, out_channels, kernel_size, stride,
                 dilation=dilation, groups=groups, bias=bias)
    if norm == 'weight_norm':
        if isinstance(conv, CausalConvTranspose1d):
            conv.conv_transpose = weight_norm(conv.conv_transpose)  # 包装内部转置卷积
        else:
            conv = weight_norm(conv)
    else:
        raise ValueError(f"Unknown norm: {norm}")
    return conv

def SConvTranspose2d(
    in_channels: int, out_channels: int,
    kernel_size: int, stride: int = 1, dilation: int = 1,
    groups: int = 1, bias: bool = True,
    norm: str = 'weight_norm',
    output_padding = 0,
) -> nn.Module:
    _Conv = nn.ConvTranspose2d if (kernel_size == 1 or kernel_size == (1,1)) else CausalConvTranspose2d
    conv = _Conv(in_channels, out_channels, kernel_size, stride,
                 dilation=dilation, output_padding=output_padding, groups=groups, bias=bias)
    if norm == 'weight_norm':
        if isinstance(conv, CausalConvTranspose2d):
            conv.conv_transpose = weight_norm(conv.conv_transpose)  # 包装内部转置卷积
        else:
            conv = weight_norm(conv)
    else:
        raise ValueError(f"Unknown norm: {norm}")
    return conv

class SLSTM(nn.Module):
    def __init__(self, dimension: int, num_layers: int = 2, skip: bool = True):
        super().__init__()
        self.dimension = dimension
        self.num_layers = num_layers
        self.skip = skip

        # 使用标准 nn.LSTM 作为子模块
        self.lstm = nn.LSTM(
            input_size=dimension,
            hidden_size=dimension,
            num_layers=num_layers,
            batch_first=False
        )

        # 缓存：保存 (h, c) 状态
        self.cache = None

    def reset_cache(self):
        self.cache = None

    def set_cache(self, cache):
        self.cache = cache

    def get_cache(self):
        return self.cache

    def initialize_cache(self, x: Tensor):
        """辅助函数：手动初始化 cache"""
        h = torch.zeros(
            self.num_layers,
            x.size(0),
            self.dimension,
            device=x.device,
            dtype=x.dtype
        )
        c = h.clone()
        return (h, c)

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, C, T]  -> C == dimension
        B, C, T = x.shape
        assert C == self.dimension, f"Input channel {C} != dimension {self.dimension}"

        # --- 初始化 cache ---
        if self.cache is None:
            h = torch.zeros(self.num_layers, B, self.dimension, device=x.device, dtype=x.dtype)
            c = h.clone()
            self.cache = (h, c)

        # --- 调整维度: [B, C, T] -> [T, B, C] ---
        x_permuted = x.permute(2, 0, 1)  # [T, B, C]

        # --- LSTM 前向 ---
        lstm_out, (h_out, c_out) = self.lstm(x_permuted, self.cache)

        # --- 更新 cache ---
        self.cache = (h_out.detach(), c_out.detach())

        # --- 残差连接 ---
        if self.skip:
            # lstm_out.shape == x_permuted.shape == [T, B, C]
            y = lstm_out + x_permuted  # 残差
        else:
            y = lstm_out

        # --- 恢复维度: [T, B, C] -> [B, C, T] ---
        y = y.permute(1, 2, 0)

        return y