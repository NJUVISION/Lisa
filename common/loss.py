import torch
import torch.nn as nn
from torchaudio.transforms import MelSpectrogram, Spectrogram
import torch.nn.functional as F
import torchaudio.transforms as T
from itertools import zip_longest
from torch.linalg import vector_norm
from torch.nn import ModuleList
from librosa.filters import mel as librosa_mel_fn
import torchaudio

class Audio2Mel(nn.Module):
    def __init__(
        self,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        sampling_rate=22050,
        n_mel_channels=80,
        mel_fmin=0.0,
        mel_fmax=None,
        device='cpu'
    ):
        super().__init__()
        ##############################################
        # FFT Parameters                              #
        ##############################################
        window = torch.hann_window(win_length, device=device).float()
        mel_basis = librosa_mel_fn(
            sr=sampling_rate, n_fft=n_fft, n_mels=n_mel_channels, fmin=mel_fmin, fmax=mel_fmax
        )
        mel_basis = torch.from_numpy(mel_basis).float()
        self.register_buffer("mel_basis", mel_basis)
        self.register_buffer("window", window)
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.sampling_rate = sampling_rate
        self.n_mel_channels = n_mel_channels

    def forward(self, audioin, return_power_spec=False):
        p = (self.n_fft - self.hop_length) // 2
        audio = F.pad(audioin, (p, p), "reflect").squeeze(1)
        try:
            fft = torch.stft(
                audio,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window,
                center=False, 
            )
        except:
            fft = torch.stft(
                audio,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window,
                center=False,
                return_complex=False,
            )
        power_spec = torch.sum(torch.pow(fft, 2), dim=[-1])
        # power_spec = fft.abs().pow(2)
        mel_output = torch.matmul(self.mel_basis, power_spec)
        log_mel_spec = torch.log10(torch.clamp(mel_output, min=1e-5))
        if return_power_spec:
            log_power_spec = torch.log10(torch.clamp(power_spec, min=1e-5))
            return log_mel_spec, log_power_spec
        return log_mel_spec


class Hinge_GANLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def disc_loss(self, real_logits, fake_logits):
        real_loss = torch.mean(F.relu(1-real_logits))
        fake_loss = torch.mean(F.relu(1+fake_logits))
        return real_loss, fake_loss

    def gen_loss(self, fake_logits):
        gen_loss = torch.mean(F.relu(1 - fake_logits))
        # gen_loss = -torch.mean(fake_logits)
        return gen_loss

class DistortionLoss_Multi(nn.Module):
    def __init__(self, target_sample_hz=16000, multi_spectral_n_mels=64, use_power_spec_loss=True,device='cuda',
                 multi_spectral_window_powers_of_two = None):
        super().__init__()


        self.sample_rate = target_sample_hz
        self.use_power_spec_loss = use_power_spec_loss

        if multi_spectral_window_powers_of_two is None:
            self.multi_spectral_window_powers_of_two = tuple(range(5, 12))
        else:
            # 确保是 tuple 类型（也可以接受 list 等可迭代对象）
            self.multi_spectral_window_powers_of_two = tuple(multi_spectral_window_powers_of_two)


        # multi spectral reconstruction
        self.mel_spec_transforms = nn.ModuleList([])
        self.stft_transforms = nn.ModuleList([])

        for powers in self.multi_spectral_window_powers_of_two:
            win_length = 2 ** powers

            melspec_transform = Audio2Mel(
                sampling_rate=target_sample_hz,
                n_fft=win_length,
                win_length=win_length,
                hop_length=win_length // 4,
                n_mel_channels=multi_spectral_n_mels
            ).to(device)
            self.mel_spec_transforms.append(melspec_transform)

            stft_transform = torchaudio.transforms.Spectrogram(
            n_fft=win_length,
            hop_length=win_length // 4,
            power=None,
            ).to(device)
            self.stft_transforms.append(stft_transform)

        try:
            self.pesq = PesqLoss(0.5,
                sample_rate=self.sample_rate, 
            ).to(device)
        except NameError:
            pass

    def get_mag_phase(self,x_complex):
        x_mag = torch.abs(x_complex)
        x_phase = x_complex / torch.clamp(x_mag, min=1e-6)
        return x_mag ,x_phase
    
    def log_complex(self,x_complex):
        x_mag , x_phase = self.get_mag_phase(x_complex)
        log_x_mag = torch.log10(torch.clamp(x_mag, min=1e-5))
        log_x_complex = log_x_mag * x_phase
        return log_x_complex

    def complex_loss(self,x_complex,x_hat_complex):
        # mag取log
        x_complex = self.log_complex(x_complex)
        x_hat_complex = self.log_complex(x_hat_complex)

        #求mae,mse
        complex_mae = torch.mean(torch.abs(x_complex - x_hat_complex))
        complex_mse = torch.mean(torch.abs(x_complex - x_hat_complex) ** 2)
        return complex_mae , complex_mse

    def cal_SISNR(self, source, estimate_source):
        """Calcuate Scale-Invariant Source-to-Noise Ratio (SI-SNR)
        Args:
            source: torch tensor, [batch size, sequence length]
            estimate_source: torch tensor, [batch size, sequence length]
        Returns:
            SISNR, [batch size]
        """
        EPS = 1e-8
        assert source.size() == estimate_source.size()
        # Step 1. Zero-mean norm
        source = source - torch.mean(source, axis = -1, keepdim=True)
        estimate_source = estimate_source - torch.mean(estimate_source, axis = -1, keepdim=True)
        # Step 2. SI-SNR
        # s_target = <s', s>s / ||s||^2
        ref_energy = torch.sum(source ** 2, axis = -1, keepdim=True) + EPS
        proj = torch.sum(source * estimate_source, axis = -1, keepdim=True) * source / ref_energy
        # e_noise = s' - s_target
        noise = estimate_source - proj
        # SI-SNR = 10 * log_10(||s_target||^2 / ||e_noise||^2)
        ratio = torch.sum(proj ** 2, axis = -1) / (torch.sum(noise ** 2, axis = -1) + EPS)
        sisnr = 10 * torch.log10(ratio + EPS)
        return sisnr

    def forward(self, x, x_hat, t_loss_weight=1.0,f_loss_weight = 1.0,c_loss_weight=0.0 ,
                s_loss_weight=1.0,p_loss_weight=0.0):
        # x是gt，x_hat是输出

        l1Loss = torch.nn.L1Loss(reduction='mean')
        l2Loss = torch.nn.MSELoss(reduction='mean')
    
        # A: recon loss
        recon_loss = l1Loss(x, x_hat)  # + l2Loss(x, x_hat)

        # SI-SNR
        sisnr = self.cal_SISNR(x, x_hat)
        sisnr_loss = -torch.mean(sisnr)

        # B: multiple spectral recon loss - eq (4) and (5) in https://arxiv.org/abs/2107.03312
        multi_spectral_recon_loss = 0.0
        for mel_transform in self.mel_spec_transforms:
            # mel_transform: (..., Time) -> (..., n_mel, Frame)
            if not self.use_power_spec_loss:
                orig_mel, recon_mel = map(mel_transform, (x, x_hat))

                l1_mel_loss = l1Loss(orig_mel, recon_mel)
                l2_mel_loss = l2Loss(orig_mel, recon_mel)
            else:
                orig_mel, orig_power = mel_transform(x, self.use_power_spec_loss)
                recon_mel, recon_power = mel_transform(x_hat, self.use_power_spec_loss)
                l1_mel_loss = l1Loss(orig_mel, recon_mel) * 0.5 + l1Loss(orig_power, recon_power) * 0.5
                l2_mel_loss = l2Loss(orig_mel, recon_mel) * 0.5 + l2Loss(orig_power, recon_power) * 0.5

            multi_spectral_recon_loss = multi_spectral_recon_loss + (l1_mel_loss + l2_mel_loss)
        multi_spectral_recon_loss = multi_spectral_recon_loss / len(self.mel_spec_transforms)

        
        # 多尺度stft复数loss
        multi_stft_complex_loss = 0.0
        for stft_transform in self.stft_transforms:
            x_complex, x_hat_complex = map(stft_transform, (x, x_hat))
            l1_stft_loss , l2_stft_loss = self.complex_loss(x_complex, x_hat_complex)

            multi_stft_complex_loss = multi_stft_complex_loss + (l1_stft_loss + l2_stft_loss)
        multi_stft_complex_loss = multi_stft_complex_loss / len(self.stft_transforms)


        x = x.squeeze(1)
        x_hat = x_hat.squeeze(1)
        
        if p_loss_weight>0.0: 
            try:
                pesq_loss = torch.mean(self.pesq(x, x_hat)) #很慢很慢，感觉用不了
            except:
                pesq_loss = torch.tensor(0.0).to(x.device)
        else:
            pesq_loss = torch.tensor(0.0).to(x.device)

        
        f_loss = multi_spectral_recon_loss
        t_loss = recon_loss
        c_loss = multi_stft_complex_loss # c for complex
        s_loss = sisnr_loss
        p_loss = pesq_loss
        
        total_loss = t_loss * t_loss_weight + f_loss * f_loss_weight + c_loss * c_loss_weight + s_loss*s_loss_weight + \
            p_loss*p_loss_weight

        return total_loss, t_loss, f_loss , c_loss , s_loss , p_loss