import sys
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
import torch.nn.functional as F
import torchaudio.transforms as T
from itertools import cycle, zip_longest
from torch.linalg import vector_norm
from phaseaug.phaseaug import PhaseAug
import traceback

os.environ['CUDA_VISIBLE_DEVICES']= '0,1,2,3,4,5,6,7'


current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = "/root/hjk/lisa_release_root/"     

exp_name = os.path.basename(current_dir)
save_dir = os.path.join(project_root, "saves", exp_name)

sys.path.insert(0, current_dir)
sys.path.insert(0, project_root)

from common.dataset import Train_Flex
from model import Audio_Codec

from common.loss import DistortionLoss_Multi , Hinge_GANLoss

from src.discriminator.multiple_discriminator import MultipleDiscriminator

from itertools import chain

model_src = inspect.getmodule(Audio_Codec).__name__


def parse_args():

    parser = argparse.ArgumentParser(description="Train a model for audio reconstruction.")

    parser.add_argument("--root_dir", type=str, default="/root/hjk/new_audio/data/LibriTTS",
                        help="Root directory of the dataset.")
    parser.add_argument("--dataset_orig_freq", type=float, default=24000)
    parser.add_argument("-b","--batch_size", type=int, default=8, help="Batch size for training.")
    parser.add_argument("-lr","--learning_rate", type=float, default=1e-4, help="Learning rate for optimization.")
    parser.add_argument("--lr_decay", type=float, default=0.1, help="Learning rate for optimization.")
    parser.add_argument("--use_scheduler", type=bool, default=True,)
    parser.add_argument("--num_epochs", type=int, default=1000, help="Number of training epochs. 500")
    parser.add_argument("--max_step", type=int, default=1300000, help="Number of training steps. 1200000")
    parser.add_argument("--switch_step", type=int, default=900000, help="step when rd switch to disc. 900000")
    parser.add_argument("-p","--pretrain", type=str, default=None,)
    parser.add_argument("--pretrain_disc", type=str, default=None,)

    parser.add_argument("--load_disc", type=bool, default=True,help="True False")

    n_fft=640
    hop=160
    win_length=640
    parser.add_argument("--device", type=str, default="cuda:0",)
    parser.add_argument("--sample_rate", type=float, default=16000)
    parser.add_argument("--n_fft", type=int, default=n_fft, help="")
    parser.add_argument("--hop", type=int, default=hop, help="")
    parser.add_argument("--win_length", type=int, default=win_length, help="")
    parser.add_argument("--train_disc", type=bool, default=True,help="True False")
    parser.add_argument("-m","--mission_name", type=str, default=exp_name,
                        help="(model)_(date)_(disc)_(codebook_size)_(codebook_num)_(sample_rate)_(other)")#
    
    parser.add_argument("--wav_length", type=int, default=hop*120-(n_fft-hop), help="Target length of audio signals.")# 8064 16256 32512
    parser.add_argument("--flex_cfg", type=str, default="t",help="flex cfg to control model")
    parser.add_argument("--model_src", default=model_src)
    parser.add_argument("--lambda_t", type=float, default=3.0)
    parser.add_argument("--lambda_f", type=float, default=1.0)
    parser.add_argument("--lambda_c", type=float, default=0.0)
    parser.add_argument("--lambda_s", type=float, default=0.0)
    parser.add_argument("--lambda_disc", type=float, default=1.0)
    parser.add_argument("--lambda_vq_loss", type=float, default=1.0)
    parser.add_argument("--lambda_adv", type=float, default=1/9)
    parser.add_argument("--lambda_fm", type=float, default=100/9)
    parser.add_argument("--betas", default=[0.5,0.9])
    parser.add_argument("--f_loss_powers_of_two",default=tuple(range(5,12)))

    parser.add_argument("--print_freq", type=int, default=50)
    parser.add_argument("--save_freq", type=int, default=10000)

    parser.add_argument("--bandwidth", type=float, default=1500.0)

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

def WarmupLR(optimizer, warmup_step=1000, hold_step=600000,  down_step=1200000, max_lr=1, min_lr=0.1, **kwargs):
    # 注意返回的是乘数因子
    # 从0到warmup_step升，从warmup_step到hold_step平，从hold_step到down_step降
    alpha = (max_lr - min_lr) / warmup_step**2
    def lr_lambda(step):
        init_lr = min_lr
        s1 , s2 , s3 = warmup_step, hold_step , down_step
        if step < s1:
            return init_lr + alpha * step**2
        elif s1 <= step < s2:
            return max_lr
        elif s2 <= step < s3:
            return (max_lr - min_lr) / (s2 - s3) * step + (min_lr*s2 - max_lr*s3) / (s2 - s3)
        else:
            return min_lr
    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

class Metrics_Helper():
    def __init__(self):
        super().__init__()
        self.metrics={}
        self.averages={}
    def update(self, name, v):
        if name not in self.metrics:
            self.metrics[name] = [v]
        else:
            self.metrics[name].append(v)
    def avg(self):
        averages = {}
        for name, values in self.metrics.items():
            if len(values)==0:
                avg_value = 0.0
            else:
                avg_value = sum(values) / len(values)
            averages[name] = avg_value
        self.averages = averages
    def log_append(self,log_parts): # 用于把构建log parts list，最后组合与print在外面
        for name in sorted(self.averages.keys()):
            value = self.averages[name]
            log_parts.append(f"{name}: {value:.6f}")
        return log_parts
    def reset(self):
        self.metrics={}
        self.averages={}

class Trainer():
    def __init__(self,components):
        self.model = components["model"]
        self.dataloader = components["dataloader"]
        self.criteria = components["criteria"]
        self.opt = components["optimizer"]
        self.disc = components["discriminator"]
        self.device = components["device"]
        self.log_file = components["log_file"]
        self.metrics_helper = components["metrics_helper"]
        self.scheduler = components["scheduler"]
        self.other ={}

    def model_forward(self,x):
        x = x.to(self.device)  # 将数据移动到指定设备

        shift = args.n_fft-args.hop
        x_pad = torch.zeros(x.shape[0],shift).to(self.device)
        x_in = torch.cat([x,x_pad],dim=-1)

        self.model.reset_cache() #每轮之前清cache

        # 前向传播
        if 1:
            x_hat , vq_loss = self.model(x_in)

        x_hat = x_hat[:,shift:]

        return x_hat , vq_loss 

    def compute_disc_loss(self, gt,x_hat):

        discriminator = self.disc["multiplediscriminator"]

        real, fake = gt.clone(), x_hat.detach()
        real_disc_outputs = discriminator(real)
        fake_disc_outputs = discriminator(fake)

        disc_losses = []
        real_loss_list, fake_loss_list = [], []

        for real_output, fake_output in zip(real_disc_outputs, fake_disc_outputs):
            real_logits, real_intermediates = real_output
            fake_logits, fake_intermediates = fake_output

            real_loss,fake_loss = self.criteria["gan_loss"].disc_loss(real_logits,fake_logits)

            one_disc_loss = real_loss + fake_loss
            disc_losses.append(one_disc_loss)
            real_loss_list.append(real_loss)
            fake_loss_list.append(fake_loss)
            
        disc_loss = torch.stack(disc_losses).mean()
        real_loss = torch.stack(real_loss_list).mean()
        fake_loss = torch.stack(fake_loss_list).mean()
        output = {
            'disc_loss': disc_loss,
            'real_loss': real_loss,
            'fake_loss': fake_loss,
        }
        return output
    
    def compute_gan_loss(self, gt, x_hat):
        
        discriminator = self.disc["multiplediscriminator"]

        fake_disc_outputs = discriminator(x_hat)
        with torch.no_grad():
            real_disc_outputs = discriminator(gt)

        adversarial_losses = []
        disc_feature_losses = []
        for real_output, fake_output in zip(real_disc_outputs, fake_disc_outputs):
            real_logits, real_intermediates = real_output
            fake_logits, fake_intermediates = fake_output

            adversarial_losses.append(self.criteria["gan_loss"].gen_loss(fake_logits))
            for i, (real_inter, fake_inter) in enumerate(zip(real_intermediates, fake_intermediates)):
                feat_match_layer_start = -1
                if i >= feat_match_layer_start:
                    _loss = F.l1_loss(real_inter.detach(), fake_inter)
                    disc_feature_losses.append(_loss)

        adversarial_loss = torch.stack(adversarial_losses).mean()
        feat_match_loss = torch.stack(disc_feature_losses).mean()

        # calculate losses
        adversarial_loss_weight = args.lambda_adv
        feat_match_loss_weight = args.lambda_fm

        # 之后的20000步里，逐渐增大ganloss的weight，从0线性增大到1 , args.lambda_disc在外面处理
        gan_weight = 1.0 * min(1.0, (global_step - args.switch_step) / 20000)

        gan_loss = gan_weight*(adversarial_loss * adversarial_loss_weight + feat_match_loss * feat_match_loss_weight)

        output = {
            "adv_loss":adversarial_loss,
            "fm_loss":feat_match_loss,
            "gan_loss":gan_loss,
        }
        return output

    def compute_d_loss(self, y, y_):
        gen_loss = .0
        output = {}

        if "rd_loss" in self.criteria:
            d_loss , t_loss , f_loss, c_loss,_,_ = self.criteria["rd_loss"](y,y_,
                                                                   t_loss_weight=args.lambda_t,
                                                                   f_loss_weight = args.lambda_f,
                                                                   c_loss_weight = args.lambda_c,
                                                                   s_loss_weight=args.lambda_s)
            gen_loss += d_loss
            output['d_loss'] = d_loss
            output['t_loss'] = t_loss
            output['f_loss'] = f_loss
            output['c_loss'] = c_loss

        return output

    def print_and_log(self,log_file,other_info = []):
        # 平均
        self.metrics_helper.avg()

        # 生成输出信息
        log_parts = []
        log_parts.append(f"Global Step: {global_step}")
        log_parts = self.metrics_helper.log_append(log_parts)
        log_parts.append(f"Mission: {args.mission_name}")
        for info in other_info:
            log_parts.append(info)
        log_str = ", ".join(log_parts) + ",\n"
        # 打印信息
        print(log_str, end="")

        # 写入日志文件
        with open(log_file, "a") as f:
            f.write(log_str)

        # 重置计数器和计时器
        self.metrics_helper.reset()

        return

    def train_disc(self,gt,x_hat,vq_loss):
        gen_opt, disc_opt = self.opt["gen"], self.opt["disc"]

        # discriminator 
        disc_losses = self.compute_disc_loss(gt, x_hat)
        disc_loss = disc_losses['disc_loss']
        disc_opt.zero_grad()
        disc_loss.backward()
        for name,d in self.disc.items():
            torch.nn.utils.clip_grad_norm_(d.parameters(), 1.0) # 梯度裁剪

        disc_opt.step()

        for name , value in disc_losses.items():
            self.metrics_helper.update(name,value.item())

        # generator
        d_losses = self.compute_d_loss(gt,x_hat)
        gan_losses = self.compute_gan_loss(gt, x_hat)

        gen_loss = d_losses["d_loss"] + args.lambda_disc * gan_losses["gan_loss"] + args.lambda_vq_loss * vq_loss
        gen_opt.zero_grad()
        gen_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0) # 梯度裁剪

        gen_opt.step()

        for name , value in d_losses.items():
            self.metrics_helper.update(name,value.item())
        for name , value in gan_losses.items():
            self.metrics_helper.update(name,value.item())
        self.metrics_helper.update("vq_loss",vq_loss.item())

        # sche step
        if args.use_scheduler:
            gen_sche, disc_sche = self.scheduler["gen"], self.scheduler["disc"]
            gen_sche.step()
            disc_sche.step()
        
    def train_rd(self,gt,x_hat,vq_loss):
        gen_opt = self.opt["gen"]
        # generator
        d_losses = self.compute_d_loss(gt, x_hat)
        gen_loss = d_losses['d_loss'] + args.lambda_vq_loss * vq_loss

        gen_opt.zero_grad()
        gen_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0) # 梯度裁剪
        gen_opt.step()

        if args.use_scheduler:
            gen_sche = self.scheduler["gen"]
            gen_sche.step()
        for name , value in d_losses.items():
            self.metrics_helper.update(name,value.item())
        self.metrics_helper.update("vq_loss",vq_loss.item())

    def train_one_epoch(self,print_freq,save_freq):
        self.other['print_freq'] = print_freq
        self.other['save_freq'] = save_freq

        global global_step
        self.model.to(self.device)
        self.model.train()

        start_time = time.time()  # 开始计时

        for batch_idx, (x,gt) in enumerate(self.dataloader):
            x = x.to(self.device)
            gt = gt.to(self.device)

            x_hat , vq_loss = self.model_forward(x)

            if 1:
                gt = gt.unsqueeze(1)
                x_hat = x_hat.unsqueeze(1) 

            if args.train_disc and global_step > args.switch_step:
                self.train_disc(gt,x_hat,vq_loss)
            else:
                self.train_rd(gt,x_hat,vq_loss)
            
            global_step += 1

            # 打印
            if global_step % print_freq == 0:
                end_time = time.time()  # 结束计时
                elapsed_time = end_time - start_time  # 计算所用时间
                time_now = time.strftime("%m-%d_%H-%M", time.localtime())
                #其它信息放这里
                other_info = []
                other_info.append(f"cur_lr: {self.opt['gen'].param_groups[0]['lr']:.6f}")
                other_info.append(f"Time_now: {time_now}")
                other_info.append(f"Time: {elapsed_time:.2f}s")
                self.print_and_log(log_file=self.log_file,other_info=other_info)
                start_time = time.time()  # 重新开始计时

            # 保存
            if global_step %save_freq ==0 and global_step>0:
                self.save_model(os.path.join(save_dir,f"ckpt/iter_{global_step}.model"))
                self.save_model(os.path.join(save_dir,f"save/last.model"))

            if global_step == args.switch_step:
                self.save_model(os.path.join(save_dir,f"save/switch.model"))

            if global_step >= args.max_step:
                return global_step

        return global_step

    def save_model(self,save_path=os.path.join(save_dir,"ckpt/last.model")):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(self.model.state_dict(), save_path)
        print(f"Model saved to '{save_path}' at Global Step: {global_step}")
        if args.train_disc:
            # 保存多个disc于同一个文件，先放入一个dict中
            save_path_disc = save_path.replace(".model", ".disc")
            disc_state_dicts = {name: disc.state_dict() for name, disc in self.disc.items()}
            torch.save(disc_state_dicts, save_path_disc)

    def load_model(self):
        if args.pretrain is not None:
            print(f"Loading pre-trained model from '{args.pretrain}'")
            pretrained_dict = torch.load(args.pretrain, map_location=args.device)

            #部分加载
            # 获取当前模型的状态字典
            model_dict = self.model.state_dict()

            # 过滤掉不匹配的键
            pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}

            # 更新当前模型的权重
            model_dict.update(pretrained_dict)
            self.model.load_state_dict(model_dict)

            print("Pre-trained model loaded successfully.")

            root, ext = os.path.splitext(args.pretrain)
            disc_path = root + ".disc"
            if os.path.exists(disc_path) and args.train_disc and args.load_disc:
                print(disc_path)
                disc_state_dicts = torch.load(disc_path, map_location=args.device)
                for name, state_dict in disc_state_dicts.items():
                    self.disc[name].load_state_dict(state_dict)

        if args.pretrain_disc is not None:
            disc_path = args.pretrain_disc
            if os.path.exists(disc_path):
                print("loading disc from args.pretrain_disc")
                disc_state_dicts = torch.load(disc_path, map_location=args.device)
                for name, state_dict in disc_state_dicts.items():
                    self.disc[name].load_state_dict(state_dict)

    def freeze(self):
        for param in self.model.parameters():
            param.requires_grad = False
        # 解冻某 module 模块的参数
        for param in self.model.decoder.parameters():
            param.requires_grad = True
        print("freezed")
        with open(self.log_file, "a") as f:
            f.write("freezed\n")
    
    def unfreeze(self):
        for param in self.model.parameters():
            param.requires_grad = True

        print("unfreezed")
        with open(self.log_file, "a") as f:
            f.write("unfreezed\n")

def train(args):
    n_fft = args.n_fft
    hop_length = args.hop
    win_length = args.win_length

    sample_rate = args.sample_rate

    nq = int(args.bandwidth//250.0)

    flex_cfg = args.flex_cfg

    config_dict= {
        "n_fft":n_fft,
        "hop_length":hop_length,
        "win_length":win_length,
        "sample_rate":sample_rate,
        "nq":nq,
        "flex_cfg":flex_cfg,
    }
    config = SimpleNamespace(**config_dict)

    # 数据集和数据加载器
    en_dataset = Train_Flex(root_dir=args.root_dir, orig_freq=args.dataset_orig_freq,wav_length=args.wav_length, sample_rate=args.sample_rate)

    dataset = en_dataset

    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=4,drop_last=True)

    # 模型
    model = Audio_Codec(config).to(args.device)

    # 损失函数
    criteria = nn.ModuleDict()
    if 1:
        criteria['rd_loss'] = DistortionLoss_Multi(target_sample_hz=args.sample_rate,
                                                   multi_spectral_window_powers_of_two=args.f_loss_powers_of_two)
    criteria['l1_loss'] = torch.nn.L1Loss()
    criteria['l2_loss'] = torch.nn.MSELoss()

    criteria['gan_loss'] = Hinge_GANLoss()

    criteria = criteria.to(args.device)

    optimizer={}
    discriminator = {}
    scheduler = {}

    if args.train_disc:
        disc_conf_list = [{"name": "encodec_multi_scale_stft_discriminator","filters": 32}]
        # disc
        discriminator["multiplediscriminator"]=MultipleDiscriminator(disc_conf_list=disc_conf_list).to(args.device)
        disc_params = chain.from_iterable(disc.parameters() for disc in discriminator.values())
        optimizer_disc = optim.AdamW(disc_params, lr=args.learning_rate, betas=args.betas)
        optimizer["disc"] = optimizer_disc

    # 优化器
    optimizer_gen = optim.AdamW(model.parameters(), lr=args.learning_rate, betas=args.betas)

    optimizer["gen"] = optimizer_gen

    # global_step
    global global_step
    global_step = get_global_step(args.pretrain)
    print("global_step:",global_step)

    # scheduler
    if args.use_scheduler:
        scheduler["gen"] = WarmupLR(optimizer["gen"],
                                max_lr=1.0,min_lr=args.lr_decay)
        scheduler["gen"].last_epoch = global_step
        if args.train_disc:
            scheduler["disc"] = WarmupLR(optimizer["disc"],
                                    max_lr=1.0,min_lr=args.lr_decay)
            scheduler["disc"].last_epoch = global_step

    # 创建日志文件
    time_now = time.strftime("%m-%d_%H-%M", time.localtime())
    log_file = os.path.join(save_dir,f"log/log_{global_step}_{time_now}.txt")
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    with open(log_file, "w") as f:
        f.write("Training Configuration:\n")
        for key, value in vars(config).items():
            f.write(f"{key}: {value}\n")
        f.write("\nCommand Line Arguments:\n")
        for key, value in vars(args).items():
            f.write(f"{key}: {value}\n")
        f.write("\nTraining Logs:\n")

    for key, value in vars(config).items():
        print(f"{key}: {value}\n")
    for key, value in vars(args).items():
        print(f"{key}: {value}")

    metrics_helper = Metrics_Helper()

    # 构建components
    components = {
        "model":model,
        "dataloader":dataloader,
        "criteria":criteria,
        "optimizer":optimizer,
        "discriminator":discriminator,
        "device":args.device,
        "log_file":log_file,
        "metrics_helper":metrics_helper,
        "scheduler":scheduler,
    }

    # 构建trainer
    trainer = Trainer(components)

    trainer.load_model()


    # 记录训练参数
    train_list = []
    for name, param in trainer.model.named_parameters():
        if param.requires_grad:
            train_list.append(name)
    with open(log_file, "a") as f:
        for item in train_list:
            f.write(f"{item}\n")  # 每个元素后加换行符

    # 开始训练
    max_epoch = args.num_epochs
    for epoch in range(max_epoch):
        print("epoch",epoch)
        print("dataloader_len",len(dataloader))
        time_now = time.strftime("%m-%d_%H-%M", time.localtime())
        with open(log_file, "a") as f:
            f.write(f"epoch: {epoch}\n")
            f.write(f"dataloader_len: {len(dataloader)}\n")
            f.write(f"time_now: {time_now}\n")
            
        global_step = trainer.train_one_epoch(
            print_freq=args.print_freq, 
            save_freq=args.save_freq
        )

        if global_step>=args.max_step:
            return

# 主函数
if __name__ == "__main__":
    # 解析参数
    args = parse_args()
    train(args)

