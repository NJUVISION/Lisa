import os

# 获取当前目录的绝对路径
current_dir = os.path.abspath(os.getcwd())

# 向上找两级，得到 new_audio/
new_audio_dir = os.path.dirname(os.path.dirname(current_dir))

# 确保当前是在 new_audio/runs/xxx 下
if not current_dir.startswith(os.path.join(new_audio_dir, "runs")):
    raise RuntimeError("请在 new_audio/runs/<exp_name> 目录下运行此脚本")

# 获取实验名（即当前目录的 basename）
exp_name = os.path.basename(current_dir)

# 构建 saves 下的目标路径
saves_exp_dir = os.path.join(new_audio_dir, "saves", exp_name)

# 创建子目录
for subdir in ["ckpt", "log", "save", "output"]:
    os.makedirs(os.path.join(saves_exp_dir, subdir), exist_ok=True)

print(f"已创建目录: {saves_exp_dir}/{{ckpt,log,save,output}}")