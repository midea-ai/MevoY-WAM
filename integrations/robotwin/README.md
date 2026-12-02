# RoboTwin 2.0

## 安装

请分别为 RoboTwin 仿真器和 MevoY-WAM 策略创建环境。按照 RoboTwin 的说明安装仿真器和仿真资源。将 RoboTwin 仓库切换到提交 `ea8b21121ebb3cd201ff5b3fe361944ac94eda3f`，并将其 XPolicyLab 子模块初始化到提交 `fa431ecd893ee706883e64fe5fe1464ec8cd928d`。在策略环境中安装支持 CUDA 的 PyTorch，并确保 GPU 支持 BF16。推理依赖的版本见 [requirements-robotwin.txt](requirements-robotwin.txt)。参见 [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) 和 [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab)。

在策略环境中进入 MevoY-WAM 仓库根目录，将 `ROBOTWIN_ROOT` 设为 RoboTwin 仓库的本地路径。运行以下命令安装推理依赖，并将两个策略目录复制到 XPolicyLab 的策略目录中。

```bash
bash integrations/robotwin/policy/MevoY-WAM-Mutual-0/install.sh "$PWD" "${ROBOTWIN_ROOT}/XPolicyLab"
cp -r integrations/robotwin/policy/MevoY-WAM-{Mutual,Mux}-0 "${ROBOTWIN_ROOT}/XPolicyLab/policy/"
```

使用运行策略服务的 Linux 账号，从[模型仓库](https://huggingface.co/Midea-AIRC/MevoY-WAM)安装所选策略的 RoboTwin 微调权重和运行所需的公共组件。下例安装 Mutual。安装 Mux 时，将 `entry` 改为 `MevoY-WAM-Mux-0`。

```bash
entry=MevoY-WAM-Mutual-0
python -m mevoy_wam.install --benchmark robotwin --model "$entry"
```

离线安装时，在同一命令末尾加上 `--from-dir /path/to/model-repo`。本地副本须保留 `robotwin/<模型>/model.safetensors`、`shared/wan/` 和其中的许可文件。Mux 还需要 `shared/dino/`。安装程序校验 SHA-256，将权重放在 `~/.mevoy-wam/robotwin/<模型>/`，将共享组件放在 `~/.mevoy-wam/wan/` 和 `~/.mevoy-wam/dino/`。同一账号可以在多个评测中复用这些组件，安装完成后策略可离线启动。

## 运行一个 RoboTwin 评测回合

将 `entry` 设为已安装的策略名称，并将示例中的 `mevoy-policy` 和 `robotwin-sim` 替换为策略和仿真器各自的 Conda 环境名。命令中相邻的两个 `0` 分别指定策略服务和仿真器使用的 GPU 编号。

```bash
entry=MevoY-WAM-Mutual-0
EVAL_ENV_TYPE=sim ROBOTWIN_SPLIT=demo_clean ROBOTWIN_EPISODES=1 \
  bash "${ROBOTWIN_ROOT}/XPolicyLab/policy/${entry}/eval.sh" \
  RoboTwin beat_block_hammer "${entry}" aloha_agilex ee 42 \
  0 0 mevoy-policy robotwin-sim
```

评测 Mux 时，请选择 `MevoY-WAM-Mux-0` 并使用其对应的微调权重。要运行随机化评测，请将 `ROBOTWIN_SPLIT` 设为 `demo_randomized`。省略 `ROBOTWIN_EPISODES` 时，评测器使用默认回合数。两个策略每次推理均规划 32 步动作并返回前 20 步，随后请求新的观测。
