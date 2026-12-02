# RoboDojo 评测

`MevoY-WAM-Mutual-0` 和 `MevoY-WAM-Mux-0` 接收三个 RGB 相机的图像，为双臂 ARX X5 预测 32 步末端执行器绝对动作。两个策略的模型随机种子均为 42。Mutual 去噪 10 步，Mux 去噪 2 步。两者均支持单环境推理，也可按环境标识对多个仿真环境的观测进行批量推理。

## 仿真环境安装

将 `ROBODOJO_ROOT` 设为 [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) 仓库的本地路径。在该仓库中切换到提交 `82e1ba3f323dccc851c730f960697050b2591a25`，然后运行 `git submodule update --init XPolicyLab`。XPolicyLab 子模块应位于提交 `432f82b1758c5b1202e42a3dfe014546dbc50871`。按照 RoboDojo 的说明安装仿真环境和资源。

另建策略环境，安装支持 CUDA 的 PyTorch，并确保 GPU 支持 BF16。两个策略均依赖本仓库及指定版本的 [OpenWAM 推理代码](https://github.com/OpenWAM-Official/OpenWAM/tree/d8dd33d8576b475f5a5cdc6fb8ca902778a199b3)。在策略环境中进入 MevoY-WAM 仓库根目录，运行以下命令。

```bash
bash integrations/robodojo/policy/MevoY-WAM-Mutual-0/install.sh "$PWD" "${ROBODOJO_ROOT}/XPolicyLab"
cp -r integrations/robodojo/policy/MevoY-WAM-{Mutual,Mux}-0 "${ROBODOJO_ROOT}/XPolicyLab/policy/"
```

使用运行策略服务的 Linux 账号，从[模型仓库](https://huggingface.co/Midea-AIRC/MevoY-WAM)安装所选策略的仿真微调权重和所需公共组件。下例安装 Mutual。安装 Mux 时，将 `entry` 改为 `MevoY-WAM-Mux-0`。

```bash
entry=MevoY-WAM-Mutual-0
python -m mevoy_wam.install --benchmark robodojo --model "$entry"
```

离线安装时，在同一命令末尾加上 `--from-dir /path/to/model-repo`。本地副本须保留 `robodojo/<模型>/model.safetensors`、`shared/wan/` 和其中的许可文件。Mux 还需要 `shared/dino/`。安装程序校验 SHA-256，将仿真权重放在 `~/.mevoy-wam/robodojo/<模型>/`。同一账号可在多项评测中复用已校验的公共组件。若已分别部署公共组件，原有的 `prepare_checkpoint.py --model "$entry" --stdin` 仍可从标准输入单独安装微调权重。

## 运行仿真评测

将 `entry` 设为已安装的策略名称，并将 `mevoy-policy` 和 `robodojo-sim` 替换为实际的策略和仿真器 Conda 环境名。示例使用仿真随机种子 0。紧随 `ee` 的三个数字依次为仿真随机种子、策略服务 GPU 编号和仿真器 GPU 编号。

```bash
entry=MevoY-WAM-Mutual-0
EVAL_ENV_TYPE=sim bash "${ROBODOJO_ROOT}/XPolicyLab/policy/${entry}/eval.sh" \
  RoboDojo stack_bowls "${entry}" arx_x5 ee 0 0 0 mevoy-policy robodojo-sim
```

[Mutual 提交清单](../../submissions/robodojo/mutual-0.json)记录了三个随机种子的历史仿真结果，[Mux 提交清单](../../submissions/robodojo/mux-0.json)仅记录随机种子 0 的结果。两项结果均待主办方核验。

## 真机评测

Mutual 和 Mux 各有一份真机微调权重。每个模型都支持 ARX X5、Piper 和 Piper X，推理时按机器人选择归一化参数。策略读取头部与左右腕部的 RGB 图像、各臂基座系下的绝对位姿和夹爪开度，返回同一坐标系下的 32 步动作。模型随机种子为 42，同步去噪 10 步。

将 `ROBODOJO_ROOT` 指向主办方提供的真机工作区，其中包含 XPolicyLab 和 `src/task_env/real_env_client.py`。在支持 CUDA 和 BF16 的策略环境中，从 MevoY-WAM 根目录安装策略。下例安装 Mux。安装 Mutual 时，将 `model` 改为 `MevoY-WAM-Mutual-0`。两个真机入口均可与仿真入口并存。

```bash
model=MevoY-WAM-Mux-0
entry="${model}-Real"
bash "integrations/robodojo/policy/${entry}/install.sh" "$PWD" "${ROBODOJO_ROOT}/XPolicyLab"
cp -r "integrations/robodojo/policy/${entry}" "${ROBODOJO_ROOT}/XPolicyLab/policy/"
```

运行以下命令安装所选模型的真机微调权重和所需公共组件。

```bash
python -m mevoy_wam.install --benchmark robodojo-real --model "$model"
```

离线安装同样支持 `--from-dir /path/to/model-repo`。真机权重在模型仓库中的路径是 `robodojo/<模型>/real/model.safetensors`，在策略服务账号下的安装位置是 `~/.mevoy-wam/robodojo-real/<模型>/model.safetensors`。公共组件与仿真评测共用。权重校验值和推理参数见 [Mutual 真机清单](../../submissions/robodojo/real-mutual-0.json)和 [Mux 真机清单](../../submissions/robodojo/real-mux-0.json)。

将环境变量 `BASE_CFG` 导出为主办方提供的工位配置文件路径，并将命令末尾的两个环境名替换为实际策略和工位客户端的 Conda 环境。示例使用 ARX X5 的 `cover_blocks` 任务。其他任务请选用对应的本体标识 `piper`、`piper_x` 或 `arx_x5`。

```bash
EVAL_ENV_TYPE=real bash "${ROBODOJO_ROOT}/XPolicyLab/policy/${entry}/eval.sh" \
  RoboDojo_real cover_blocks "$model" arx_x5 ee 0 0 0 mevoy-policy robodojo-real
```
