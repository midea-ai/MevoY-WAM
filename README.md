# MevoY-WAM

## 安装与评测

RoboTwin 和 RoboDojo 的仿真评测均支持 `MevoY-WAM-Mutual-0` 和 `MevoY-WAM-Mux-0`。两个基准使用各自的微调权重和 XPolicyLab 版本，请按目标基准选择指南。

| 评测基准 | 机器人 | 安装与评测示例 |
| --- | --- | --- |
| RoboTwin 2.0 | Aloha-AgileX | [安装策略并运行 `beat_block_hammer`](integrations/robotwin/README.md) |
| RoboDojo 仿真 | ARX X5 | [安装策略并运行 `stack_bowls`](integrations/robodojo/README.md) |
| RoboDojo 真机 | ARX X5、Piper、Piper X | [安装 Mutual 或 Mux 策略并配置工位](integrations/robodojo/README.md#真机评测) |

三个评测环境的微调权重和公共组件均可从[模型仓库](https://huggingface.co/Midea-AIRC/MevoY-WAM)安装。安装策略环境后，运行 `python -m mevoy_wam.install --help` 查看模型选择和离线安装选项。

## 许可证

美的依据《美的模型许可协议（非商业使用版）》提供 MevoY-WAM 推理代码。协议全文见[英文版](LICENSE)和[中文版](LICENSE.zh-CN)。XPolicyLab 启动脚本模板沿用 [Apache 2.0 许可证](XPolicyLab-LICENSE)。
