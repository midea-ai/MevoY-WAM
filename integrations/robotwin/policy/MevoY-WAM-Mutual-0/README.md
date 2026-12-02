# MevoY-WAM-Mutual-0

Evaluation-only RoboTwin policy with native Aloha-AgileX end-effector control. Install the MevoY-WAM runtime and place the approved finetune at `~/.mevoy-wam/robotwin/MevoY-WAM-Mutual-0/model.safetensors` for the policy server account. Pass `MevoY-WAM-Mutual-0` as the launcher’s `ckpt_name`.

The launcher accepts `ROBOTWIN_SPLIT=demo_clean` or `demo_randomized` and optional `ROBOTWIN_EPISODES`. It requests unseen instructions, plans 32 steps, and returns 20 actions. See the MevoY-WAM release README for installation and the pinned evaluator.

## Installation

In the policy environment, run `bash install.sh /path/to/mevoy-wam /path/to/RoboTwin/XPolicyLab`. Copy this policy directory into the pinned XPolicyLab checkout’s `policy/` directory. Select `aloha_agilex` and `ee` in the launcher.
