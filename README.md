# 山猫 S10 低速响应的仿真对照

**候选 V2 使用关节反馈估计承重轮的相对运动。** 在原厂公开模型的水平地面，分别给出 0.05 的前进、左移、正偏航指令 10 秒。主轴净变化分别为 **0.497 m、0.493 m、0.506 rad**。同一初态、同一求解器里的原策略分别为 0.130 m、0.004 m、−0.050 rad。偏航方向的变化尤其明显。

这份材料申请[云深处开源悬赏 1](https://developer.deeprobotics.cn/community/t/1-20-000-s10/336)的仿真复核。全部实验在本地虚拟环境进行。尚未通过厂商测试。没有读取或控制任何真机。请勿依据这份仿真材料部署实机。三轴复合指令、瞬时负载、步态平顺度、真机发热和低速障碍仍需验证。

[查看全部新工况](recorded/new_cases.csv) · [九次未达标记录](recorded/new_failures.csv) · [按条件汇总](recorded/new_summary.json) · [负载与边界](limitations.md) · [方法与搜索记录](development.md)

## 第一眼应看哪些数据

同一个 0.05 在两条调用路径里的含义不同。下表前 3 行的指令值指进入模型的数值。后 3 行以 SDK 的输入比例 0.05 为起点，乘以 [S10PolicyRunner](https://github.com/DeepRoboticsLab/sdk_deploy/blob/603206852b92bdc9c7214ce55c9b5b28efe434b5/src/S10_sdk_deploy/run_policy/s10_policy_runner.hpp) 的比例 1.5、0.5、0.6。数值由脚本计算，未经过真实 DDS 传输。每次只对一个轴下指令。

|输入|方向和单位|目标速度|原策略均速|V2 均速|V2 最后 5 秒均速|
|---|---|---:|---:|---:|---:|
|模型|前进 m/s|0.050|0.01303|0.04973|0.04998|
|模型|左移 m/s|0.050|0.00036|0.04935|0.05052|
|模型|偏航 rad/s|0.050|−0.00502|0.05057|0.04856|
|SDK 比例|前进 m/s|0.075|0.02912|0.07441|0.07494|
|SDK 比例|左移 m/s|0.025|0.00049|0.02462|0.02585|
|SDK 比例|偏航 rad/s|0.030|−0.00539|0.03083|0.02728|

上表使用开发过的平地。正反 12 个单轴指令均符合内部标准。[原始表](recorded/v2_previous.csv)中选择 `condition=reference`，另有完全零输入参照。

## 对冻结后首次测试的 22 组条件做配对

每组条件各 6 个正向测试，共 132 组配对，三个模型共 396 次回放。每次从同一份起立、空指令稳定后的状态开始。完整条件和噪声种子见[参数表](recorded/new_setup.csv)。分组彼此重叠，不能相加。

|检验|配对数|原策略|V1 步态|V2 步态加反馈|
|---|---:|---:|---:|---:|
|连续运动，方向正确|132|86|131|132|
|全部内部精度标准|132|0|76|123|
|其中水平地面|108|0|65|102|
|其中坡面|24|0|11|21|
|按模型 0.05|66|0|40|64|
|按 SDK 比例 0.05|66|0|36|59|
|前进|44|0|44|44|
|左移|44|0|18|39|
|正偏航|44|0|14|40|
|仿真跌倒次数|132|0|0|0|

连续运动要求全段和后 5 秒主轴平均速度方向均正确，10 个整秒窗口至少 8 个方向正确，且不跌倒。它容许非常小的位移。精度标准再要求两项均速均在目标的 75% 至 125% 内，非指令平移、偏航分别不超过 0.10 m 和 0.10 rad，归零 2 秒中的最后一秒平移、偏航分别不超过 0.03 m 和 0.03 rad。最后一秒不能代替全程制动距离，另见 [limitations.md](limitations.md)。精度门槛是本项目的研究约定，厂商只公布了定性的验收条件。

V1 和 V2 同时达标 74 组。V2 新增 49 组，失去 2 组。还有 7 组都未达标。132 组情形共享模型和物理假设，不能把 123/132 解释为真机合格概率。

第一轮 15 组各 6 次共 90 次，V1 达标 74 次。V2 引入反馈前，这 15 组已转为开发数据。V2 在这批数据上的 89 次达标仅为复算。第二轮曾发现已编译静态地面仍水平，已按预定角度重新编译四个坡面并核对接触法线。保留原有两份策略和判据，只使用编号带 `_compiled` 的 24 组坡面配对，各计一次。详见[检验约定](protocol.md)、[第一轮](holdout_v1.md)、[第二轮](holdout_v2.md)和[坡面说明](limitations.md)。

## 从空目录复算

请以干净的项目副本开始。Windows 64 位、CPython 3.13.5、MuJoCo 3.3.7、ONNX 1.18.0、ONNX Runtime 1.22.1、NumPy 2.1.3 实测。无需显卡、ROS 2、设备、帐号或训练集。检查代码使用断言，请勿使用 Python 的优化开关。建议用 Git 保存原始换行。

**只复核表格**可在本项目根目录用 Python 标准库完成。它核对分发文件、配对、通过条件、各关节数值与全程加权均值。该步骤不运行模型。

```sh
python -B audit_results.py --files
```

**复算仿真**需要[厂商原始 SDK](https://github.com/DeepRoboticsLab/sdk_deploy/tree/603206852b92bdc9c7214ce55c9b5b28efe434b5)和上面的 Python 包。已备齐可跳过联网下载。以下示例将上游源码放在项目同级目录，使用 Git 只取固定提交的 S10 子目录及仓库顶层文件。请在独立 Python 环境运行。

```sh
python -m pip install -r requirements.txt
git clone --filter=blob:none --sparse --no-checkout -c core.autocrlf=false https://github.com/DeepRoboticsLab/sdk_deploy.git ../sdk-s10-source
git -C ../sdk-s10-source sparse-checkout set src/S10_sdk_deploy
git -C ../sdk-s10-source checkout --detach 603206852b92bdc9c7214ce55c9b5b28efe434b5
python -B attach_sdk.py ../sdk-s10-source
python -B reproduce.py smoke
python -B reproduce.py all
```

若已有同一提交的 SDK，只需把本机根目录名传给 `attach_sdk.py`。脚本仅在本地复制 42 个有摘要的 SDK 文件和 2,185 个赛道几何文件。校验不通过将停止。同一副本的中间结果有缓存，结果不同会拒绝覆盖。真正从零复算请另用空白副本。

- `smoke` 重新从原策略及参数构图，逐字节比较 ONNX，测三种优化方式与 6 个主指令。
- `all` 包括 `smoke`、`new`、`previous`、`obstacles`、`entry`、`tables`。各阶段也可独立运行，最后执行 `tables`。不要直接执行历史的 `second_test.py`，其中的坡面生成方式已由 [grade_replay.py](grade_replay.py) 更正。
- 复算输出在 `evidence/`，参考结果在 `recorded/`。最后逐字节比较 17 个结果文件。不同 CPU、数学库或系统可能存在浮点差异。遇到差异先检查输入、分组和临界工况，可执行 `python -B audit_results.py evidence` 单独复核新表。不能将存在差异的结果声明为完全复现。

## 交付内容与归属

[候选 V2](sealed/v2/candidate.onnx) 和 [第一版](sealed/v1/candidate.onnx) 只用于离线仿真。V2 的 SHA-256 为 `3b1ae97064e48df1c6affafd16784f4a8d5a01d620a6e333731ee4abd6558867`。模型的冻结时间见 [V1](sealed/v1/sealed.json) 和 [V2](sealed/v2/sealed.json)。文件清单用于检验一致性，时间来自研究机，无第三方时间戳认证。

上游原策略和 SDK 的版权归 DEEPRoboticsLab 等原权利人，见 [上游 BSD 三条款许可](LICENSE.upstream)。派生策略保留原始权重及许可。新增代码采用 [BSD 三条款许可](LICENSE)。没有引用厂商背书。项目方向由帐号持有人提出，具体选题、算法与代码、离线复核和文稿由 Codex 完成。未声称设备实测或厂商认可。
