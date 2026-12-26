# 从低速死区到承重接触反馈

## 可证伪的想法

小幅指令下，速度输入可以变化而机身几乎不动。纵向有轮子可滚，横移需要不同的接触序列。仅放大指令会把速度输出、方向、非目标轴和停稳效果混在一起。这里拆开考察两个问题。第一，轮腿是否能形成稳定的低速运动周期。第二，载荷或摩擦变化后，能否用原观测中的物理量估计地面相对运动，并纠正运动幅度。

实验顺序与模型版本见 [protocol.md](protocol.md)、[holdout_v1.md](holdout_v1.md)、[holdout_v2.md](holdout_v2.md)。研究者看过的场景都按开发数据处理。V1 和 V2 的横移、偏航积分增益也有差异，配对改善属于整版改动，不能全部归于接触估计器。

## 信号和计算边界

以 [sdk_deploy 固定提交](https://github.com/DeepRoboticsLab/sdk_deploy/tree/603206852b92bdc9c7214ce55c9b5b28efe434b5) 的 S10.xml、原始 ONNX、模拟器与策略顺序为依据。仿真步长 1 ms，起立分为两个 2 秒阶段。接着 4 秒原策略零指令，前 150 个策略周期渐进接管。配对从这一刻复制模型状态。每个策略周期为 20 ms，关节 PD 每个物理步重算。接口倍率、默认角、PD、关节顺序和负载计算可在 [rig.py](rig.py) 查到。

输入 `obs[1,57]`，输出 `actions[1,16]`，均为单精度浮点。按从零开始、右端不含计数。

|输入|来源|
|---|---|
|0–2|机体角速度乘 0.25|
|3–5|世界向下单位向量在机体的投影|
|6–8|进入模型的三个指令值|
|9–24|关节位置减默认值，四个轮角位置为零|
|25–40|各关节速度乘 0.05|
|41–56|上一帧模型原始动作，尚未经接管系数与执行比例变换|

原模型的 7 个计算节点和参数张量均保留。低速分支与切换规则进入同一个 ONNX，未重新训练多层感知器。输出先是四条腿各三个关节，再是四个轮。代码中用 `TO_ROBOT` 映射回每腿四个自由度。新分支没有外部计步器、真实接触力、世界位置、机体平动真值、地形或负载标签。真值只用于开发时的解释、搜索和测试打分。

## 第一版

按左前、右前、左后、右后排列，令 L=(1,−1,1,−1)，B=(1,1,−1,−1)。将上一帧动作换算为物理目标，用 k、h 分别表示四个膝、髋俯仰目标。相位投影为

```text
c = − dot(k,L) / (4 × 0.08)
s = (dot(h,L)/4 − 0.04 c) / 0.01
K = dot(k,B) / 4
```

对 (c,s) 做限幅、旋转和起步过渡，形成约 2 Hz 的步态。轮速的共同分量处理前进，差动分量配合角速度反馈，腿部主谐波与高次谐波交替卸载和承重。正负侧移和正负偏航各有一组参数。几何、滑动和横向传力均随地面变化，单靠预估幅度有偏差。

[compose.py](compose.py) 保留原策略输出，并按投影重力、角速度及指令大小切换。令速度指标为三个指令数值绝对值的最大值，这是开关阈值用的工程量，平动与转动单位不同。直立且指标处于 (0.006,0.085) 时可进入低速分支。上一帧满足步态识别条件时维持区间为 (0.004,0.098)。低速刚归零时根据相位逐步收步，完全静止的原策略分支与收步过渡必须分开评估。超过范围或明显倾斜时返回原模型输出，不能保证经过不同低速历史后的轨迹一致。

## 第二版

[adaptive.py](adaptive.py) 和 [odometry.py](odometry.py) 用当前关节角、关节速度、陀螺仪及上一帧物理目标估计接触轮速度。具体运动学含 0.18 m 连杆、0.081 m 轮半径和机身角速度的叉乘修正。滚动近似下，每条腿都提供一个机体速度候选。并非每个轮子都可靠，抬腿时尤其如此。

对腿 i，按目标与实测之间的 PD 残差估计髋俯仰、膝和轮的力矩 τh、τk、τw。qk 是实测膝角。以下是计算相对权重的近似，未经过测力台校准。

```text
dᵢ = max(0.009, 0.18 Bᵢ sin(qkᵢ / 2))
Fᵢ = clip(−Bᵢ [τkᵢ − (τhᵢ + τwᵢ)/2] / dᵢ, 0, 140)
估计速度 = Σ Fᵢ vᵢ / max(1, Σ Fᵢ)
```

横移采用该估计量的侧向分量，偏航直接使用陀螺仪。选择指令绝对值更大的主轴，记其目标为 u、估计响应为 v。仅在相位已稳定且侧移与转向绝对值之和大于 0.0178 时施加以下反馈。

```text
e = |u| − sign(u) v
ΔK = clip(0.02 [η e + λ (K₀ − K)], −δ, δ)
K′ = clip(K + ΔK, 0.16, Kmax)
```

|轴|η|λ|δ|Kmax|髋运动幅度系数|
|---|---:|---:|---:|---:|---:|
|横移|7|0.05|0.013|0.46|2.75|
|偏航|2|0.055|0.016|0.44|2.70|

再按 K′ 与名义 K₀ 的偏差校正髋部幅度，按纵向速度误差调轮速均值。代码包含完整的增益缩放、饱和与启动条件。若打滑严重、附着力不足、控制迟滞或载荷分布异常，权重会有偏差。混合轴时只跟一个主轴，局限见 [limitations.md](limitations.md)。

## 复现参数和搜索

可直接使用冻结 JSON 重建 ONNX，无需重新搜索。不覆盖已有不同文件。

```sh
python -B compose.py sealed/v1/parameters.json trial-v1.onnx
python -B adaptive.py sealed/v2/parameters.json trial-v2.onnx
python -B graph_checks.py
```

`graph_checks.py` 检查原始权重、计算图、接口、独立文件、序列化一致性和三种 CPU 图优化设置。每版每种设置 2,048 个固定种子输入，其中 1,024 个大指令、384 个随机历史下的零指令、288 个倾斜输入均与原模型输出逐位相同，352 个低速输入发生改变。这只检验抽查的输入，不能推断整个状态空间完全相同。参考文件见 [V1](diagnostics/v1_graph.json) 和 [V2](diagnostics/v2_graph.json)。

开发过程在水平地面的同一初态反复搜索后按物理表现选定。参数空间和损失在 [select_flat.py](select_flat.py)、[refine.py](refine.py) 内。使用固定随机种子的群体采样，将历史优胜候选的差分与逐步收窄的随机扰动结合。第一阶段粗搜，第二阶段细搜，按各方向最小损失取参数并四舍五入到 8 位。前进、收步及反馈的少量参数经人工式工程取舍确定，未证明全局最优。为便于查看，保存了[搜索日志](search_archive/)及 [V2 开发检查](diagnostics/preflight_v2.json)。

若要重做搜索，请另开一份已挂载 SDK 的干净目录。切勿将第一次的搜索与新结果写到同一目录。重新搜索可能因底层浮点差异走向不同的候选，本次正式比较始终采用已冻结权重。

```sh
python -c "from pathlib import Path; Path('reports').mkdir(exist_ok=True)"
python -B select_flat.py 1,1,6211,24,22,3 1,-1,6212,22,18,3 2,1,6213,24,22,3 2,-1,6214,22,18,3
python -B refine.py 1,1,25,25,2589,3 2,1,25,25,2590,3 1,-1,17,22,2591,3 2,-1,17,22,2592,3
python -B release_test.py
python -B contender.py
python -B calibrate.py 1
python -B calibrate.py 2
python -B sense.py
python -B adapt_trials.py 1
python -B adapt_trials.py 2
python -B adapt_grid.py 1
python -B adapt_grid.py 2
python -B v2.py
```

若只想核对本次参数来源，可以在另一份空白项目里把 `search_archive` 的四份 `trim_*.jsonl` 复制到 `reports` 后执行下面两条。第一条从四个方向的细搜记录和收步常数还原 V1。第二条从冻结 V1 和 [v2.py](v2.py) 中的工程常数还原 V2。

```sh
python -B -c "from contender import policy,P,json; assert policy()==json.loads((P/'sealed/v1/parameters.json').read_bytes())"
python -B -c "from v2 import v2params,P,json; assert v2params()==json.loads((P/'sealed/v2/parameters.json').read_bytes())"
```

历史的 `freeze.py`、`seal2.py` 和 `review.py` 用于说明形成过程。正式统计由 [metrics.py](metrics.py) 与 [reproduce.py](reproduce.py) 统一处理。只运行这套入口，避免将不生效的旧坡面重复计入。
