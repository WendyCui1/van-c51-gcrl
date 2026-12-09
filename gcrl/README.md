# AntMaze Giant 多目标离线实验

只使用 OGBench 的 `antmaze-giant-navigate-v0`。每种方法、每个种子训练一个覆盖五个目标的策略，使用同一份完整的离线训练数据。100k、200k、400k 指梯度更新次数。每个检查点按五个官方目标各评估 50 局，两种方法使用配对的环境种子和官方成功判据。评估轨迹仅用于计分。

| 设置 | C51 + TD(n) | TRL |
| --- | --- | --- |
| 价值更新 | 单 critic，51 原子类别投影与 `n` 步 TD，交叉熵损失 | 原版传递 Bellman 更新与 expectile BCE，expectile 0.7 |
| 动作选择 | 在原始连续动作空间内数值最大化 critic 的期望回报 | 原版 RPG / DDPG+BC，BC 系数 0.7 |
| 网络 | 单个 ReLU MLP（4×512），每 1,000 次更新硬同步目标网络 | 采用 [TRL 公开 AntMaze Large 配置](https://github.com/aoberai/trl/blob/adfec6f2493146bca268f08feaf571765534cc03/hyperparameters.sh#L11)的 3×512 |
| 状态与目标 | 两者均使用 OGBench 原始完整状态和目标观测 | 同左 |
| 采样与预算 | 两者均用 TRL 的目标重标记和同轨迹采样，batch 1024，`gamma=0.999` | 同左 |

C51 组唯一拟合的模型是回报分布 critic，默认 `n=8` 沿用 VAN-Flow 在该任务上的步长。AntMaze 是 8 维连续动作环境，bootstrap 和评估都用交叉熵法（CEM）近似求 `argmax_a E[Z(s,a,g)]`。每次搜索 3 轮，每轮评估 32 个动作，取前 8 个更新提议分布。CEM 只搜索当前动作，没有需要训练的参数。该组去掉了 flow actor、行为克隆、双 critic、方差厌恶和动作分块。

目标条件回报使用一次性到达奖励，轨迹中的重标记目标距当前 `k` 步时，其折扣回报为 `γ^k`。C51 支撑集为 `[0, 1]`，以覆盖这个回报范围。在备份窗内命中时停止 bootstrap，日志边界截短备份窗，且不会读取下一条轨迹。两种方法都用 OGBench 的 `valids` 识别轨迹末尾的观测，保留末条有效转移。TRL 使用官方 AntMaze Large 的 RPG 配方适配 Giant 的标准完整观测，关闭 oracle 蒸馏并统一折扣。两者的更新数和 batch 相同，策略提取和网络沿各自方法配置，因此这是方法比较。

上游版本为 [VAN-Flow 096c3bc](https://github.com/9hyeon1225/van/tree/096c3bca3d65359737efe4b9af4ba8db980ddf46) 与 [TRL adfec6f](https://github.com/aoberai/trl/tree/adfec6f2493146bca268f08feaf571765534cc03)。TRL 所用的 agent、网络和采样器带原始许可证收录于 `gcrl/vendor/trl/`。唯一的导入适配是让 TRL agent 使用同目录网络，Flax 训练工具复用 VAN-Flow。

## 依赖和数据

建议使用 Linux、Python 3.11、CUDA 12。仓库已有 `requirements.txt` 属于上游 VAN-Flow。这个实验使用下面的依赖。

```bash
python -m pip install -r requirements-gcrl.txt 'jax[cuda12]==0.6.0'
```

如果内网没有 PyPI，可在同平台联网机器用 `pip download -d wheels -r requirements-gcrl.txt 'jax[cuda12]==0.6.0'`，拷入内网后安装。

```bash
python -m pip install --no-index --find-links wheels -r requirements-gcrl.txt 'jax[cuda12]==0.6.0'
```

可用上一轮 OGBench AntMaze Giant 的缓存，目录需同时包含下面两个文件。

```text
data/antmaze-giant-navigate-v0.npz
data/antmaze-giant-navigate-v0-val.npz
```

联网准备命令如下。

```bash
python -c 'from ogbench.utils import download_datasets; download_datasets(["antmaze-giant-navigate-v0"], "data")'
```

## 正式运行

下面的命令可在两张 GPU 上并行跑种子 0。如只有一张 GPU，依次执行两条 Python 命令即可。使用其他种子时，让两种方法使用相同的种子编号。

```bash
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda python -m gcrl.train --algorithm c51 --seed 0 --dataset-dir data &
c51_pid=$!
CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cuda python -m gcrl.train --algorithm trl --seed 0 --dataset-dir data &
trl_pid=$!
wait "$c51_pid" && wait "$trl_pid" && python -m gcrl.summarize runs/c51-only
```

每个运行保存 `config.json`、三个模型 checkpoint、五个分目标和整体成功率的 `eval.csv`。汇总文件是 `runs/c51-only/comparison.csv`。同一路径已有运行时，程序会报错以保护结果。另起一轮可用 `--out`。调整 TD 步长可加 `--n-step`，请另存目录。上一版含 flow actor 的 C51 结果需要用新版重跑。

## 冒烟验证

```bash
python -m unittest discover -s tests
JAX_PLATFORMS=cpu python -m gcrl.train --algorithm c51 --dataset-dir data --smoke
JAX_PLATFORMS=cpu python -m gcrl.train --algorithm trl --dataset-dir data --smoke
```

冒烟模式各做两次小批量更新，走过五个目标并把单回合截在 8 步，结果写入 `runs/smoke-c51-only`。正式对比使用完整回合。
