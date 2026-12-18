# Principia · 变分力学实验室

**同样一块料，铺薄一点好，还是把它留在受力最关键的位置好？**

v0.1.0 用二维有限元比较两种设计。把一块 4 mm 的 L 形支架均匀减薄到 1 mm，或者在原厚度内重新分配 25% 的材料。顶端夹紧，右端向下受 20 N 的面内力。两套方案的材料体积、外轮廓范围、支承条件和总载荷一致。

本次模拟中，薄板受力位置的加权挠度为 **0.03370 mm**，优化设计为 **0.03097 mm**，下降约 **8.12%**。换成短悬臂梁，同样的优化设置得到的挠度却比均匀薄板大约 **0.20%**。这点差距很小，结论只适用于当前网格与模型。

- 直接体验请打开发行包内的 [离线实验室](demo/Principia-v0.1.0-lab.html)。用浏览器回放 6 组优化，切换网格与载荷，对照 50 个设计变量的梯度。支持导出 PNG、CSV。拓扑页的“竖屏对比图”按钮会生成 1080 × 1920 的最终结果图。[六张成图](demo/cards) 可直接用于剪辑。
- 动手复现可从下方命令开始。HTML 内嵌此次求解结果，调整梁载荷时按线性关系缩放数据。改材料、几何或求解设置需运行 Python。
- [原理与代码](docs/theory.md) 从势能、单元矩阵讲到柔度导数和等体积约束。[首期演示提纲](docs/episode-01.md) 说明如何把同一组结果讲给普通观众。

## 安装和运行

推荐 Python 3.12，基础包只依赖 NumPy 和 SciPy。进入解压后含有 `pyproject.toml` 的项目目录。在 Linux 或 macOS 终端运行

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m principia verify
python -m principia run experiments/cantilever.json
python -m principia run experiments/bracket.json
```

在 Windows PowerShell 中可直接使用虚拟环境的解释器

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe -m principia verify
.\.venv\Scripts\python.exe -m principia run experiments/bracket.json
```

下文的 `python` 均指该环境的解释器。首次安装可能需要网络获取依赖。安装完成后，求解与回放均可离线进行。

### 最小试验与完整回放

```bash
python -m principia run experiments/short_beam.json --out out/short
python -m principia demo --out out/demo
python -m unittest discover -s tests -v
```

`demo` 会计算六组拓扑、四组梁网格、纯弯曲与导数验证，生成 `out/demo/principia-lab.html`。不需要运行 Web 服务。未安装 JAX 时仅跳过对应测试，页面也会标明该项未启用。迭代耗时受网格和数值库线程设置影响。批量运行可将 `OPENBLAS_NUM_THREADS` 和 `OMP_NUM_THREADS` 设为 1。

### 同一算例，两个求导引擎

```bash
python -m pip install ".[ad]"
python -m principia verify --jax
python -m tools.compare
python -m principia demo --jax --out out/demo-ad
```

`tools.compare` 在项目根目录运行，按顺序对 `experiments/compare.json` 使用手推导数和 JAX 导数，输出 `out/comparison/comparison.json` 和两套完整记录。也可以单独指定

```bash
python -m principia run experiments/compare.json --gradient analytical --out out/hand
python -m principia run experiments/compare.json --gradient jax --out out/ad
```

- **解析路线** 使用 SciPy 稀疏求解和手写柔度导数，承担全部大网格算例。
- **JAX 路线** 用双精度稠密矩阵单独组装、求解并对目标求导。梯度直接驱动 OC 更新。另做一次稀疏求解来核对柔度并记录残差。限总自由度不超过 1200。
- **中心差分** 只用于小规模验证。每个变量需两次求解。`demo --jax` 只给验算环节开启 JAX，六个大算例仍走稀疏路线。

两条路线共享网格、单元刚度和滤波权重。求导一致性、力学平衡和解析解收敛分别检测不同种类的错误。

## 本次实算结果

下表各列柔度均为 N·mm，越小意味着相同外力下受力点沿力方向的加权位移越小。变化率采用 (优化值 / 等体积薄板值 − 1) × 100%。负值表示优化方案柔度更低。

| 设计域 | 用料 | 均厚薄板 | 优化后 | 相对薄板 | 迭代次数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| L 形支架 | 25% | 0.674077 | 0.619331 | −8.12% | 136 |
| L 形支架 | 40% | 0.421298 | 0.333495 | −20.84% | 344 |
| L 形支架 | 55% | 0.306398 | 0.243592 | −20.50% | 159 |
| 短悬臂梁 | 25% | 0.223275 | 0.223725 | +0.20% | 178 |
| 短悬臂梁 | 40% | 0.139547 | 0.122303 | −12.36% | 219 |
| 短悬臂梁 | 55% | 0.101489 | 0.088513 | −12.79% | 153 |

所有算例均在相邻两步设计变量最大绝对变化小于 0.01 时停止，上限 700 步。达到阈值不保证全局最优。不同 BLAS、稀疏求解器和设备可能造成小幅数值差异。

**为什么显示三个基准？** 以 25% 的 L 形支架为例，均匀低密度初始方案的柔度为 10.784547，优化后相对它下降约 94.26%。该初值使用三次方惩罚，刚度只有实心件的约 1/64。真正的同体积均厚板的面内刚度约为实心件的 1/4。因而对外介绍应优先采用与薄板比较的 8.12%。全厚实心件柔度 0.168519，用料则是四倍。

### 验证记录

| 检验 | 结果 | 程序判定 |
| --- | --- | --- |
| 细长悬臂梁，160 × 16 | 二维加权挠度 0.286838 mm，梁理论 0.285714 mm | 与梁理论偏差 +0.393%，小于 1.5% |
| 二维纯弯曲，64 × 16 | 节点位移相对二范数误差 0.195% | 四级网格逐级降低，末级小于 0.5% |
| 10 × 5 设计场，中心差分对解析 | 梯度相对误差 1.44 × 10⁻⁸ | 小于 10⁻⁶ |
| 同一设计场，JAX 对解析 | 梯度相对误差 1.16 × 10⁻¹³ | 梯度和目标值相对误差均小于 10⁻⁸ |
| 12 × 6 优化过程对照 | 均为 51 次迭代，最终柔度约 0.330436 N·mm | 含初值的 52 个状态中，柔度最大相对差约 1.61 × 10⁻¹² |

附带 [数值检验](reference/verification.json)、[双引擎对照](reference/comparison.json)、[六组数据](reference/results.csv) 和 [测试日志](reference/tests.txt)。验算还检查静力平衡、力矩、自由度残差和能量关系。测试环境为 Linux CPU、Python 3.12.16、NumPy 2.3.5、SciPy 1.17.0、JAX 0.10.2。

## 用自己的参数重复实验

复制一个 `experiments/` 中的 JSON，修改参数，再执行 `python -m principia run 文件名.json --out out/新目录`。每次实验使用独立目录，避免同名输出被覆盖。单位为 mm、N、MPa。

| 字段 | 含义 |
| --- | --- |
| `kind` | `static` 做实心件静力分析，`topology` 做材料分配 |
| `model.shape` | `beam` 固定左边，`bracket` 固定顶边。L 形保留下侧及左侧各约 40% 的区域 |
| `model.width, height, thickness` | 外接矩形长、高与面外厚度 |
| `model.nx, ny` | 两方向单元数。L 形建议使用 5 的倍数，以保持几何比例 |
| `model.young, nu` | 杨氏模量、泊松比 |
| `model.loading, load` | `edge` 作用在整个有效右边，`patch` 作用在中部相邻三个节点，`load` 是向下总力的正值 |
| `design.radius, power, floor` | 滤波半径以较短单元边长为单位，另有 SIMP 指数与最小模量比 |
| `optimization.fraction` | 有效设计域中的体积分数，范围为 (0.001, 1) |
| `optimization.iterations, tolerance, move` | 更新次数上限、最大变量变化停止阈值、单步变化上限 |
| `optimization.gradient` | `analytical` 或 `jax`，可用命令行覆盖 |

每次运行保存补齐默认值的 `config.json`、`summary.json`、节点表 `nodes.csv`、单元表 `elements.csv`、数组 `fields.npz`。拓扑实验另存 `iterations.csv` 与 `iterations.npz`，包括第 0 步、各步物理密度、有效区域掩码及最终设计变量。用 `np.load` 可直接读取。单元从左下角起按行向上排列，节点自由度顺序为 x、y，数组索引从 0 开始。回放图仅使用 8 位密度，历史密度数组为 float32，最终场和求解均为 float64。

## 开发边界

Principia 是独立编写的结构力学原型，采用公开的力学、密度法与自动微分方法。TOFLUX 论文提供了可微优化的研究参考。本版没有集成其源码、流体求解或流固耦合。项目与经济学实验 ModelLab 相互独立。

当前适用范围是小变形、面内加载、各向同性线弹性、平面应力、规则矩形 Q4 网格与单载荷工况。没有考虑屈服、疲劳、失稳、连接细节或可制造性。灰度密度图仍需工程重建与复核，不能据此给出零件的极限载荷或直接用于生产。

本项目尚未指定开源许可证。
