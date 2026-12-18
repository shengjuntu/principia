# Principia · 变分力学实验室

**v0.5.0　两条直路，为什么会输给一条弯路？**

一块微流控芯片上，左边两个入口，右边两个出口。每秒要送过 1 微升液体，流道只能占平面面积的三分之一。A 各走各的直线，B 先汇合、再分开。哪一种需要的泵功更低？

[24 秒竖屏演示](demo/principia-channels.mp4) · [离线实验室](demo/Principia-v0.5.0-lab.html) · [第五期口播与分镜](docs/episode-05.md) · [最小耗散原理与代码](docs/flow.md) · [18 组优化](reference/channels.csv) · [二值复算](reference/channels-binary.csv)

<p align="center">
  <img src="demo/cards/principia-channels-long-48-1.png" width="38%" alt="2 毫米长通道，汇合方案所需泵功低 39.8%">
  <img src="demo/cards/principia-channels-short-48-1.png" width="38%" alt="1.08 毫米短通道，细网格下汇合方案所需泵功低 2.5%，粗网格结果相反">
</p>

| 通道长度 | 细网格 | A 平行直通 | B 中间汇合 | B 相对 A 节省的泵功，按网格从粗到细 |
| --- | --- | ---: | ---: | ---: |
| 1.083 mm | 52 × 48 | 112.22 nW | 109.44 nW | −12.2% → −2.5% → +2.5% |
| 1.500 mm | 72 × 48 | 154.34 nW | 114.27 nW | +17.6% → +23.5% → +26.0% |
| 2.000 mm | 96 × 48 | 204.89 nW | 123.33 nW | +32.2% → +38.5% → +39.8% |

同一行的两组设计使用相同流量、端口和流道面积预算。表中功率取最细网格。**长通道里，中段加宽的收益超过了绕行的代价。短通道里，连排名都随网格变化。** 再把连续的流体占比改成等面积的开、闭两档，加密网格并提高阻力后复算，短通道三次都由 A 胜出。两组初始布局各自优化，结果只代表本次二维低速仿真的水力功率。

下载 HTML 后用浏览器打开“双流道”，选择“短”，依次点三行网格。切换速度、压力和布局，拖动流量滑块，观察为什么流量翻倍时泵功变成四倍。页面内嵌 Python 的求解结果，按线性 Stokes 方程缩放，不需要联网。

### 复现第五期

按下面“安装和运行”准备环境，在项目根目录执行

```bash
python -m principia run experiments/poiseuille.json --out out/straight
python -m principia run experiments/flow_parallel.json --out out/parallel
python -m principia run experiments/flow_joined.json --out out/joined
python -m principia channels --mesh --out out/channels
python -m tools.flow_recheck --root out/channels
```

去掉 `--mesh` 可先算粗网格的六组设计。最后一步需要三个网格的全部结果。切换求导引擎见下方命令及[流动验证记录](reference/comparison-flow.json)。

## 第四期实验

**力一直向下，加热能让板往上抬吗？**

一块实心板左端夹紧，右端挂着 20 N 的载荷。上下各装一片加热器，总功率固定为 12 W。把功率从上边挪到下边，右端的加载区从低于原位 6.397 μm 变成高于原位 0.901 μm。还能只调功率分配，让它回到原来的高度。

[离线实验室](demo/Principia-v0.5.0-lab.html) · [24 秒竖屏演示](demo/principia-drift.mp4) · [第四期脚本](docs/episode-04.md) · [变分推导与代码](docs/expansion.md) · [实验配置](experiments/drift.json)

<p align="center">
  <img src="demo/cards/principia-drift-12W.png" width="38%" alt="相同向下载荷、相同加热功率，仅改变热源位置，加载区从下沉变为上移">
</p>

| 加热分配 | 上方功率 | 下方功率 | 竖向位移 | 水平位移 |
| --- | ---: | ---: | ---: | ---: |
| 关闭加热 | 0 W | 0 W | −2.748 μm | 0.00 μm |
| 全在上方 | 12 W | 0 W | −6.397 μm | +41.58 μm |
| 平分 | 6 W | 6 W | −2.748 μm | +41.58 μm |
| 全在下方 | 0 W | 12 W | +0.901 μm | +41.58 μm |
| 竖向归零 | 约 1.48 W | 约 10.52 W | 约 0 μm | +41.58 μm |

相对 25°C 下未加载的初始位置，向上和向右为正，取右边中间 10 mm 加载区的加权平均值。板长 120 mm、高 60 mm、厚 4 mm，左端恒温 25°C，网格 96 × 48。上下两处加热区各覆盖右端边界的 10 mm。在这个对称算例里，水平位移取决于总功率。**高度回来了，水平方向仍偏了 41.58 μm。**

下载 HTML 后在浏览器打开，进入“热漂移”，点击“扫描”或拖动“下方占比”。选“自动调节至零”，再把总功率降到 6 W，就能看到调节能力的边界。约 9.04 W 是当前模型实现竖向归零所需的最低功率。[四组网格复算](reference/drift-mesh.csv)给出的最低功率为 8.94–9.04 W。

这次也复查了[第三期 75% 导热权重的支架](experiments/joint_expanded.json)。它使用 40% 的材料，热源在右端中间，总功率为 6 W。对原布局计入热膨胀后，加载区仍下沉约 8.01 μm，同时向右移动约 70.14 μm。[复算数据](reference/joint-expanded.json)只用于评估已有设计，优化目标沿用第三期。

### 复现第四期

基础依赖和环境安装见下方“安装和运行”。在项目根目录执行

```bash
python -m principia run experiments/drift.json --out out/drift-one
python -m principia drift --out out/drift
python -m principia run experiments/joint_expanded.json --out out/joint-expanded
python -m principia verify
```

第一条命令自动求解分配比例。把配置中的 `actuation.lower_fraction` 从 `null` 改成 0、0.5 或 1，就可以直接指定下方加热器的功率占比。目录包含温度、热流、位移、反力、应力、基准响应和逐百分比扫描结果。视频可用[独立导出脚本](tools/drift_video.py)复现，详见[第四期](docs/episode-04.md)。

## 第三期实验

**给发热模块做支架，哪种形状既能导热又不容易弯？**

右端托住一个发热模块，左端夹紧在恒温底座上。用料限制在整块实心板的 40%。假设希望热源均温低于 80°C、加载处位移小于 10 μm，你会选哪一块？先看两端的方案，再试着在中间找答案。

<p align="center">
  <img src="demo/cards/principia-heat-mma-100-6W.png" width="38%" alt="只考虑导热时，热源降温 26.93°C，受力位移增至 6.35 倍">
  <img src="demo/cards/principia-heat-mma-75-6W.png" width="38%" alt="给导热 75% 权重时，热源降温 21.32°C，受力位移增至 1.18 倍">
</p>

| 导热目标权重 | 热源均温 | 加载区沿力方向位移 | 满足上述两个示例指标 |
| ---: | ---: | ---: | :---: |
| 0% | 95.16°C | 6.776 μm | 否 |
| 25% | 87.53°C | 6.822 μm | 否 |
| 50% | 84.66°C | 7.026 μm | 否 |
| **75%** | **73.84°C** | **8.013 μm** | **是** |
| 100% | 68.23°C | 43.017 μm | 否 |

表中采用 MMA、48 × 24 个矩形单元，板长 120 mm、高 60 mm、厚 4 mm，左端 25°C，右端中间 10 mm 同时输入 6 W 热量并向下受力 20 N。80°C 和 10 μm 是教学用的筛选条件，优化器只约束材料用量。权重分配给归一化的两个目标。这里模拟热量沿板传向冷端，忽略空气冷却、热膨胀和材料失效。

**[下载离线实验室](demo/Principia-v0.5.0-lab.html)**，将 HTML 保存到本地，用浏览器打开。进入“导热板”，切换“材料分布”和“热流方向”，按 0% → 100% → 75% 比较形状，再换 OC 优化器。可以调节功率、导出 CSV 和 1080 × 1920 竖屏对比图。导热板页面内嵌十组设计，功率改变时按线性方程计算新温升。重新设计请运行 Python。

[第三期口播与分镜](docs/episode-03.md) · [变分原理与算法](docs/thermal.md) · [联合优化配置](experiments/joint_plate.json) · [十组数据](reference/plates.csv) · [网格复算](reference/plate-mesh.csv) · [手推和稀疏 JAX 对照](reference/comparison-plate.json)

## 第二期实验

**力转了九十度，哪个支架变形更小？**

两只 L 形支架，用料相同。A 只针对向下的力设计，B 同时考虑向下与向右两种独立工况。把两只支架分别放到相同的试验条件下，结果会翻转。

| 20 N 试验力 | A · 单工况设计 | B · 双工况设计 | B 相对 A 的位移变化 |
| --- | ---: | ---: | ---: |
| 竖直向下 | 30.97 μm | 42.00 μm | +35.63% |
| 水平向右 | 173.55 μm | 18.38 μm | −89.41% |

数据为 60 × 60 网格、25% 用料、二维线弹性仿真。比较的是加载区沿力方向的加权位移。模型中没有强度或失效判定。

**打开 [离线实验室](demo/Principia-v0.5.0-lab.html)**，下载 HTML 后在浏览器打开。进入“方向实验”，先选“↓ 下”，再选“→ 右”，或点击“扫描”转动载荷箭头。三档用料均可切换，支持 CSV、PNG 和 1080 × 1920 竖屏对比图。页面全部数据内嵌，无需服务器。

[第二期演示脚本](docs/episode-02.md) · [多工况公式与代码](docs/directions.md) · [可复现配置](experiments/bracket_multi.json) · [全部对比图](demo/cards)

<p align="center">
  <img src="demo/cards/principia-directions-25-0.png" width="38%" alt="竖直加载时单工况方案变形更小">
  <img src="demo/cards/principia-directions-25-90.png" width="38%" alt="水平加载时双工况方案变形更小">
</p>

### 换网格，结论会变吗？

保持载荷覆盖宽度 10/3 mm、滤波半径 2.75 mm 及实际支架尺寸不变。每个网格重新做两次独立优化。双工况设计相对单工况设计的变化如下，全部六次运行均达到设定的变化阈值。

| 网格 | 竖直位移 | 水平位移 | A / B 迭代次数 |
| --- | ---: | ---: | ---: |
| 50 × 50 | +32.84% | −90.71% | 80 / 149 |
| 60 × 60 | +35.63% | −89.41% | 136 / 202 |
| 80 × 80 | +35.75% | −90.21% | 692 / 661 |

这三次对照中，位移变化的方向一致，幅度随网格改变。原始数据见 [mesh-study.csv](reference/mesh-study.csv)。角度表保留了同一 60 × 60 网格下 [25%](reference/directions-25.csv)、[40%](reference/directions-40.csv)、[55%](reference/directions-55.csv) 三档用料的逐度比较。

## 第一期实验


**同样一块料，铺薄一点好，还是把它留在受力最关键的位置好？**

第一期用二维有限元比较两种设计。把一块 4 mm 的 L 形支架均匀减薄到 1 mm，或者在原厚度内重新分配 25% 的材料。顶端夹紧，右端向下受 20 N 的面内力。两套方案的材料体积、外轮廓范围、支承条件和总载荷一致。

本次模拟中，薄板受力位置的加权挠度为 **0.03370 mm**，优化设计为 **0.03097 mm**，下降约 **8.12%**。换成短悬臂梁，同样的优化设置得到的挠度却比均匀薄板大约 **0.20%**。这点差距很小，结论只适用于当前网格与模型。

- 直接体验请打开发行包内的 [离线实验室](demo/Principia-v0.5.0-lab.html)。用浏览器回放 6 组优化，切换网格与载荷，对照 50 个设计变量的梯度。支持导出 PNG、CSV。拓扑页的“竖屏对比图”按钮会生成 1080 × 1920 的最终结果图。[预生成图片](demo/cards) 可直接用于剪辑。
- 动手复现可从下方命令开始。HTML 内嵌此次求解结果，调整梁载荷时按线性关系缩放数据。改材料、几何或求解设置需运行 Python。
- [原理与代码](docs/theory.md) 从势能、单元矩阵讲到柔度导数和等体积约束。[首期演示提纲](docs/episode-01.md) 说明如何把同一组结果讲给普通观众。

## 安装和运行

推荐 Python 3.12，基础包只依赖 NumPy 和 SciPy。进入解压后含有 `pyproject.toml` 的项目目录。在 Linux 或 macOS 终端运行

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m principia verify
python -m principia run experiments/joint_plate.json
python -m principia run experiments/cantilever.json
python -m principia run experiments/bracket.json
python -m principia run experiments/bracket_multi.json
```

在 Windows PowerShell 中可直接使用虚拟环境的解释器

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe -m principia verify
.\.venv\Scripts\python.exe -m principia run experiments/joint_plate.json
```

下文的 `python` 均指该环境的解释器。首次安装可能需要网络获取依赖。安装完成后，求解与回放均可离线进行。

### 复现导热板实验

```bash
python -m principia run experiments/heat_slab.json
python -m principia run experiments/heat_sink.json
python -m principia run experiments/joint_plate.json --optimizer mma --out out/mma
python -m principia run experiments/joint_plate.json --optimizer oc --out out/oc
python -m principia plates --out out/plates
python -m tools.plate_study --out out/plate-study
```

前三种配置分别计算完整实心板的温度、纯导热材料布局，以及共用同一密度场的热与结构联合设计。单次联合优化配置默认导热权重 50%。在 `out/plates/mma-75/` 可找到导热板页选中方案的配置和原始数据。最后一条命令固定热源宽度、受力宽度和滤波半径，换三档网格重新优化。

### 最小试验与完整回放

```bash
python -m principia run experiments/short_beam.json --out out/short
python -m principia demo --out out/demo
python -m tools.mesh_study
python -m unittest discover -s tests -v
```

`demo` 会计算十八组双流道设计、四组热漂移网格、十组导热板设计、六组单工况和三组双工况支架与梁拓扑、四组梁网格、纯弯曲与导数验证，生成 `out/demo/principia-lab.html`。不需要运行 Web 服务。未安装 JAX 时仅跳过对应测试，页面也会标明该项未启用。迭代耗时受网格和数值库线程设置影响。批量运行可将 `OPENBLAS_NUM_THREADS` 和 `OMP_NUM_THREADS` 设为 1。

### 同一算例，三种可切换的求导方式

```bash
python -m pip install ".[ad]"
python -m principia verify --jax
python -m tools.compare
python -m tools.compare --config experiments/flow_joined.json --engine jax-sparse --out out/flow-compare
python -m tools.compare --config experiments/joint_plate.json --engine jax-sparse --out out/plate-comparison
python -m tools.compare --config experiments/bracket_multi.json --engine jax-sparse --out out/sparse-comparison
python -m principia demo --jax --out out/demo-ad
```

`tools.compare` 在项目根目录运行，按顺序对 `experiments/compare.json` 使用手推导数和稠密 JAX 导数，输出 `out/comparison/comparison.json` 和两套完整记录。也可以单独指定

```bash
python -m principia run experiments/compare.json --gradient analytical --out out/hand
python -m principia run experiments/compare.json --gradient jax --out out/ad
python -m principia run experiments/bracket_multi.json --gradient jax-sparse --out out/implicit
```

- **解析路线** 使用 SciPy 稀疏求解和手写目标导数，承担全部大网格算例。
- **稠密 JAX** 用双精度稠密矩阵单独组装、求解并对目标求导。梯度直接驱动 OC 或 MMA 更新。另做一次稀疏求解来核对柔度并记录残差。限总自由度不超过 1200。
- **稀疏 JAX** 通过平衡方程做隐式微分，使用 SciPy 的 CPU 稀疏求解器。实测可处理本版 4,850 自由度的多工况支架。正向与伴随方程各做一次分解。
- **中心差分** 只用于小规模验证。每个变量需两次求解。`demo --jax` 只给验算环节开启 JAX，三十七个优化任务仍用解析梯度。

各路线共享网格、单元刚度和滤波权重。求导一致性、力学平衡和解析解收敛分别检测不同种类的错误。

## 单工况实算结果

下表各列柔度均为 N·mm，越小意味着相同外力下受力点沿力方向的加权位移越小。变化率采用 (优化值 / 等体积薄板值 − 1) × 100%。负值表示优化方案柔度更低。

| 设计域 | 用料 | 均厚薄板 | 优化后 | 相对薄板 | 迭代次数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| L 形支架 | 25% | 0.674077 | 0.619331 | −8.12% | 136 |
| L 形支架 | 40% | 0.421298 | 0.333495 | −20.84% | 344 |
| L 形支架 | 55% | 0.306398 | 0.243592 | −20.50% | 159 |
| 短悬臂梁 | 25% | 0.223275 | 0.223725 | +0.20% | 178 |
| 短悬臂梁 | 40% | 0.139547 | 0.122303 | −12.36% | 219 |
| 短悬臂梁 | 55% | 0.101489 | 0.088513 | −12.79% | 153 |

表中六个单工况算例均在相邻两步设计变量最大绝对变化小于 0.01 时停止，上限 700 步。达到阈值不保证全局最优。不同 BLAS、稀疏求解器和设备可能造成小幅数值差异。

**为什么显示三个基准？** 以 25% 的 L 形支架为例，均匀低密度初始方案的柔度为 10.784547，优化后相对它下降约 94.26%。该初值使用三次方惩罚，刚度只有实心件的约 1/64。真正的同体积均厚板的面内刚度约为实心件的 1/4。因而对外介绍应优先采用与薄板比较的 8.12%。全厚实心件柔度 0.168519，用料则是四倍。

### 验证记录

| 检验 | 结果 | 程序判定 |
| --- | --- | --- |
| 直管流动，96 × 48 | 解析 2.4 nW，计算 2.39792 nW | 速度、压降和水力功率误差逐级降低，末级均小于 0.2% |
| 错位端口，8 × 12 | 手推梯度对中心差分相对误差 6.96 × 10⁻¹⁰ | 两种 JAX 路线相对误差均小于 10⁻⁸ |
| 汇合流道，48 × 24 | 手推和稀疏 JAX 均为 91 次更新 | 92 个状态的目标值最大相对差 1.82 × 10⁻¹⁴ |
| 自由均匀升温 30 K | 最大位移误差小于 10⁻¹² mm，最大应力分量小于 10⁻⁸ MPa | 通过 |
| 四边固定均匀升温 30 K | 解析双向压应力 −69 MPa | 最大误差小于 10⁻⁸ MPa |
| 带热膨胀的位移对密度求导 | 手推伴随对中心差分约 7.49 × 10⁻⁹，对稠密 JAX 约 9.75 × 10⁻¹⁴ | 相对误差均通过 |
| 实心板全边加热，20 × 8 | 解析端温 40°C，全部节点温度最大误差 5.38 × 10⁻¹³ K | 温差、功率平衡和能量等检查均通过 |
| 热与结构联合优化，48 × 24 | 解析与稀疏 JAX 均为 89 次更新 | 含初值的 90 个目标值最大相对差 9.03 × 10⁻¹³ |
| 细长悬臂梁，160 × 16 | 二维加权挠度 0.286838 mm，梁理论 0.285714 mm | 与梁理论偏差 +0.393%，小于 1.5% |
| 二维纯弯曲，64 × 16 | 节点位移相对二范数误差 0.195% | 四级网格逐级降低，末级小于 0.5% |
| 10 × 5 设计场，中心差分对解析 | 梯度相对误差 1.44 × 10⁻⁸ | 小于 10⁻⁶ |
| 同一设计场，JAX 对解析 | 梯度相对误差 1.16 × 10⁻¹³ | 梯度和目标值相对误差均小于 10⁻⁸ |
| 12 × 6 优化过程对照 | 均为 51 次迭代，最终柔度约 0.330436 N·mm | 含初值的 52 个状态中，柔度最大相对差约 1.61 × 10⁻¹² |
| 60 × 60 双工况支架 | 稀疏 JAX 和解析引擎均在第 202 次迭代停止 | 203 个状态的目标值最大相对差约 2.80 × 10⁻¹¹ |

附带 [稀疏双工况对照](reference/comparison-sparse.json)、[数值检验](reference/verification.json)、[双引擎对照](reference/comparison.json)、[六组数据](reference/results.csv) 和 [测试日志](reference/tests.txt)。验算还检查静力平衡、力矩、自由度残差和能量关系。测试环境为 Linux CPU、Python 3.12.16、NumPy 2.3.5、SciPy 1.17.0、JAX 0.10.2。

## 用自己的参数重复实验

复制一个 `experiments/` 中的 JSON，修改参数，再执行 `python -m principia run 文件名.json --out out/新目录`。每次实验使用独立目录，避免同名输出被覆盖。几何、力、弹性模量采用 mm、N、MPa，功率用 W，温度用 °C。

| 字段 | 含义 |
| --- | --- |
| `kind` | `static` 做实心件静力分析，`topology` 做结构优化，`heat` 做稳态导热，`heat_topology` 做导热优化，`joint` 做联合设计，`drift` 做双热源热漂移与功率分配，`flow` 求全流体的速度与压力，`flow_topology` 优化流道 |
| 流动专用字段 | 模型尺寸用 mm，黏度用 Pa·s，流量用 μL/s，输出水力功率用 nW。见[字段与数据表](docs/flow.md) |
| `model.shape` | `beam` 固定左边，`bracket` 固定顶边。L 形保留下侧及左侧各约 40% 的区域 |
| `model.width, height, thickness` | 外接矩形长、高与面外厚度 |
| `model.nx, ny` | 两方向单元数。L 形建议使用 5 的倍数，以保持几何比例 |
| `model.young, nu` | 杨氏模量、泊松比 |
| `model.loading, load` | `edge` 作用在整个有效右边，`patch` 默认作用在中部相邻三个节点，`load` 是各工况的总力大小，默认方向竖直向下 |
| `model.patch_width` | 选填，patch 在右边界中点的实际加载宽度，单位 mm。省略时保留原两条单元边的加载区 |
| `loads` | 选填，每项包含角度 `angle_deg` 和正权重 `weight`（默认 1）。角度在 [−180, 180] 内，0° 向下，90° 向右。权重自动归一化 |
| `design.radius, power, floor` | 滤波半径以较短单元边长为单位，另有 SIMP 指数与最小模量比 |
| `optimization.fraction` | 有效设计域中的体积分数，范围为 (0.001, 1) |
| `optimization.iterations, tolerance, move` | 更新次数上限、最大变量变化停止阈值、单步变化上限 |
| `optimization.gradient` | `analytical`、`jax` 或 `jax-sparse`，可用命令行覆盖 |
| `optimization.optimizer` | `oc` 或 `mma`，省略时为 OC。支持 `--optimizer` 覆盖 |
| `thermal.conductivity, power_w, sink_c` | 导热系数 W/(m·K)、热源总功率、恒温冷端温度 |
| `thermal.source_width, penalty, floor` | 热源覆盖宽度 mm，缺省为整条有效右边。另两项为导热插值指数和最小导热系数比 |
| `thermal_weight` | 联合设计的导热权重，范围 [0, 1]，默认 0.5 |
| `expansion_per_k` | 仅用于 joint，选填，开启最终布局的热弹性复算，单位 K⁻¹ |
| `actuation` | 仅用于 drift，包含线膨胀系数、上下加热器相对中点的偏移量、下方功率占比及目标竖向位移，详见[配置表](docs/expansion.md) |

导热实验输出 `temperatures.csv`、`flux.csv`、`thermal.npz` 和配置、摘要。联合设计另存各工况的力学场，详见[导热输出说明](docs/thermal.md)。

结构实验省略 `loads` 时保持竖直向下的单工况。多个工况共享相同的总力大小和加载位置，分别求解后对柔度加权。各工况的节点、单元与场数据分别放在 `case-01/`、`case-02/` 等子目录中。`loads.csv` 列出每个工况的结果，`directions.csv` 列出固定设计在 −90° 至 90° 的 181 个方向上的响应。拓扑实验增加 `case_history.csv` 和 `iterations.npz` 中的 `per_case` 数组。

每次结构实验保存补齐默认值的 `config.json`、`summary.json`、节点表 `nodes.csv`、单元表 `elements.csv`、数组 `fields.npz`。拓扑实验另存 `iterations.csv` 与 `iterations.npz`，包括第 0 步、各步物理密度、有效区域掩码及最终设计变量。用 `np.load` 可直接读取。单元从左下角起按行向上排列，节点自由度顺序为 x、y，数组索引从 0 开始。回放图仅使用 8 位密度，历史密度数组为 float32，最终场和求解均为 float64。

## 开发边界

Principia 是独立编写的结构、导热与低速流动优化原型，采用公开的力学、密度法与自动微分方法。TOFLUX 论文提供了可微优化的研究参考。流动部分独立实现二维 Stokes–Brinkman 交错网格求解，未引入 TOFLUX 源码。流动与传热、结构各自求解，尚未考虑流体惯性、流体携热或流固耦合。热弹性采用单向耦合，稳态温度驱动小变形，忽略热惯性、对流、辐射、温度对材料参数的影响和变形对热场的反馈。项目与经济学实验 ModelLab 相互独立。

结构部分适用范围是小变形、面内加载、各向同性线弹性、平面应力、规则矩形 Q4 网格和固定加载区的单工况或多工况。没有考虑屈服、疲劳、失稳、连接细节或可制造性。灰度密度图仍需工程重建与复核，不能据此给出零件的极限载荷或直接用于生产。

本项目尚未指定开源许可证。
