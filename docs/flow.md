# 第五期 · 怎样给两股液体设计流道？

[离线实验室](../demo/Principia-v0.5.0-lab.html) · [口播和样片](episode-05.md) · [平行初值](../experiments/flow_parallel.json) · [汇合初值](../experiments/flow_joined.json)

设想在一块微流控芯片上布置两进两出的流道。两路流体相同，允许汇合。给定入口和出口的速度分布，要求泵持续输送相同的流量。每组方案占用的流道面积相同。想知道走直线能省多少功，先要问通道有多宽。

## 一条可以手算的直管

取两块静止平板，间距 $H$，沿流向长 $L$。用面外跨度 $b$ 将单位跨度流量换成体积流量 $Q$。忽略面外端壁。牛顿流体的动力黏度为 $\mu$，截面平均速度 $U=Q/(bH)$。对于充分发展的低速平行流，$\mu u''(y)=dp/dx$。在两壁用无滑移条件积分得

$$
u(y)=6U\frac{y}{H}\left(1-\frac{y}{H}\right),\qquad
\Delta p=\frac{12\mu U L}{H^2},\qquad
P=Q\Delta p=\frac{12\mu LQ^2}{bH^3}.
$$

在这个理想直段里，把两条宽度 $h$、各送 $Q/2$ 的平行缝合成一条宽度 $2h$、输送 $Q$ 的宽缝，同样长度的功率降到原来的 **1/4**。实际布局还要为汇合、转弯和分流付出代价。宽直段越长，越有机会抵消这些损失。这个手算比例只解释趋势，整块芯片需要重新求解。

[直管基准](../experiments/poiseuille.json)取 $L=2$ mm，$H=b=1$ mm，$Q=1$ μL/s，$\mu=0.1$ Pa·s。解析压降为 2.4 Pa，水力功率为 2.4 nW。两端给定抛物线剖面，用每个边界面的精确平均值施加速度。

| 网格 | 中截面速度相对误差 | 压降估计值 | 功率相对误差 |
| --- | ---: | ---: | ---: |
| 12 × 6 | 2.361% | 2.25254 Pa | 5.191% |
| 24 × 12 | 0.634% | 2.35571 Pa | 1.361% |
| 48 × 24 | 0.161% | 2.38703 Pa | 0.345% |
| 96 × 48 | 0.041% | 2.39627 Pa | 0.087% |

压降列使用首末单元列的平均压力差再乘 $n_x/(n_x-1)$，补偿半格偏移。功率从全场耗散单独积分。两种算法可以互相检查。[校验程序](../principia/validation/flow.py)和[计算结果](../reference/verification.json)记录了每级误差。

## 两层变分问题

**第一层，给定布局，求速度和压力。** 以 $H$、$U$、$p_0=\mu U/H$ 为长度、速度和压力尺度。以下量无量纲。忽略惯性和体力，在给定边界速度 $g$、处处满足体积守恒的速度场里求最小耗散

$$
\min_{\mathbf v}\ \frac12 D(\mathbf v,\rho)
=\frac12\int_\Omega\left(|\nabla\mathbf v|^2+\alpha(\rho)|\mathbf v|^2\right)\,d\Omega,
\qquad \nabla\cdot\mathbf v=0,\quad \mathbf v|_{\partial\Omega}=g .
$$

压力是不可压缩条件的拉格朗日乘子。加入 $-\int p\,\nabla\cdot\mathbf v$ 后，取边界为零的速度扰动，分部积分得

$$
-\nabla^2\mathbf v+\alpha(\rho)\mathbf v+\nabla p=0,\qquad \nabla\cdot\mathbf v=0 .
$$

取一半便于求导。报告水力功率时使用完整的 $P=p_0 Q D$，等效压降为 $P/Q$。当流量用 μL/s、压降用 Pa 时，两者乘积的单位恰好为 nW。多端口的等效压降由边界做功定义，压力场最大值减最小值另存。固定布局下，流量翻倍，线性方程给出的速度和压差翻倍，所需水力功率变成四倍。

**第二层，改变布局，降低第一层求出的耗散。** 设计变量 $x$ 每格一个。圆锥权重按行归一化得到滤波矩阵 $F$，流体占比为 $\rho=Fx$。取 $R=25000, q=0.1$，

$$
\alpha(\rho)=Rq\frac{1-\rho}{q+\rho},\qquad
\min_x D(\mathbf v(x),Fx),\qquad
\frac{1}{N}\sum_{j=1}^N\rho_j\leq\frac13.
$$

流体占比等于 1 时阻力为零，接近 0 时阻力很大。中间值代表带阻力的连续介质。因而“面积相同”在优化中指滤波后占比的积分相同。在同样几何尺寸下，两组的最终平均值都与 1/3 相差小于 $10^{-8}$。

## 离散化和梯度

[流动求解器](../principia/physics/flow.py)用 MAC 交错网格。压力在单元中心，水平速度在竖直面上，竖向速度在水平面上。边界切向速度为零，最近速度节点到壁面的距离为半格。$B$ 计算每格四面的净体积通量。$W$ 把每格的阻力按一半单元面积分配到四个面，两个分量各合计一份单元面积。令

$$
A=L_{\rm visc}+\operatorname{diag}(W\alpha),\qquad D=\mathbf v^T A\mathbf v.
$$

下标 $f$ 是未知速度，$b$ 是已知边界速度。分块后求解

$$
\begin{bmatrix}A_{ff}&-B_f^T\\-B_f&0\end{bmatrix}
\begin{bmatrix}\mathbf v_f\\p\end{bmatrix}=
\begin{bmatrix}-A_{fb}g\\ B_b g\end{bmatrix}.
$$

总流量相容时，连续性方程有一行冗余。代码删除最后一行并固定最后一个压力，按网格高度缩放约束改善条件数，求解后恢复压力尺度并减去均值。每次求解检查自由度动量残差、逐格质量守恒、各截面总流量和边界做功。残差过大时程序中止。

对 $D$ 求全导数。速度变化项 $2\,\delta\mathbf v^T A\mathbf v$ 在给定边界速度的条件下为零，因为 $\delta\mathbf v_b=0$ 且 $B\,\delta\mathbf v=0$。只留下显式阻力项

$$
\nabla_xD=F^T\left[\alpha'(\rho)\odot W^T(\mathbf v\odot\mathbf v)\right],\qquad
\alpha'(\rho)=-\frac{Rq(1+q)}{(q+\rho)^2}.
$$

- [手推梯度](../principia/differentiation/flow.py)只需一次流场求解。上式包含边界面上的耗散。改变边界条件或目标后需要重新推导。
- [稠密 JAX 与稀疏 JAX](../principia/backends/jax_flow.py)共用离散算子。前者直接对稠密线性求解求导，限 1200 个未知量。后者设残差为 $r(z,x)=0$，用 SciPy 解原方程和转置方程 $r_z^T\lambda=\nabla_zD$，再由 JAX 对固定状态和伴随量的 $D-\lambda^Tr$ 求偏导。
- 在 8 × 12 错位端口算例上，手推梯度对中心差分、稠密 JAX、稀疏 JAX 的相对二范数误差依次约为 $6.96\times10^{-10}$、$1.99\times10^{-14}$、$8.15\times10^{-16}$。在 48 × 24 长通道汇合初值上，[手推与稀疏 JAX](../reference/comparison-flow.json)均更新 91 次，最终设计变量的最大绝对差约 $1.96\times10^{-11}$。

## 同样预算的两种起点

[实验程序](../principia/flow.py)把端口放在两侧高度的 1/6 到 1/3 和 2/3 到 5/6，每个端口输送总流量的一半。初始方案 A 为两条直线带，B 在中间相遇。初始对比度和偏置按过滤后的面积调整，不固定流道位置或连通关系。每次以 MMA 更新，单步不超过 0.12，设计变量最大变化小于 0.006 时停止，最多 400 次。三档网格把滤波半径都保持在约 0.05833 mm。

下表统一采用 $100(1-P_B/P_A)$，正值代表汇合方案更省功。每格左侧是[重新优化的连续设计](../reference/channels.csv)，右侧是[固定二值几何的复算](../reference/channels-binary.csv)。列标题是优化网格的高度格数。

| 长度 | 24 格 / 复算 48 格 | 36 格 / 复算 72 格 | 48 格 / 复算 96 格 |
| --- | ---: | ---: | ---: |
| 1.083 mm | −12.16% / −35.01% | −2.48% / −18.97% | +2.47% / −13.17% |
| 1.500 mm | +17.58% / +6.92% | +23.48% / +13.86% | +25.96% / +20.30% |
| 2.000 mm | +32.18% / +27.70% | +38.46% / +35.61% | +39.81% / +38.39% |

[复算程序](../tools/flow_recheck.py)按流体占比从大到小稳定排序，恰好打开三分之一的格子，检查端口是否畅通。每格拆成 2 × 2，保持布局不变，将阻力上限提高至 $10^6$，重新求解速度和压力。这里同时改变几何表示、求解网格和阻力，无法把差异单独归因于某一项。

以 2 mm 的 96 × 48 连续设计为例，A 的 204.89 nW 包含 122.78 nW 黏性耗散和 82.10 nW 阻力耗散，B 的 123.33 nW 包含 89.83 和 33.49 nW。阻力项占比可观，值得做上述复算。长通道在六次比较中方向一致，短通道没有同样的稳定性。停止阈值只说明更新变小，无法证明全局最优或网格收敛。

## 配置与输出

先按[项目说明](../README.md)安装。在项目根目录执行

```bash
python -m principia run experiments/poiseuille.json --out out/straight
python -m principia run experiments/flow_joined.json --optimizer oc --out out/oc
python -m principia channels --mesh --out out/channels
python -m tools.flow_recheck --root out/channels
python -m pip install ".[ad]"
python -m principia verify --jax
python -m tools.compare --config experiments/flow_joined.json --engine jax-sparse --out out/flow-compare
```

前四条只需基础依赖。后面三条用于安装和检验可选的自动微分引擎。

| 配置项 | 用法 |
| --- | --- |
| `kind` | `flow` 按全流体域求解，`flow_topology` 增加下方设计与优化设置 |
| `model.nx, ny` | 水平和竖向格数，局部端口要求 ny 至少为 12 |
| `model.width_mm, height_mm, span_mm` | 沿流向长度、平面高度、面外等效跨度，单位 mm |
| `model.viscosity_pa_s, flow_ul_s` | 动力黏度 Pa·s 和总流量 μL/s |
| `model.ports` | `full` 整边，`double` 对称双口，`offset` 左下进右上出 |
| `model.resistance, interpolation` | 无量纲阻力上限 R 与插值参数 q |
| `design.radius, start` | 半径以较短网格边为单位。默认 `uniform`，双口另可选 `parallel`、`joined` |
| `optimization` | `fraction` 限制流体占比，`optimizer` 选 mma 或 oc，`gradient` 选 analytical、jax 或 jax-sparse |

每组的 `summary.json` 含功率分解、等效压降和残差，`config.json` 包含实际参数。`flow.csv` 按从下往上逐行保存单元中心坐标、流体占比、速度和相对压力。`sections.csv` 给出沿长度各截面的总流量。`flow.npz` 有单元中心的 u、v、pressure、rho，还有交错面的 u_face、v_face 和截面 flux_ul_s。速度单位 m/s，压力单位 Pa。优化另存 `iterations.csv` 与 `iterations.npz`，包含目标历史、物理占比历史以及初末设计变量。

离线页面和视频的[流线](../principia/visualization/streams.py)由面通量累积得到等流函数线。白点用局部水平速度估计行进时间，并慢放便于观察。这里展示的是稳态场，算法要求所选流线在每列恰好正向穿过一次。

**使用边界**　该模型适用于忽略惯性的二维稳态牛顿流。有限阻力区域仍可能渗流。若两种液体必须隔离、存在明显三维壁面摩擦或惯性效应，应修改模型和约束。未建模混合效率、泵效率、入口管路和制造公差。真正加工前还需用重建几何做独立流动校核和实测。

## 进一步阅读

- Borrvall 与 Petersson，[Topology optimization of fluids in Stokes flow](https://doi.org/10.1002/fld.426)，2003。了解 Stokes 流体拓扑优化与阻力插值的背景。
- NETL MFiX，[平行板流动验证](https://mfix.netl.doe.gov/doc/vvuq-manual/main/html/fluid/fld-01.html)。对照直管解析速度和压降。
- [TOFLUX](https://doi.org/10.1007/s00158-026-04252-7) 为可微多物理场优化的研究参考。本实验独立实现 MAC 离散、灵敏度和求解流程。
