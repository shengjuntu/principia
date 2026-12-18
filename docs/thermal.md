# 一块板上的两个变分问题

[第三期实验](episode-03.md)里，热源和载荷都在板的右端中间。热通过板传到恒温底座，外力由夹具平衡。能否用同一批材料，既让热源凉一点，又让它少移动一点？

计算分两层。内层给定材料分布，分别求使两个泛函取极小值的温度场和位移场。外层给定用料上限，根据两个场的响应调整材料分布。改变导热权重只影响外层的选择。

## 1　先用一块能手算的板校准单位

板的长度 $L=120$ mm，高度 $b=60$ mm，厚度 $t=4$ mm，导热系数 $k=200$ W/(m·K)。左边恒温 25°C，右侧整个端面均匀输入 $P=6$ W，其他边界绝热。热流沿负 $x$ 方向，温度沿正 $x$ 方向升高。将长度换成米，得到

$$
T(x)=T_c+\frac{P x}{kbt},\qquad
T(L)=25+\frac{6\times0.12}{200\times0.060\times0.004}=40\ ^\circ\mathrm{C}.
$$

热流密度的水平分量为 $-P/(bt)=-25000$ W/m²。对照 [heat_slab.json](../experiments/heat_slab.json) 可以检查方向、厚度和毫米换算。求解器用 mm 组装，将导热系数除以 1000。输出热流密度时将 K/mm 的梯度乘以 1000，再乘以负的导热系数 W/(m·K)。

联合设计把热源宽度缩到 10 mm，热量会沿高度方向扩散，以上一维解析解就不适用了。

## 2　温度场和位移场分别怎样求

令 $\theta=T-T_c$，使冷端的温升为零。将热输入折算为边界单位长度功率 $p$，令其在加热区上的积分为 $P$。稳态导热的泛函为

$$
\Pi_T(\theta)=\frac{t}{2}\int_\Omega k(\rho)\lvert\nabla\theta\rvert^2\,dA
-\int_{\Gamma_h}p\theta\,ds.
$$

任取在冷端为零的小扰动 $v$，一阶变化为零意味着

$$
t\int_\Omega k(\rho)\nabla v\cdot\nabla\theta\,dA
=\int_{\Gamma_h}p v\,ds.
$$

每个四节点矩形单元使用双线性形函数和 $2\times2$ 高斯积分。单元导热矩阵来自形函数梯度的内积。热源区的节点功率通过积分边界上的形函数得到，配置宽度可以小于一个单元边长。组装得到自由节点上的 $K_T\theta=q$。总输入功率、冷端导出功率应相等，且 $q^\mathsf{T}\theta=\theta^\mathsf{T}K_T\theta$。

同一网格上，每个力学节点有两个面内位移自由度。夹持端位移为零。对第 $i$ 种独立载荷，最小化离散总势能

$$
\Pi_i(u_i)=\tfrac12u_i^\mathsf{T}K_Mu_i-f_i^\mathsf{T}u_i
$$

得到 $K_M u_i=f_i$。每个力学工况独立求解，详见[力学推导](theory.md)与[载荷权重](directions.md)。两类方程共用密度场，各自的系数与解独立。模型没有温度引起的应变、热接触阻力、流体流动、对流或辐射。

[导热单元和后处理](../principia/physics/thermal.py) · [力学单元与边界积分](../principia/physics/elasticity.py)

## 3　怎么比较不同单位的响应

热柔度 $C_T=q^\mathsf{T}\theta$ 的单位为 W·K。除以总功率得到按输入功率加权的热源平均温升。它和最高节点温度分别报告。热阻为

$$
\overline T_h = T_c + C_T/P,\qquad R=C_T/P^2 .
$$

结构柔度 $C_M=\sum_i a_i f_i^\mathsf{T}u_i$，力学工况权重 $a_i$ 相加为 1，各工况总力大小均为 $F$。加载区沿力方向的加权位移为 $C_M/F$。毫米数乘以 1000 就是微米数，位移越小表示该加载方式下越刚。

每次实验先在同一边界条件下对全实心板求解，得到参考柔度 $C_M^0,C_T^0$，再把两项化为无量纲比值。导热权重为 $w$ 时，

$$
J(x)=(1-w)\frac{C_M}{C_M^0}+w\frac{C_T}{C_T^0},
\qquad 0\le w\le1 .
$$

即使 $w=0$ 或 $w=1$，联合实验仍计算两个指标，便于比较。75% 是目标函数中的系数，材料预算始终是 40%。这个加权和只能给出一组候选设计，不能保证达到指定温度或位移上限。不同权重的目标函数不同，应直接比较温度和位移。

离线页只对给定设计改变输入功率。导热系数与温度无关，因而热流、温升正比于功率，热柔度正比于功率的平方，热阻保持不变。页面温度按单元四个节点平均着色，用浅色淡化低密度区域。箭头取单元中心热流方向，长度取决于本图内的相对热流大小。

## 4　怎样判断材料应该挪向哪里

每个活动单元对应一个变量 $x_e$，取值范围为 0.001 到 1。行归一化的邻域平均矩阵 $H$ 把它转换为物理相对密度 $\rho=Hx$。两类材料属性各用一套 SIMP 插值

$$
s(\rho)=\epsilon+(1-\epsilon)\rho^p,\qquad
K_e=s(\rho_e)K_e^0 .
$$

默认结构与导热指数均为 3，刚度下限比为 $10^{-6}$，导热系数下限比为 $2\times10^{-4}$，用来保持稀疏系统可解。浅色区域仍有微弱导热能力和刚度。将灰度图直接二值化会改变体积和性能。

对于固定右端项 $b$，由 $Ku=b$ 求导得 $K\,du=-(dK)u$。利用矩阵对称性，柔度变化满足 $d(b^\mathsf{T}u)=-u^\mathsf{T}(dK)u$。热柔度对物理密度的导数为

$$
\frac{\partial C_T}{\partial\rho_e}
=-s'_T(\rho_e)\theta_e^\mathsf{T}K_{T,e}^0\theta_e .
$$

力学项换成各工况的位移和单元刚度，再按工况加权。两项分别除以实心板参考值，加权后乘 $H^\mathsf{T}$ 得到设计变量梯度。解析路线直接计算这一表达式。稠密 JAX 直接通过组装和线性求解求导，适合每个系统不超过 1200 自由度的验证。稀疏 JAX 通过线性方程隐式求导，正向和伴随求解均调用 SciPy CPU 稀疏求解器。

[密度滤波](../principia/optimization/design.py) · [目标和导数](../principia/differentiation/thermal.py) · [稀疏隐式微分](../principia/backends/jax_sparse.py)

## 5　OC 和 MMA 分别做什么

两种优化器都接收同样的目标梯度 $g$。这里的活动单元等体积，故材料约束可精确写成 $d^\mathsf{T}x\le f$，其中 $d=H^\mathsf{T}\mathbf{1}/n$。在边界附近，滤波矩阵列和可能不等于 1，因此应核对物理密度的平均值。

- [OC](../principia/optimization/oc.py) 根据 $x_e\sqrt{-g_e/(\lambda d_e)}$ 更新，裁剪到允许区间，再二分乘子。
- [MMA](../principia/optimization/mma.py) 在这里专用于单一线性体积上限和随材料增加而下降的柔度目标。采用可分离的倒数近似，直接保留线性体积约束。这里未实现多约束、松弛变量或全局收敛保证。

对 MMA，设下渐近线为 $L_e=x_e-D_e$。最近两次更新同向时把距离乘以 1.2，方向反转时乘以 0.7。前两步距离均为 0.45，此后限制在 0.015 至 1.5。负梯度项取 $Q_e=-g_e D_e^2$，使 $Q_e/(z_e-L_e)$ 在当前点的一阶导数等于 $g_e$。体积约束活跃时，一维驻点为

$$
z_e = L_e+\sqrt{\frac{Q_e}{\lambda d_e}} .
$$

再按设计变量边界、单步上限及渐近线距离的 90% 裁剪。对于非负梯度直接选局部下界。若无约束的更新已经满足预算，直接采用。否则对 $\sqrt{\lambda}$ 二分以满足体积上限。每个实验都从均匀密度和独立的渐近线历史开始。

算法参考为 K. Svanberg, [The method of moving asymptotes — a new method for structural optimization](https://doi.org/10.1002/nme.1620240207), 1987。仓库代码为独立实现，针对本实验的约束形式做了简化。

## 6　结果能复现到什么程度

在项目根目录执行以下命令。前两条仅需基础依赖，后两条需要安装可选的 ad 依赖。

    python -m principia plates --out out/plates
    python -m tools.plate_study --out out/plate-study
    python -m principia verify --jax
    python -m tools.compare --config experiments/joint_plate.json --engine jax-sparse --out out/compare-plate

[十个主算例](../reference/plates.csv)的材料预算误差均小于 $10^{-9}$，均在最大设计变量变化小于 0.005 时停止。以 50% 导热权重为例，手推导数和稀疏 JAX 都在 89 次更新后停止，[90 个共同状态](../reference/comparison-plate.json)的目标值最大相对差约 $9.03\times10^{-13}$。另用[小网格逐变量中心差分](../reference/verification.json)核对，热柔度与联合目标的相对梯度误差约为 $9.44\times10^{-10}$ 和 $1.15\times10^{-8}$。

固定实际滤波半径 4.125 mm 及两个 10 mm 边界区，使用 MMA 从头优化，各网格以自己只追求刚度的方案为基准。

| 网格 | 75% 方案降温 | 75% 方案位移增幅 | 100% 方案位移倍数 |
| --- | ---: | ---: | ---: |
| 32 × 16 | 21.13°C | 25.61% | 5.50 |
| 48 × 24 | 21.32°C | 18.27% | 6.35 |
| 64 × 32 | 21.29°C | 18.71% | 6.13 |

这组[网格复算](../reference/plate-mesh.csv)中，取舍的方向一致，幅度对离散化有依赖。每一档都重新优化，因而既含求解误差，也含最终布局的差异。它无法单独证明网格收敛或全局最优。

## 7　从文件查回每个数字

| 文件 | 读法 |
| --- | --- |
| config.json、summary.json | 已补全的输入配置和最终指标。联合设计另存两个实心板参考值 |
| temperatures.csv | 节点坐标 mm、节点温度 °C、节点输入与冷端导出功率 W |
| flux.csv | 单元中心、物理密度、局部导热系数与热流密度的两个分量 W/m² |
| thermal.npz | 温度、温升、网格连接、恒温节点索引、功率、热流、密度与导热系数 |
| iterations.csv、iterations.npz | 优化实验含初始状态、目标、体积分数、最大变化和残差，联合实验另列两项柔度。数组包还保留密度历史和最终变量 |
| loads.csv、case-01/fields.npz 等 | 联合设计的工况汇总与各工况位移、反力、应力、密度 |

在纯导热配置中，用 thermal.source_width 指定热源宽度。model.patch_width 只控制机械载荷，两者可以不同。更换板尺寸时须确认两种宽度都能放在有效右边上。L 形支架使用顶部作为恒温夹持边。
