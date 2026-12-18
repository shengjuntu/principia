# 一只支架，两种受力方向

想象一只固定在上方的 L 形支架。下端平时吊着一个物体，偶尔还要被横向拉动。我们分别设计两只支架，再让它们接受完全相同的方向测试。

## 试验设置

外接矩形为 100 × 100 mm，上臂宽 40 mm、下臂高 40 mm、板厚 4 mm，顶部夹紧。材料体积占 L 形区域的 25%。杨氏模量 70 GPa，泊松比 0.3。两种设计在同一片右端加载区承受大小 20 N 的面内力。每次只施加一个方向的力。

| 设计 | 优化目标 | 对应文件 |
| --- | --- | --- |
| A · 单工况 | 只让竖直载荷下的柔度尽量小 | [bracket.json](../experiments/bracket.json) |
| B · 双工况 | 让竖直、水平两个工况的平均柔度尽量小 | [bracket_multi.json](../experiments/bracket_multi.json) |

两者都从相同的均匀密度开始，用相同的滤波器、体积约束和更新方式。优化后锁定设计，扫描测试载荷方向。载荷角从竖直向下量起，向右偏为正，向左偏为负。

## 1. 为什么两种载荷要分开算

对同一组设计变量 $x$，组装一次刚度矩阵。把各工况的外力写成矩阵的列，

$$
K(x)U=F,\qquad F=[f_1,\ldots,f_m],\qquad U=[u_1,\ldots,u_m].
$$

每个工况都有自己的平衡解。多个右端项共用同一次稀疏分解。输入权重必须为正，程序自动归一化。设计目标为

$$
J(x)=\sum_i w_i f_i^T u_i,\qquad \sum_i w_i=1.
$$

将两个力直接相加会产生交叉项。如果两个力等大反向，合力为零。分别施力时，两次试验有相同的非零柔度。程序将这个例子列入回归测试。

[受力方向](../principia/physics/loads.py) · [稀疏多右端求解](../principia/backends/scipy_sparse.py) · [优化器](../principia/optimization/oc.py)

## 2. 手推与 JAX 怎么核对

在固定外力和线弹性假设下，

$$
dJ=-\sum_i w_i u_i^T(dK)u_i.
$$

解析路线对每个单元累加各工况的加权应变能贡献，再通过材料插值和密度滤波的链式法则得到导数。

稀疏 JAX 路线从 $K u_i=f_i$ 的隐式导数出发。对标量目标建立伴随方程

$$
K^T\lambda_i=\frac{\partial J}{\partial u_i},
\qquad
dJ=-\sum_i\lambda_i^T(dK)u_i.
$$

本题的刚度矩阵对称，故 $\lambda_i=w_i u_i$。实现中用单元矩阵乘法和散加描述 $K v$，用 [JAX 的 custom_linear_solve](https://docs.jax.dev/en/latest/_autosummary/jax.lax.custom_linear_solve.html) 定义对平衡方程的隐式微分。SciPy 在 CPU 上执行正向和伴随方程的稀疏求解，两次分别进行分解。自动微分覆盖滤波、SIMP、矩阵作用与目标函数。当前实现没有纯 GPU 求解或跨正反向的分解缓存。

两条路线共用网格、单元矩阵和 SciPy 稀疏求解。另有稠密 JAX 小算例、中心差分、力和力矩平衡、纯弯曲解等交叉检验。稀疏导数与解析导数一致，无法单独排除共有的建模误差。

[稀疏隐式求导](../principia/backends/jax_sparse.py) · [稠密参考](../principia/backends/jax_dense.py) · [梯度选择](../principia/differentiation/gradients.py)

## 3. 拖动角度时为什么能即时重算

固定设计和载荷作用区之后，求出竖直与水平两个基向量对应的位移。令 $B=[f_{下}, f_{右}]$ 为这两列完整载荷，$D=B^TK^{-1}B$，方向系数为 $v=(\cos\theta,\sin\theta)^T$。整个方向上的柔度就是

$$
C(\theta)=v^TDv
=D_{11}\cos^2\theta+2D_{12}\sin\theta\cos\theta+D_{22}\sin^2\theta.
$$

两轴之间的耦合保存在 $D_{12}$。只知道横、竖两次柔度并不足以确定斜向的响应。界面显示 $1000C(\theta)/20$，单位为微米，对应加载区沿力方向的加权位移。这里输入总力为 20 N。

- $D$ 的最大特征值给出最不利方向的柔度，对应特征向量给出角度。反向施力会令位移变号，柔度保持不变，扫描半圆即可覆盖全部值。
- 等权双工况目标是 $\operatorname{tr}(D)/2$。它也等于所有方向柔度的均值。因此选择另一对等权正交方向也会得到相同目标。程序用旋转前后的目标与梯度检验这一点。
- 最小化方向平均值和最小化最坏方向是两个不同问题。这里求解前者，同时报告后者。角度滑块只测试已完成的设计，重新设置设计工况需要再次运行优化器。

[角度与特征值](../principia/physics/directional.py) · [浏览器端计算](../principia/visualization/directions.js)

## 4. 怎样复现实验

安装方式见 [README](../README.md)。在项目根目录运行

```bash
python -m principia run experiments/bracket.json --out out/single
python -m principia run experiments/bracket_multi.json --out out/joint
python -m tools.mesh_study
```

可选的 JAX 实验使用

```bash
python -m pip install ".[ad]"
python -m tools.compare --config experiments/bracket_multi.json --engine jax-sparse --out out/sparse-comparison
python -m principia verify --jax
```

双工况参考算例用了 4,850 个自由度，2,304 个设计变量。解析路线和隐式路线均在第 202 次更新后达到停止阈值。包含初始设计的 203 组目标值之间最大相对差约为 $2.80\times10^{-11}$，最终设计变量最大绝对差约为 $2.97\times10^{-10}$。原始记录见 [comparison-sparse.json](../reference/comparison-sparse.json)。

在网格研究中，保持 10/3 mm 的加载宽度、2.75 mm 的物理滤波半径、20 N 总力、相同 L 形边界与材料总量。程序按边界线段和加载区间的交集积分，即使加载端点落在网格边的中途也能保持载荷总量与中心。每种网格都分别重新优化 A、B。这个实验检验设计结论对离散化的敏感程度，不构成固定几何的收敛证明。

## 5. 哪些结论可以说

“在给定面内载荷下，某个方案的沿力位移更小”有本实验支持。“承载力提高了多少”“更安全”还需要具体材料强度、连接条件、屈曲、疲劳和制造后的实体验证。尤其要注意，SIMP 灰度分布仍是数值设计，直接切掉灰色区域会改变力学响应和用料。
