---
title: "神经元建模"
description: "为了做神经图谱高性能计算方面的文献调研，需要了解一些神经元动力学（Neuronal Dynamics）的基础知识。"
publishDate: 2026-12-14
category: activities
tags:
  - "activities"
language: 'zh'
draft: true
---
最近在做神经图谱高性能计算方面的文献调研，需要了解一些神经元动力学（Neuronal Dynamics）的基础知识。这一方面是一个研究很成熟的领域，也有不少参考资料。

- [Neuronal Dynamics 电子版](https://neuronaldynamics.epfl.ch/online/index.html)
- [Brian2 脉冲神经网络仿真库](https://brian2.readthedocs.io/)

膜电位 $u(t)$ 由钠钾泵（sodium–potassium pump）维持：每消耗一个 ATP，泵出 3 个 Na⁺，泵入 2 个 K⁺；膜内电位高于膜外。

## 整合发放模型

> 本部分引自[原书 1.3](https://neuronaldynamics.epfl.ch/online/Ch1.S3.html) 以及相邻章节

将动作电位描述为事件的神经元模型称为整合发放模型（integrate-and-fire model）；这类模型并不试图描述动作电位本身的形状。

泄漏整合发放模型（leaky integrate-and-fire model, **LIF**）是此类模型中最简单的模型；模型包含一个*线性*微分方程，和一个脉冲的阈值 $\vartheta$。

### RC 电路

LIF 模型将细胞膜看作一个具有泄漏电阻 $R$ 的电容器 $C$，此外钠钾泵提供了一个电源，我们可以为电流建立方程：

$$
\begin{gather}
I(t) = \frac{u(t) - u_{\text{rest}}}{R} + C\frac{\mathrm d u}{\mathrm d t} \\
\tau_m \triangleq RC \implies \tau_m \frac{\mathrm d u}{\mathrm d t}
    = -[u(t) - u_{\text{rest}}] + R I(t) \label{lde} \tag{1}
\end{gather}
$$

对于典型的神经元，$\tau_m \approx 10\,\mathrm{ms}$，比如 [Nature, 2024](https://www.nature.com/articles/s41586-024-07763-9) 中使用的是 $20\,\mathrm{ms}$。

### 脉冲下的动力学

假设在到达 $u(t^{(f)})=\vartheta$ 之后立刻将电位重置为一个新值 $u_r<\vartheta$；在 LIF 中，我们只关心发放时刻而不关心发放的过程，记做 $t^{(f)}_i, f=1,2,\dots$。

在没有阈值的时候 $\eqref{lde}$ 有如下解：

$$
u(t)=u_\text{rest}+{R\over\tau_{m}}\int_{0}^{\infty}\exp\left(-{s\over\tau_{m}}\right)\,I(t-s)\,{\mathrm d}s
$$

考虑重置，每当膜电位触及阈值，将 $\vartheta$ 重置为 $u_r$，相当于施加一个短电流脉冲 $I_r = -q_r \delta(t - t^{(f)})$：

$$
\begin{gather}
I_r = -q_r \sum_{f} \delta(t - t^{(f)}) = -C(\vartheta - u_r) S(t) \\
S_i(t) \triangleq \sum_f \delta(t - t_i^{(f)}) \\
\implies u(t) = u_\text{rest} + \sum_{(f)} (u_r - \vartheta)
\exp\left(-\frac{t - t^{(f)}}{\tau_m}\right) \Theta(t-t^f) + \frac{R}{\tau_m}\int_0^\infty \exp\left(-\frac{s}{\tau_m}\right) I(t-s) \mathrm d s
\end{gather}
$$

此处没有使用《信号与系统》中 Heaviside 函数的记号 $u(t)$ 而是 $\Theta(t)$ 是为了避免混淆。

### 滤波器形式

$$
\begin{gather}
\eta(s) = (u_r - \vartheta) \exp\left( -\frac{s}{\tau_m} \right) \\
\kappa(s) = \frac1C \exp\left( -\frac{s}{\tau_m} \right) \\
\implies u(t) = \int_0^\infty \eta(s) S(t-s)\mathrm d s
    + \int_0^\infty \kappa(s) I(t-s) \mathrm d s
\end{gather}
$$

滤波器 $\eta$ 描述神经元的不应性（refractorness），滤波器 $\kappa$ 则概括摸的线性电学性质；该式子和阈值条件结合构成了脉冲响应模型（Spike Response Model）和广义线性模型（Generalized Linear Models）的基础。

### LIF 模型的局限性

第一类局限性来自于神经元本身的复杂性：

- 规则发放神经元（regularly-firing neurons）存在**适应**现象，即，接收到恒定电流后，它发送的脉冲间隔逐个增大，直到进入周期发放的稳态；
- 快速发放神经元（fast-spiking neurons）可以被很好地近似；
- 簇状发放（bursting）和断续发放（stuttering）；这些类型都需要设立一个更广义的 $\eta$ 滤波器；

第二类局限性来自于突触的复杂性；突触其实可以看作一个可变的电导，因此输入脉冲带来的电流大小、方向取决于膜电位与突触*反转电位*（reversal potential）之差；简单的 LIF 不能对其进行描述。

此外，神经元在空间结构上的复杂性也是影响的来源，比如树突脉冲（dendritic spike）

## Hodgkin-Huxley 模型

LIF 模型没有去建模离子通道，而 Hodgkin-Huxley 模型则以描述离子通道为基础，是各种详细神经元模型的基础。

在实际的神经元中，离子通道种类繁多，对于每种通道，他们的核心是适应（adaptation）与不应性（refractoriness）。

### Nernst 电位与反转电位

由 Boltzmann 定律，一个分子处于能量为 E 的状态的概率满足：

$$
\begin{gather}
p(E) \propto \exp\left(-E \over kT\right),\quad E(x) = qu(x) \\
\implies n(x) \propto \exp\left( -q u(x)\over kT\right)\implies 
\frac{n(x_1)}{n(x_2)} = \exp\left[ -\frac{qu(x_1) - qu(x_2)}{kT}\right]
\end{gather}
$$

由于这是关于**平衡态**的结论，其逆命题也成立；由此我们可以定义生物膜上的 **Nernst 电位**：某个离子达到被动平衡（仅考虑自由扩散和协助扩散的情况下）状态，膜两端需要达到的电位差：

$$
\Delta u = \frac{kT}{q} \ln\frac{n_2}{n_1}
$$

记膜内浓度为 $n_1$，膜外浓度为 $n_2$，若是正离子，$n_1\ge n_2$，则 $u<0$，即需要膜内有更低的电位。

对于 Na⁺ 离子，平衡状态下浓度差会形成约 $+67\,\mathrm{mV}$ 的 Nernst 电位 $E_{\mathrm{Na}}$，如果电位差 $\Delta u > E_{\mathrm{Na}}$，若扩散是自由的，会有更多的 Na⁺ 离子流入细胞，从而减少浓度差；如果电压大于 Nernst 电看为，离子则会流出细胞。这样我们对每一种离子定义了它的**反转电位**（reversal potential）；

### 定义 

![原书图 2.2](./fig2-2.png)

- 细胞膜具有半透性，看作电容器；
- 标准的 Hodgkin-Huxley 模型只考虑 Na⁺ 离子、K⁺ 离子、以及非特异性的第三种通道；
- Na⁺ 离子、K⁺ 离子通道会随离子通道处于开放状态还是关闭状态而变化；

Hodgkin-Huxley 模型的提出之所以具有突破性，是因为他们**成功地测量**了通道的有效电阻是如何随时间和电压变化的，并对其建立了*有效的数学模型*。

$$
\begin{gather}
I(t) = I_C(t) + \sum_k{I_k(t)},\quad C = \frac{q}{u} \implies I_C = C\frac{\mathrm d u}{\mathrm d t} \\
\implies C\frac{\mathrm d u}{\mathrm d t} = -\sum_{k}(t) + I(t)
\end{gather}
$$

$L$（非特异性通道）的处理最为简单，记电导 $g_L = \frac{1}{R}$，由 Ohm 定律，泄漏电流为 $I_L = g_L(u - E_L)$；

记录 $g_{\mathrm{Na}}$ 和 $g_{\mathrm{K}}$ 为这两种离子通道的最大电导（全部开放状态下的电导）；Hodgkin 与 Huxley 通过实验测定和方式，引入了三个「门控」变量（gating variable）$m, n$ 和 $h$，$m$（描述激活）与 $h$（描述失活）共同作用控制 Na⁺ 通道，而 K⁺ 的门控由 $n$ 控制：

$$
\begin{gather}
\frac{1}{R_\mathrm{Na}} = g_\mathrm{Na} m^3 h, \quad \frac{1}{R_\mathrm{Na}} = g_\mathrm{K} n^4 \\
\implies \sum_k I_k = g_\mathrm{Na} m^3h(u-E_\mathrm{Na}) + g_\mathrm{K} n^4 (u- E_k) + g_l (u - E_l)
\end{gather}
$$

其中 $m, n, h$ 都使用以下形式的微分方程演化描述：

$$
\dot{x} = - \frac{1}{\tau_x(u)}[x - x_o(u)] \tag{2.6} \label{eq2-6}
$$

$\eqref{eq2-6}$ 的含义为：对固定的电压 $u$，$x$ 以时间常数 $\tau_x(u)$ 趋近目标值 $x_0(u)$。这些实验参数都被历来的生物学家坐过非常详细的测定，比如原书中的[图 2.3](https://neuronaldynamics.epfl.ch/online/Ch2.S2.html#Ch2.F3) 和[表 2.1](https://neuronaldynamics.epfl.ch/online/Ch2.S2.html#Ch2.T1) 中的结果。

:::note[这些数值是怎么得到的]

Hodgkin 和 Huxley 进行了一些精心设计的控制变量法，比如对于 $n$，施加一个 $u_1$ 的阶跃电压后，由 $\eqref{eq2-6}$ 进行积分可以得到：

$$
n(t) = n_0(u_1) + [n_0(u_0) - n_0(u_1)]\exp\left(-\frac{t - t_0}{\tau_n(u_1)}\right)
$$

Hodgkin 与 Huxley 利用了该方程，用适量的药物阻断钠通道后，通过施加一个电压阶跃并测量钾电流的时间进程。对不同的 $u_1$ 重复该实验，可以得到 $n_0$ 和 $\tau_n(u)$ 的实验曲线

:::

该微分方程还可以用*跃迁速率*（transition rate）得到第二种形式，如原文中的[方程 2.9](https://neuronaldynamics.epfl.ch/online/Ch2.S2.html#Ch2.E9)。

### 动力学

现在我的介绍完了 Hodgkin-Huxley 模型的形式，但是为了探究如何在模型中刻画**不应性**，还需要了解它接收到不同类型输入下的行为；而这个行为，我们称之为**动力学**（dynamics）。