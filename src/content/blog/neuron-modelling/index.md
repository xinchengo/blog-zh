---
title: "神经元建模"
description: "最近在做神经图谱高性能计算方面的文献调研，需要了解一些神经元动力学（Neuronal Dynamics）的基础知识。这一方面是一个研究很成熟的领域，也有不少参考资料。 Neuronal Dynamics 电子版 Brian2 脉冲神经网…"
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

### 脉冲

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
