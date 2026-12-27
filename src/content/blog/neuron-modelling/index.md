---
title: "神经元建模"
description: "为了做神经图谱高性能计算方面的文献调研，需要了解一些神经元动力学（Neuronal Dynamics）的基础知识。"
publishDate: 2026-12-14
updatedDate: 2026-12-27
category: activities
tags:
  - "activities"
language: 'zh'
draft: false
randomCover: false
heroImage:
  src: ./deepseek-riding-fruit-fly.png
---

最近在做神经图谱高性能计算方面的文献调研，需要了解一些神经元动力学（Neuronal Dynamics）的基础知识。这一方面是一个研究很成熟的领域，也有不少参考资料。

- [Neuronal Dynamics 电子版](https://neuronaldynamics.epfl.ch/online/index.html)（[中文版](https://neuro.al7ex.top/)）
- [Brian2 脉冲神经网络仿真库](https://brian2.readthedocs.io/)

<!-- 膜电位 $u(t)$ 由钠钾泵（sodium–potassium pump）维持：每消耗一个 ATP，泵出 3 个 Na⁺，泵入 2 个 K⁺；膜内电位高于膜外。$u(t)$ 是**膜内减膜外**。-->

膜电位 $u(t)$ 定义为 $V_\text{内}(t)-V_\text{外}(t)$；外加电流 $I(t)$ 以流入细胞为正，下面的离子电流 $I_k$ 则以流出细胞为正。

## 整合发放模型

> 本部分引自[原书 1.3](https://neuronaldynamics.epfl.ch/online/Ch1.S3.html)（[中文版](https://neuro.al7ex.top/part1/ch1/s3/)） 以及相邻章节

将动作电位描述为事件的神经元模型称为整合发放模型（integrate-and-fire model）；这类模型并不试图描述动作电位本身的形状。

泄漏整合发放模型（leaky integrate-and-fire model, **LIF**）是此类模型中最简单的模型；模型包含一个*线性*微分方程，和一个脉冲的阈值 $\vartheta$。

### RC 电路

![fig1-6a](./fig1-6a.png)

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

滤波器 $\eta$ 描述神经元的不应性（refractorness），滤波器 $\kappa$ 则概括膜的线性电学性质；该式子和阈值条件结合构成了脉冲响应模型（Spike Response Model）和广义线性模型（Generalized Linear Models）的基础。

从这个滤波器形式中我们也可以理解为什么我们需要 LIF 模型；把放电事件抽离为函数 $S(t)$ 后，这个系统的形式可以看作一个 LTI（线性时不变，Linear Time Invariant）系统，然后就可以用时域和频域分析的各种方法对其进行研究。（后面讲到的 Hodgkin-Huxley 模型则有高度的非线性）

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

记膜内浓度为 $n_1$，膜外浓度为 $n_2$，若是正离子，$n_1>n_2$，则 $\Delta u<0$，即需要膜内有更低的电位。

对于 Na⁺ 离子，平衡状态下浓度差会形成约 $+67\,\mathrm{mV}$ 的 Nernst 电位 $E_{\mathrm{Na}}$，当钠通道开放时，若 $u<E_{\mathrm{Na}}$，Na⁺ 净流入细胞；若 $u>E_{\mathrm{Na}}$，Na⁺ 净流出细胞；两者相等时净钠电流为零。这样我们对每一种离子定义了它的**反转电位**（reversal potential）；

反转电位刻画*浓度差*，比如 Na⁺ 的反转电位 $>0$，说明为了维持平衡态，膜内需要有更高的电位，说明膜内 Na⁺ 的浓度更低；K⁺ 则相反，$E_{\mathrm{K}}\approx -83\,\mathrm{mV}<0$，说明膜内 K⁺ 的浓度更高。

实际的细胞膜达成的是一种*稳态*（stationary state）而不是*平衡态*（equilibrium state）；静息电位 $u_\mathrm{rest}$ 的值由膜的通透性（permeability）与主动离子输运之间的动态平衡决定。

### 定义 

![原书图 2.2](./fig2-2.png)

- 细胞膜具有半透性，看作电容器；
- 标准的 Hodgkin-Huxley 模型只考虑 Na⁺ 离子、K⁺ 离子、以及非特异性的第三种通道；
- Na⁺ 离子、K⁺ 离子通道会随离子通道处于开放状态还是关闭状态而变化；

Hodgkin-Huxley 模型的提出之所以具有突破性，是因为他们**成功地测量**了通道的有效电阻是如何随时间和电压变化的，并对其建立了*有效的数学模型*。

$$
\begin{gather}
I(t) = I_C(t) + \sum_k{I_k(t)},\quad C = \frac{q}{u} \implies I_C = C\frac{\mathrm d u}{\mathrm d t} \\
\implies C\frac{\mathrm d u}{\mathrm d t} = -\sum_{k}I_k(t) + I(t)
\end{gather}
$$

$L$（非特异性通道）的处理最为简单，记电导 $g_L = \frac{1}{R}$，由 Ohm 定律，泄漏电流为 $I_L = g_L(u - E_L)$；

记录 $g_{\mathrm{Na}}$ 和 $g_{\mathrm{K}}$ 为这两种离子通道的最大电导（全部开放状态下的电导）；Hodgkin 与 Huxley 通过实验测定和方式，引入了三个「门控」变量（gating variable）$m, n$ 和 $h$，$m$（描述激活）与 $h$（描述失活）共同作用控制 Na⁺ 通道，而 K⁺ 的门控由 $n$ 控制：

$$
\begin{gather}
\frac{1}{R_\mathrm{Na}} = g_\mathrm{Na} m^3 h, \quad \frac{1}{R_\mathrm{K}} = g_\mathrm{K} n^4 \\
\implies \sum_k I_k = g_\mathrm{Na} m^3h(u-E_\mathrm{Na}) + g_\mathrm{K} n^4 (u- E_\mathrm{K}) + g_l (u - E_l) \tag{2.5} \label{eq2-5}
\end{gather}
$$

其中 $m, n, h$ 都使用以下形式的微分方程演化描述：

$$
\dot{x} = - \frac{1}{\tau_x(u)}[x - x_0(u)] \tag{2.6} \label{eq2-6}
$$

$\eqref{eq2-6}$ 的含义为：对固定的电压 $u$，$x$ 以时间常数 $\tau_x(u)$ 趋近目标值 $x_0(u)$（电压不变时，经过一个时间常数，变量完成与目标值之间 $63\%$ 的距离）。这些实验参数都被历来的生物学家做过非常详细的测定，比如原书中的[图 2.3](https://neuronaldynamics.epfl.ch/online/Ch2.S2.html#Ch2.F3)（[中文版](https://neuro.al7ex.top/part1/ch2/s2/#221-模型的定义)） 和[表 2.1](https://neuronaldynamics.epfl.ch/online/Ch2.S2.html#Ch2.T1)（[中文版](https://neuro.al7ex.top/part1/ch2/s2/#221-模型的定义)） 中的结果。

![图 2.3：门控变量曲线及反转电位标注](./fig2-3-annotated.png)

图中虚线标示原书表 2.1 中皮层锥体神经元模型的反转电位（前面举例用的是另一组数值）：$E_{\mathrm{K}}=-77\,\mathrm{mV}$、$E_l=-65\,\mathrm{mV}$、$E_{\mathrm{Na}}=+55\,\mathrm{mV}$。

### 定性分析

由于 Hodgkin-Huxley 模型是高度非线性的，一般我们只能对其进行定性的分析，[原书第 2.2.3 节](https://neuronaldynamics.epfl.ch/online/Ch2.S2.html#SS3)（[中文版](https://neuro.al7ex.top/part1/ch2/s2/#223-动力学)）对此做出了详细的探讨，下文做简略的分析。

用上图来分析神经元的完整放电过程。左图给出各门控变量在固定电压下的目标值，右图给出它们趋近目标值的时间常数。可以对照[原书图 2.6](https://neuronaldynamics.epfl.ch/online/Ch2.S2.html#Ch2.F6)（[中文版](https://neuro.al7ex.top/part1/ch2/s2/#223-动力学)），看一次短电流脉冲之后，膜电位、门控变量和离子电流如何随时间变化。

1. 静息状态下，膜电位停留在图中箭头附近（约 $-65\,\mathrm{mV}$）。此时 $m$ 和 $n$ 都很小，$h$ 约为 $0.62$。由 $\eqref{eq2-5}$，Na⁺ 和 K⁺ 的有效电导都很小，静息电位接近 $E_l$；
2. 外加电流使膜电位升高，$m$ 和 $n$ 的目标值都随之升高，$h$ 的目标值则下降；
3. 右图中 $\tau_m$ 很小，$m$ 最先跟上目标值，钠电导 $g_\mathrm{Na}m^3h$ 急剧增大。此时膜电位远低于 $E_\mathrm{Na}$，Na⁺ 内流使膜电位进一步升高，又促使更多钠通道开放。这一正反馈足够强时，就会触发动作电位；
4. 随着膜电位升高，$h_0$ 降到接近 $0$，$\tau_h$ 也迅速缩短，但仍比 $\tau_m$ 大。钠通道的失活因此滞后于激活。与此同时，膜电位越接近 $E_\mathrm{Na}$，驱动 Na⁺ 内流的电位差就越小；
5. $n$ 也逐渐增大，钾电流比钠电流晚一些出现。等到向外的电流抵消了 Na⁺ 内流和外加输入，膜电位达到峰值。随后 K⁺ 外流占主导，膜电位下降；
6. （**后超极化**）膜电位回到静息值附近时，$m$ 已迅速减小，$h$ 还很低，钠通道尚未充分解除失活。原书特别强调了 $h$ 的缓慢恢复。此时 $n$ 也还在回落，膜电位仍高于蓝线 $E_\mathrm{K}$，K⁺ 继续外流，膜电位会短暂低于静息值；
7. （**不应期**）对照[原书图 2.9](https://neuronaldynamics.epfl.ch/online/Ch2.S2.html#Ch2.F9)（[中文版](https://neuro.al7ex.top/part1/ch2/s2/#223-动力学)），同样强度的第二个脉冲若来得太早，可能无法再次触发放电。一方面，后超极化使膜电位离发放阈值更远；另一方面，仍有较多通道开放，膜电阻较低，刺激引起的去极化也衰减得更快。[原书第 2.3 节](https://neuronaldynamics.epfl.ch/online/Ch2.S3.html)（[中文版](https://neuro.al7ex.top/part1/ch2/s3/#233-适应与不应性)）给出了这组参数下的恢复时间尺度：$n$ 约为 $4\,\mathrm{ms}$，$h$ 约为 $20\,\mathrm{ms}$。

建议完整地自己过一遍，理解超极化和不应期两种现象。

Hodgkin-Huxley 模型是一个拓展性极强的模型，增加离子通道种类的广义 HH 模型可以刻画各种类型的神经元，详见[原书 2.3 章](https://neuronaldynamics.epfl.ch/online/Ch2.S3.html)（[中文版](https://neuro.al7ex.top/part1/ch2/s3/)）。

### 激活函数与通道动力学

$\eqref{eq2-6}$ 没有对 $\tau_x(u)$ 和 $x_0(u)$ 的具体形式给出详细的刻画，而在方程后的左图中，我们观察到 $h_0(u), m_0(u), n_0(u)$ 实际上都类似 Sigmoid 函数的形式。

事实上，原书的第 [17.2 章](https://neuronaldynamics.epfl.ch/online/Ch17.S2.html)（[中文版](https://neuro.al7ex.top/part4/ch17/s2/)）中会提到的 Hopfield 模型会说明，平均激活率也可以用同样的 Sigmoid 函数刻画。早期人工神经网络中常会使用 Sigmoid 作为激活函数，以及「激活函数」的名字，都由来于此。

为什么 $h, m, n$ 的参数变化会遵循图中的形式呢？这需要引入**跃迁速率**（transition rate）视角，如原文中的[方程 2.9](https://neuronaldynamics.epfl.ch/online/Ch2.S2.html#Ch2.E9)（[中文版](https://neuro.al7ex.top/part1/ch2/s2/#221-模型的定义)）。此处有些背离主题，故不详细说明。



<!-- :::note[这些数值是怎么得到的]

Hodgkin 和 Huxley 进行了一些精心设计的控制变量法，比如对于 $n$，施加一个 $u_1$ 的阶跃电压后，由 $\eqref{eq2-6}$ 进行积分可以得到：

$$
n(t) = n_0(u_1) + [n_0(u_0) - n_0(u_1)]\exp\left(-\frac{t - t_0}{\tau_n(u_1)}\right)
$$

Hodgkin 与 Huxley 利用了该方程，用河豚毒素（tetrodotoxin, TTX）阻断钠通道后，通过施加一个电压阶跃并测量钾电流的时间进程。对不同的 $u_1$ 重复该实验，可以得到 $n_0$ 和 $\tau_n(u)$ 的实验曲线。

::: -->



<!-- ### 动力学

现在我的介绍完了 Hodgkin-Huxley 模型的形式，但是为了探究如何在模型中刻画**不应性**，还需要了解它接收到不同类型输入下的行为；而这个行为，我们称之为**动力学**（dynamics）。 -->

## 区室模型

### 突触模型

（拓展的）Hodgkin-Huxley 模型仅涵盖了*电压*激活的离子通道和*钙*激活的离子通道，而**突触**（synapse）则是*递质*（neurotransmitter）激活的离子通道；下面探讨突触的数学建模，主要参考[原书 3.1 节](https://neuronaldynamics.epfl.ch/online/Ch3.S1.html)（[中文版](https://neuro.al7ex.top/part1/ch3/s1/)）。

- 从*作用效果*上，突触主要分为抑制性突触（inhibitory synapse）和兴奋性突触（excitatory synapse）；主要取决于突触反转电位；

  中枢神经系统中常见的抑制型神经递质：$\gamma$-氨基丁酸（$\gamma$-aminobutyric acid, GABA），对应两类突触 GABA$_\text A$ 和 GABA$_\text B$；前者是离子型，只对氯离子开放，而后者为代谢型，触发相对缓慢的信号链，最终导致 K⁺ 通道开放。

  中枢神经系统中常见的兴奋型神经递质：谷氨酸（glutamate），但是受体多样，主要根据 NMPA/AMPA 等人工药物作为选择性激动剂（agonist）分类，能响应 NMDA（N-甲基-D-天冬氨酸，N-methyl-D-aspartate）的受体称为 NMDA 受体；在不响应 NMDA 的受体中，最主要的是 AMPA 受体（$\alpha$-氨基-3-羟基-5-甲基-4-异恶唑丙酸，$\alpha$-amino-3-hydroxy-5-methyl-4-isoxalone propionic acid）；其中前者的响应速度很快，后者的响应速度明显更慢。

  这四种受体的响应曲线如[原书图 3.2](https://neuronaldynamics.epfl.ch/online/Ch3.S1.html#Ch3.F2)（[中文版](https://neuro.al7ex.top/part1/ch3/s1/#313-快速的突触动力学)）所示。

- 从*作用机制*上，突触分为离子型（ionotropic）和代谢型（metabotropic）；前者的响应极快，而后者的响应相对缓慢，往往会使用更复杂的模型描述其开放状态。

$$
\begin{gather}
I_\mathrm{syn}(t) = g_\mathrm{syn}(t)(u(t) - E_\mathrm{syn}) \\
g_{syn}(t) = \sum_f \bar{g}_\mathrm{syn} e^{-\frac{t - t^{(f)}}{T}}\Theta(t - t^{(f)})  \tag{3.2} \label{eq3-2} \\
g_{syn}(t) = \sum_f \bar{g}_\mathrm{syn} \left[1 - e^{-\frac{t-t^{(f)}}{T_\mathrm{rise}}}\right]\left[a e^{-\frac{t-t^{(f)}}{T_\mathrm{fast}}} + (1-a)e^{-\frac{t-t^{(f)}}{T_\mathrm{slow}}}\right] \Theta(t - t^{(f)}) \tag{3.3} \label{eq3-3}
\end{gather}
$$

式 $\eqref{eq3-2}$ 一般用来描述离子型突触，而 $\eqref{eq3-3}$ 一般用来描述代谢型突触；对应[原书式 (3.2)](https://neuronaldynamics.epfl.ch/online/Ch3.S1.html#Ch3.E2) 与[式 (3.3)](https://neuronaldynamics.epfl.ch/online/Ch3.S1.html#Ch3.E3)（[中文版](https://neuro.al7ex.top/part1/ch3/s1/#313-快速的突触动力学)）。


![fig3-2](./fig3-2.png)

### 电缆方程

真实的神经元，其输入和输出部分是互相分离的：神经元的突触输入大多位于其树突树（dendritic tree）上，而动作电位是在胞体靠近轴突丘（axon hillock）的位置产生的。

因此，这种电位的非均匀分布会额外诱发沿树突的*纵向*（longitudinal）电流，而不止是*横向*（transversal）电流，因此我们需要引入**电缆方程**。推导见[原书 3.2.1 节](https://neuronaldynamics.epfl.ch/online/Ch3.S2.html)（[中文版](https://neuro.al7ex.top/part1/ch3/s2/#321-电缆方程的推导)）。

![cabel-eq](fig3-5.png)

（引自[原书图 3.5](https://neuronaldynamics.epfl.ch/online/Ch3.S2.html#Ch3.F5)（[中文版](https://neuro.al7ex.top/part1/ch3/s2/#321-电缆方程的推导)）。）


将树突分解为若干长度为 $\mathrm d x$ 的短圆柱段，利用 Ohm 定律可以建立方程（$i$ 的正方向*向左*）：

$$
u(t, x+\mathrm d x) - u(t, x) = R_\mathrm{L} i(t, x) \tag{3.9} \label{eq3-9}
$$

其次，关于每个节点处电流守恒的 Kirchhoff 定律给出：

$$
\underbrace{i(t, x+\mathrm d x) - i(t, x)}_{\text{横向电流流入}} = C\frac{\partial}{\partial t}u(t, x) + \sum_{\mathrm{ion}}I_\mathrm{ion} - I_\mathrm{ext}(t, x) \tag{3.10} \label{eq3-10}
$$

而纵向电阻 $R_\mathrm{L}$，电容 $C$，离子电流 $I_\mathrm{ion}$ 和外部施加电流 $I_\mathrm{ext}$，可以用单位长度上的量表示：

$$
R_{\mathrm{L}}=r_{\mathrm{L}}\,{\mathrm{d}}x\,,\quad C=c\,{\mathrm{d}}x\,,\quad I_{\mathrm{ext}}(t,x)=i_{\mathrm{ext}}(t,x)\,{\mathrm{d}}x\quad I_{ion}(t,x)=i_{ion}(t,x)\,{\mathrm{d}}x
$$

将该式带入 $\eqref{eq3-9}$ 和 $\eqref{eq3-10}$ 后，可以得到：

$$
\begin{gather}
\begin{aligned}
\frac{\partial}{\partial x}\,u(t,x) =r_{\mathrm{L}}\,i(t,x) \\
\frac{\partial}{\partial x}\,i(t,x) =c\,\frac{\partial}{\partial t}\,u(t,x)+\sum_{\mathrm{ion}}i_{\mathrm{ion}}(t,x)-i_{\mathrm{ext}}(t,x)\,.
\end{aligned}
\tag{3.12a} \\
\implies \frac{\partial^{2}}{\partial x^{2}}\,u(t,x)=c\,r_{\mathrm{L}}\,\frac{\partial}{\partial t}\,u(t,x)+r_{\mathrm{L}}\sum_{\mathrm{ion}}i_{\mathrm{ion}}(t,x)-r_{\mathrm{L}}\,i_{\mathrm{ext}}(t,x).
\tag{3.13} \label{eq3-13}
\end{gather}
$$

这个方程称为**一般电缆方程**（general cable equation，[原书式 (3.13)](https://neuronaldynamics.epfl.ch/online/Ch3.S2.html#Ch3.E13)（[中文版](https://neuro.al7ex.top/part1/ch3/s2/#321-电缆方程的推导)））。

### 电缆方程的简化

在假设树突无源（passive），即其各个离子通道的电导率不随时间变化（这是非常理想的假设），即，认为电流密度遵循 Ohm 定律（$g_l=\frac{1}{R_T}$ 称为泄漏电导，$E_l$ 称为泄漏反转电位）：

$$
\sum_\mathrm{ion} i_\mathrm{ion} (t, x) = g_l (u - E_l)
$$

引入两个概念（这两个概念在后续的区室模型和仿真很有用）：

- 电紧张长度尺度（electrotonic length scale）$\lambda^2 = \frac{r_T}{r_L}$；跨膜电阻率和纵向电阻率之比；
- 膜时间长度 $\tau = r_T c$；

尝试用它们对 $\eqref{eq3-13}$ 进行简化，两边乘 $\lambda^2$：

$$
\lambda^2 \frac{\partial^2}{\partial x^2} u(t, x)= \tau \frac{\partial}{\partial t}u(t, x) + [u(t, x) - E_l] - r_T i_\mathrm{ext}(t, x)
$$

考虑做坐标变换：

$$
\begin{gather}
  x \to \hat x = \frac{x}{\lambda},\quad t \to \hat t = \frac{t}{\tau} \\
  i \to \hat i = \sqrt{r_Tr_L}i,\quad i_\mathrm{ext} \to \hat i_\mathrm{ext} = r_T i_\mathrm{ext}, \quad u \to \hat u = u - E_l\\
  \implies \frac{\partial}{\partial t} u(t, x) = \frac{\partial^2}{\partial x^2} u(t, x) - u(t, x) + i_\mathrm{ext}(t, x) \tag{3.17} \label{eq3-17}
\end{gather}
$$

$\eqref{eq3-17}$ 省略了帽子符号，是*无源树突*的**电缆方程**的无量纲形式（[原书式 (3.17)](https://neuronaldynamics.epfl.ch/online/Ch3.S2.html#Ch3.E17)（[中文版](https://neuro.al7ex.top/part1/ch3/s2/#321-电缆方程的推导)））：

- 第一项称为扩散项（diffusion term），当 $u(t, x)$ 是关于 $x$ 的凸函数时该项为正；即若 $x$ 周围的电压更高，$x$ 处会被往上拉；
- 第二项为衰减项让 $u$ 按指数规律衰减到 $0$；
- 第三项为源项（source term），充当非齐次项；

### 无源电缆的 Green 函数

线性偏微分方程 $\eqref{eq3-17}$ 的解可以形成一个卷积形式（详见[原书 3.2.2 节](https://neuronaldynamics.epfl.ch/online/Ch3.S2.html)（[中文版](https://neuro.al7ex.top/part1/ch3/s2/#322-无源电缆的格林函数)））：

$$
u(t, x) = \int_{-\infty}^t \mathrm d\,t^\prime \int_{-\infty}^\infty \mathrm d\,x^\prime G_\infty (t - t^\prime, x - x^\prime)i_\mathrm{ext}(t^\prime, x^\prime)
$$

其中 $G_\infty$ 为 Green 函数（[原书式 (3.22)](https://neuronaldynamics.epfl.ch/online/Ch3.S2.html#Ch3.E22)），定义为在 $t=0, x=0$ 注入一个短电流脉冲 $\delta(t, x)$ 产生的反应：

$$
u(t, x) = \frac{\Theta(t)}{\sqrt{4\pi t}} \exp\left[-t-\frac{x^2}{4t}\right] \equiv G_\infty(t, x) \tag{3.22} \label{eq3-22}
$$

考虑**稳态**的特殊情况 $i_{\mathrm{ext}}(t,x)=\delta(x)$，代入 $\eqref{eq3-22}$ 并积分可以得到：

$$
u(t, x) = \frac{1}{2} e^{-|x|}
$$

这个稳态解可以给我们一种理解电紧张长度尺度的一种方式：膜电位衰减到 $e^{-1}$  所对应的距离（见[原书图 3.6](https://neuronaldynamics.epfl.ch/online/Ch3.S2.html#Ch3.F6)（[中文版](https://neuro.al7ex.top/part1/ch3/s2/#322-无源电缆的格林函数)））。


![fig3-6](fig3-6.png)

### 非线性电缆方程

本节两类扩展见[原书 3.2.3 节](https://neuronaldynamics.epfl.ch/online/Ch3.S2.html)（[中文版](https://neuro.al7ex.top/part1/ch3/s2/#323-电缆方程的非线性扩展)）。

*复杂离子通道*的电缆方程，由 Hodgkin-Huxley 模型，离子通道的三个门控变量 $m, h, n$ 受常微分方程支配；即，通过某个通道的电流可能依赖于膜电位的时间进程，我们用 $i_\mathrm{ion}[u](t, x)$ 来描述这种泛函依赖关系（[原书式 (3.34)](https://neuronaldynamics.epfl.ch/online/Ch3.S2.html#Ch3.E34)）：

$$
\frac{\partial}{\partial t} u(t, x) = \frac{\partial^2}{\partial x^2}u(t, x) - u(t, x) - i_\mathrm{ion}[u](t, x) + i_\mathrm{ext}(t, x)
$$

*突触输入*的电缆方程，用 $-i_\mathrm{syn}(t, x)=-g_\mathrm{syn}(t, x)[u(t, x) - E_\mathrm{syn}]$ 代替电流项，而 $g_\mathrm{syn}$ 本身又可以用微分方程进行刻画（下面看成简单的指数衰减，[原书式 (3.35)](https://neuronaldynamics.epfl.ch/online/Ch3.S2.html#Ch3.E35)、[式 (3.36)](https://neuronaldynamics.epfl.ch/online/Ch3.S2.html#Ch3.E36)）：

$$
\begin{gather}
\frac{\partial}{\partial t} u(t, x) = \frac{\partial^2}{\partial x^2}u(t, x) - u(t, x) - g_\mathrm{syn}(t, x)[u(t, x) - E_\mathrm{syn}] \\
\frac{\partial}{\partial t}g_\mathrm{syn}(t, x) - \tau_\mathrm{syn}^{-1}g_\mathrm{syn}(t, x)=S(t, x)
\end{gather}
$$

### 轴突

$$
c\,r_{L}\frac{\partial}{\partial t}\,u(t,x)=\frac{\partial^{2}}{\partial x^{2}}\,u(t,x)-r_{L}(u(t,x)-E_{l})-r_{L}i_{\mathrm{ion}}[u](t,x)
\tag{3.37}
$$

轴突同样适用电缆方程（[原书 3.3 节](https://neuronaldynamics.epfl.ch/online/Ch3.S3.html)（[中文版](https://neuro.al7ex.top/part1/ch3/s3/)），[原书式 (3.37)](https://neuronaldynamics.epfl.ch/online/Ch3.S3.html#Ch3.E37)）；但是需要考虑有**髓鞘**（myelin sheath）的情况；髓鞘是（一般在）脊椎动物的神经元中存在的一种结构（果蝇神经元中是不存在，髓鞘主要使膜电容 $C$ 减小，并使电阻 $R_T$ 增大到至多 300 倍；

有髓鞘轴突仅在被称为 Ranvier 结（node of Ranvier）的特定区段上才具有 Na⁺ 通道和 K⁺ 通道。这些 Ranvier 结只占轴突长度的 $0.2\%$；我们假设离子只在 Ranvier 结处进出，并将 Ranvier 结看作一个点，可以得到方程（[原书式 (3.42)](https://neuronaldynamics.epfl.ch/online/Ch3.S3.html#Ch3.E42)，[中文版](https://neuro.al7ex.top/part1/ch3/s3/#332-有髓鞘轴突)）：

$$
C\frac{{\text{d}}u_{n}}{{\text{d}}t}=\frac{1}{L\,r_{L}}(u_{n+1}(t)-2u_{n}(t)+u_{n-1}(t))-\sum_{\mathrm{ion}}I_{\mathrm{ion},n}(t)
\tag{3.42}
$$

轴突方程可以加以简化，研究信号在轴突上的传播速率，如[原书 3.3 节](https://neuronaldynamics.epfl.ch/online/Ch3.S3.html)（[中文版](https://neuro.al7ex.top/part1/ch3/s3/)）。