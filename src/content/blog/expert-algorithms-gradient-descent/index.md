---
title: "专家算法与梯度下降"
description: "好久没有维护过自己的博客，这学期我上了《优化理论基础》和《算法基础》，还做了《人工智能与机器学习基础》课程的助教。 现在再回头看上个学期的支持向量机，决策树与集成学习，感觉那时候理解算法中的数学原理真的很认真，而来到大三以后很少有这样认…"
publishDate: 2026-12-13
updatedDate: 2026-12-24
category: ai
tags:
  - "ai"
language: 'zh'
draft: false
randomCover: false
heroImage:
  src: ./deepseek-chan.png
---

好久没有维护过自己的博客，这学期我上了《优化理论基础》和《算法基础》，还做了《人工智能与机器学习基础》课程的助教。

现在再回头看上个学期的[支持向量机，决策树与集成学习](20251223-AI3002 实验三记.md)，感觉那时候理解算法中的数学原理真的很认真，而来到大三以后很少有这样认真的时刻了。

由于明天要考优化理论基础，《算法基础》也会考梯度下降，我觉得还是用一篇 Markdown 静下心来收束一下我对这些知识点的理解。

## 前置知识

### Kullback-Leibler 散度

$$
\newcommand{\KL}[2]{\operatorname{KL}({#1} \parallel {#2})}

\KL{P}{Q}\triangleq \sum_x P(x) \ln \frac{P(x)}{Q(x)}
$$

- $\KL{P}{Q}$，且当且仅当 $P,Q$ 相等时等号成立；
- 当 $Q$ 是均匀分布，$\KL P Q = \ln n - H(p)$；
- 广义 KL 散度：$\KL P Q = \sum_x \left(P(x) \frac{\ln P(x)}{\ln Q(x)} - P(x) + Q(x)\right)$；
- 投影性质：$\pi \gets \frac{p}{\|p\|_1}$，则 $\KL w p \ge \KL w \pi, \forall p$；

## MWU 算法

先只考虑真假事件，第 $t$ 次时间的真正结果为 $\sigma_t$：

- $n$ 位「专家/弱模型」，$T$ 个事件；
- 在第 $t$ 次事件发生*之前*，用专家的预测 $p^{(t)} \in [0,1]^{1\times n}$ 生成一个总的预测；
- 用 $m^{(t)}\in [0,1]^{1\times n}$ 表示对于第 $t$ 次事件每位专家的误差，而 $M^{(t)}$ 则表示*合成*预测的误差；

当*存在完美专家*的时候，我们可以在每次预测的时候「抛弃」所有预测出错的专家，此时有 $\forall T, M^{(T)}\le \log_2 n$（因为每一次预测出错，都必然有至少 $\frac12$ 的专家被「清退」）。

但是完美专家往往是*不存在*的，假设最好的专家会犯 $m$ 次错误，我们希望最终的错误在 $m + O(\log n)$ 的量级。

### 权重减半

1. 初始化权重 $w_i = 1$；
2. 对于 $t=1,2,\cdots T$：
    - 根据 $\sum_{i:p_i^{(t)}=0} w_i^{(t)}$ 和 $\sum_{i:p_i^{(t)}=1} w_i^{(t)}$ 的大小关系做出预测 $b$；
    - 对所有 $p_i^{(t)}\ne \sigma_t$ 的 $i$，更新 $w_i^{(t+1)}\gets \frac{1}{2} w_i^{(t)}$； 

权重减半算法的错误满足 $M \le 2.41(m + \log_2 n)$，这可以用一种类似*势能*的方式加以证明，记 $W^{(t)} = \sum_{i=1}^n w_i^{(t)}$，则每一步更新分两种情况：

- 若第 $t$ 次的最终预测出错，超过 $\frac12$ 的权重减半，有 $W^{(t+1)} \le \frac{3}{4} W^{(t)}$；
- 否则，若正确，$W^{(t+1)} \le W^{(t)}$ 仍然满足；
- 同时，最好的专家饭了 $m$ 次错误，故其权重必然不小于 $2^{-m}$；

$$
\implies 2^{-m} \le  W^{(T+1)} \le n\left(\frac34\right)^M \implies M \le \frac{m + \log_2 n}{-\log_2\frac34}\le 2.41 (m + \log_2 n)
$$

### 权重乘固定值

将上述算法中权重乘 $\frac{1}{2}$ 变为乘上 $1-\eta$，可以得到更松的界：

$$
M \le 2(1+\eta) m + \frac{2\ln n}{\eta}
$$

这个证明的思路和权重减半是全然一致的，但是使用了一些近似：

$$
\begin{gather}
\text{第 $t$ 次出错},\quad W^{(t+1)} \le \frac12 W^{(t)} + \frac{1-\eta}{2} W^{(t)} = (1 - \frac\eta2)W^{(t)}\\
\implies (1-\eta)^m\le W^{(T+1)} \le n\left(1-\frac\eta2\right)^M \\
\implies m\ln(1-\eta) \le \ln n + M\ln\left(1 - \frac{\eta}{2}\right) \\
\text{回忆}~\ln(1+x) = x - \frac12 x^2 + \frac13 x^3 - \frac14 x^4 + \cdots \\
\ln(1+x) \le x, \forall x, \quad \ln(1+x) \ge x-x^2, x\ge -\frac12 \\
\implies -m(\eta + \eta^2) \le m\ln(1-\eta) \le \ln n + M \ln(1-\frac\eta2)\le \ln n - \frac{M\eta}2 \\
\implies M \le 2(1+\eta) m + \frac{2 \ln n}{\eta}
\end{gather}
$$

### 随机策略

上述算法仍然有 $2$ 的近似比，此处改变其生成预测的方式，改为按权重随机选取一位专家的结果作为预测，设第 $t$ 轮的策略为分布 $p^{(t)}$，则最终的 $M^{(t)} = \sum_{j=1}^t\langle p^{(t)}, m^{(t)}\rangle$

1. 初始化权重 $w_i = 1$；
2. 对于 $t=1,2,\cdots T$：
    - $p^{(t)} \gets \frac{w^{(t)}}{\|w^{(t)}\|_1}$，采样 $i\sim p^{(t)}$，以专家 $i$ 的结果作为预测值；
    - 更新 $w_i^{(t+1)}\gets w_i^{(t)} e^{-\eta \cdot m_i^{(t)}}$； 

:::tip[定理]
在随机策略下，如果损失 $m^{(t)} \in [-1,1]^n$，则 $\forall T, i$，有：

$$
\sum_{t=1}^T m^{(t)} \cdot p^{(t)} \le \sum_{t=1}^T m_i^{(t)} + \eta \sum_t (m^{(t)})^2 \cdot p^{(t)} + \frac{\ln n}{\eta} \tag{2} \label{rand-policy}
$$

当约束 $m^{(t)} \in [0,1]^n$ 时，特殊地，$\forall p$，有：

$$
\sum_{t=1} m^{(t)} \cdot p^{(t)} \le (1+\eta)\sum_{t=1} m^{(t)} \cdot p + O\left(\frac{\ln n}{\eta}\right) \tag{3} \label{rand-policy-bnd}
$$
:::

证明方法仍然采用势函数的分析，这里为了记号上的方便，记 $\Phi^{(t)} = \sum_{i=1}^n w_i^{(t)}$，则可以建立不等式：

$$
\begin{align}
\Phi^{(t+1)} &= \Phi^{(t)} \sum_{i=1}^n p_i^{(t)} e^{-\eta \cdot m_i^{(t)}} \\
&\le \Phi^{(t)} \sum_{i=1}^n p_i^{(t)} \left(1 - \eta m_i^{(t)} + \eta^2 (m_i^{(t)})^2\right) \\
&= \Phi^{(t)} \left(1 - \eta m^{(t)} \cdot p^{(t)} + \eta^2 (m^{(t)})^2 \cdot p^{(t)}\right) \\
&\le \Phi^{(t)} \exp\left(- \eta m^{(t)} \cdot p^{(t)} + \eta^2 (m^{(t)})^2 \cdot p^{(t)}\right) \\
\implies \Phi^{(T+1)} &\le n \exp\left(- \eta \sum_{t=1}^Tm^{(t)} \cdot p^{(t)} + \eta^2 \sum_{t=1}^T (m^{(t)})^2 \cdot p^{(t)}\right) \tag{4} \label{phi-ub}
\end{align}
$$

另一方面，对于固定专家 $\forall i$（如果将固定专家 $i$ 换成固定分布 $p$，证明的本质是不变的）：

$$
\begin{gather}
\Phi^{(t+1)} \ge w_i^{(t+1)} = \prod_{t=1}^{T} e^{-\eta \cdot m_i^{(t)}} = \exp\left(-\eta \sum_{t=1}^T m_i^{(t)}\right) \\
\implies \exp\left(-\eta \sum_{t=1}^T m_i^{(t)}\right) \le \Phi^{(t+1)} \le n \exp\left(- \eta \sum_{t=1}^Tm^{(t)} \cdot p^{(t)} + \eta^2 \sum_{t=1}^T (m^{(t)})^2 \cdot p^{(t)}\right) \\
\implies -\eta \sum_{t=1}^T m_i^{(t)} \le \ln n - \eta \sum_{t=1}^Tm^{(t)} \cdot p^{(t)} + \eta^2 \sum_{t=1}^T (m^{(t)})^2 \cdot p^{(t)}
\end{gather}
$$

对其两边除以 $\eta$ 并移项即得到 $\eqref{rand-policy}$ 式；现在考虑将其转化为 $\eqref{rand-policy-bnd}$ 的结论：

$$
\begin{gather}
L_A \triangleq \sum_t p^{(t)} \cdot m^{(t)},\quad L_p \triangleq \sum_t p \cdot m^{(t)} \\
m^{(T)} \in [0,1]^n \implies (m^{(T)})^2 \le m^{(T)} \\
\eqref{rand-policy} \implies L_A \le L_p + \eta L_A + \frac{\ln n}{\eta} \implies L_A \le \frac{1}{1-\eta}L_p + \frac{\ln n}{\eta(1-\eta)} \\
\frac{1}{1-\eta} = 1 + \eta + O(\eta) \implies L_A \le (1+\eta)L_p + O\left(\frac{\ln n}{\eta}\right)
\end{gather}
$$

这是一个 $(1+\eta)$–近似，误差的量级为 $\frac{\ln n}{\eta}$，来源为对 $n$ 个专家的「二分查找」。

### 带先验的专家算法

当我们提前知道哪个专家可能更好，我们不必初始化 $w_i^{(1)} = 1, \forall i$，这时候，我们可以把最终的误差写成一个关于 KL 散度的形式：

:::tip[定理]
对于 $\forall T, z$（$z$ 是分布），若我们用分布 $x$ 初始化 $w^{(1)}$，则：

$$
\sum_{t=1}^T \left(m^{(t)} \cdot p^{(t)} - m^{(t)} \cdot z\right)\le \eta \sum_{t=1}^T (m^{(t)})^2 \cdot p^{(t)} + \frac{\KL z x}{\eta} \tag{5} \label{rand-kl}
$$
:::

观察该定理的形式，把 $z$ 项移到等式右边可以推出 $\eqref{rand-policy}$，它比其更具一般性。

刚才的证明仍然有很大一部分仍然成立，势函数上界 $\eqref{phi-ub}$ 直接去掉常数 $n$，由于更改了初始化方式 $w_i^{(1)} = x_i$，真正发生很大改变的只有势函数下界：

$$
\begin{gather}
\Phi^{(t+1)} = \sum_{i=1}^n z_i \cdot \frac{x_i}{z_i} \exp\left(-\eta \sum_{t=1}^T m_i^{(t)}\right) \\
\implies \ln \Phi^{(t+1)}=\ln\left(\sum_i z_i \cdot \frac{x_i}{z_i} e^{-\eta}\right) \ge \sum_{i=1}^n z_i \ln\left(\frac{x_i}{z_i} e^{-\eta\sum_{t=1}^Tm_i^{(t)}}\right)=-\KL z x - \eta \sum_{t=1}^T m^{(t)} \cdot z
\end{gather}
$$

联立上下界，我们最终可以得到 $\eqref{rand-kl}$ 的形式。

## 优化理论

（之前已经做过这门课的一些复习，但是过程没有放在这个文档上）由于时间仓促，这里就列一些不详细整理的闲杂的算法了。

<!-- 优化理论的知识结构主要为：

- 无约束优化问题：各种各样一阶方法和二阶方法；
- 有约束优化问题：把「约束」表示为某种「惩罚」； -->

### 近似点梯度法

近似点梯度法的本质是一种**隐式**的次梯度法迭代格式，对于一个凸函数，定义它的邻近算子为：

$$
\newcommand{\prox}{\operatorname{prox}}
\newcommand{\dom}{\operatorname{\mathbf{dom}}}
\newcommand{\sgn}{\operatorname{sgn}}
\prox_h(x) = \arg \min\left\{ 
    h(u) + \frac{1}{2} \| u - x \|^2
 \right\}
$$

而近似点梯度法适用于这样一类优化问题，其中目标可以写作一个光滑部分和一个非光滑部分的和（普通的梯度法和投影梯度法都可以看成近似点梯度法的特例）：

$$
\begin{gather}
\min \quad \phi(x) = f(x) + h(x) \\
x^{k+1} = \prox_{t_k h} (x^k - t_k \nabla f(x^k)) \\
\iff x^{k+1} = x^k - t_k \nabla f(x^k) - t_k g^k,\quad g_k \in \partial h(x^{k+1}) \label{proximal-imp} \tag{1}
\end{gather}
$$

$\eqref{proximal-imp}$ 的关系成立的推导：

$$
\begin{gather}
    u = \prox_h(x) \implies u = \arg \min\left\{
        h(u) + \frac{1}{2} \| u - x\|^2
    \right\} \\
        \implies 0\in \nabla h(u) + (u-x) \implies u\in x - \partial h(u) \\
        \\
    u \in x - \partial h(u) \implies h(v) \ge h(u) + (x-u)^T(v-u), \quad \forall v \in \dom h \\
    \implies h(v) + \frac{1}{2} \| v - x\|^2 \ge h(u) + (x-u)^T(v-u)
        + \frac{1}{2} \| v - x\|^2 \ge h(u) + \frac{1}{2} \| u - x\|^2 \\
    \implies u = \prox_h(x)
\end{gather}
$$

LASSO 问题的近似点梯度法是一个可能会考的考点，有以下结论：

$$
\begin{gather}
\min_x\quad \mu \|x\|_1 + \frac12 \|Ax - b\|^2\\
\nabla f(x) = A^T(Ax - b) \\
\prox_{t_k h}(x) = \sgn \max\{|x| - t_k \mu, 0\} \\
\implies y^k = x_k - t_k A^T(Ax^k - b) \\
x^{k+1} = \sgn(y^k)\max\{|y^k| - t_k\mu, 0\}
\end{gather}
$$

### Nesterov 加速方法

这是一阶方法的最优收敛速度，了解即可：

$$
\begin{gather}
x_k = y_{k-1} - s\nabla f(y_{k-1}) \\
y_k = x_k + \frac{k-1}{k+2}(x_k - x_{k-1}) \\
\frac{3L\|x_0 - x^\ast\|^2}{32(k+1)^2} \le f(x_k - f^\ast)
    \le \frac{2L\|x_0 - x^\ast\|^2}{(k+1)^2}
\end{gather}
$$

其中左侧的等号是 Nesterov 定理，右侧为 Nesterov 加速方法在凸且 $L-$光滑函数下，$s=\frac{1}{L}$ 取得的迭代速度。
