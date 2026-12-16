---
title: "专家算法与梯度下降"
description: "好久没有维护过自己的博客，这学期我上了《优化理论基础》和《算法基础》，还做了《人工智能与机器学习基础》课程的助教。 现在再回头看上个学期的支持向量机，决策树与集成学习，感觉那时候理解算法中的数学原理真的很认真，而来到大三以后很少有这样认…"
publishDate: 2026-12-13
category: ai
tags:
  - "ai"
language: 'zh'
draft: true
---
好久没有维护过自己的博客，这学期我上了《优化理论基础》和《算法基础》，还做了《人工智能与机器学习基础》课程的助教。

现在再回头看上个学期的[支持向量机，决策树与集成学习](20251223-AI3002 实验三记.md)，感觉那时候理解算法中的数学原理真的很认真，而来到大三以后很少有这样认真的时刻了。

由于明天要考优化理论基础，《算法基础》也会考梯度下降，我觉得还是用一篇 Markdown 静下心来收束一下我对这些知识点的理解。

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
