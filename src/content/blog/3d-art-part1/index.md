---
title: "3D 打印大赛之一：主控板硬件部分"
description: "我打算参加学校的 3D 打印比赛，先为该比赛设计一块主控板，这是我在其硬件设计部分学到的一些知识"
publishDate: 2026-12-21
updatedDate: 2026-12-24
category: development-stack
tags:
  - "dev"
language: 'zh'
draft: false
randomCover: false
heroImage:
  src: ./deepseek-pcb.png
---

## 前言

去做一件*自己认为正确*的事，真的是一件很难的事情；尤其当你自己也不知道做的事情对于你的未来是否会有实际的价值的时候。

我之前和同学们讨论的时候曾经说过，如果自己很有钱的话，可能会更愿意去做一位像「何同学」那样的科普博主。之前打 RoboGame 的时候其实做过一个成为全栈工程师的梦，我也不知道对于像我这样的业余选手，这样一个梦是否过于宏大。

不过在 AI 的时代，一切老的思维方式都值得重新审视。

> 我的未来式*由我作主*
> 
> 跳整天的舞*玩耍整片荧幕*
> 
> *不断电*的梦直线加速
> 
> 奔跑在*我画的地图*
>
> ——《我的未来式》

### AI 时代的学习
一个不一定可悲，但是重要的事实——在 AI 时代，当你得到结果的时候，可能只完成了这件事本身的很小一部分；之前是行百里者半九十，现在是行了百里的人，百分之九十的人只走了百里。

目标完成了，学习才刚刚开始。

## 基本概念
MOSFET 的原理和应用待补充。
## USB 供电
详细地了解 USB 供电请参考 [STM32 AN5225](https://www.st.com/resource/en/application_note/an5225-introduction-to-usb-typec-power-delivery-for-stm32-mcus-and-mpus-stmicroelectronics.pdf) 及其[中文版](https://www.st.com.cn/resource/zh/application_note/an5225-introduction-to-usb-typec-power-delivery-for-stm32-mcus-and-mpus-stmicroelectronics.pdf)。
### 基本概念
#### 差分信号
USB 的数据传输使用的都是**差分信号**（differential signal），接受端只关心两根信号线的差 $V_\text{diff} = V_+ - V_-$；这样的话，外部干扰**共模噪声**（common-mode noise, CM）；

常见的外部干扰：
- 电源纹波（ripple）：电源的周期性波动，比如整流后的低频成分；
- 邻线串扰、无线干扰：因为电磁感应；

差分总线的其它优势：
- 抑制电磁辐射（electromagnetic interference, EMI）
- 回流路径可控（走另外一条差分线），减少地弹（ground bounce）和开关噪声；
- 对地电位差不敏感，发送端和接收端和地可以用一定的电位差

差分信号对信号线的**差分阻抗**有要求。

#### BMC 编码

BMC, Biphase Mark Coding 双相标记变编码，规则为：

- 每个 bit 边界必跳变；
- bit 为 1 时中点额外跳变一次；

### Type-C
USB Type-C 一共有 24 根线缆：

![usb-typec-cables](type-c-cables.png)

有时候 TX/RX 会称为 SSTX/SSRX（Super Speed），这是 USB 3.x 的高速通道；D+/D- 是一对*半双工差分线*，而 SSTX/SSRX 是两对*单向差分线*。

USB 一般只会使用两对 TX/RX 中的一组（Gen1/Gen2 单通道），只有在 USB 3.2 Gen2x2、DisplayPort Alt Mode 多通道等模式中，才会两组一起用；

几个重要概念：
- CC, Configuration Channel 配置通道
- SBU, Sideband Use 边带用途
- D+/D- 数据正/负（USB 2.0 的差分数据线）
- VBUS, Voltage BUS, USB 供电总线


USB Type-C 在供电的时候，需要用到的只有 `VBUS`, `GND`, `CC1` 和 `CC2` 四根线缆

### 插电到 9V/3A 全过程

USB 电源供应 Power Delivery, USB PD

插入前：
- 充电器的 CC1/CC2 通过 $R_p$ 上拉（或电流源），处于“待连接”状态；
- 接收端的 CC1/CC2 通过 $R_d = 5.1\,\mathrm{kΩ}$ 下拉到 GND（可能是 PD 芯片内部实现，或者外置）。

插入后充电器打开 VBU，升到 5V，之后开始 PD 通信


```mermaid
sequenceDiagram
    autonumber
    participant S as 充电器 (Source / DFP)
    participant C as CC 线 (BMC 通信)
    participant K as 主控板 (Sink / UFP)

    Note over S,K: 插入前：Source CC 上拉 Rp，Sink CC 下拉 Rd (5.1kΩ)

    K->>S: 插入连接（线缆只连通一根 CC）
    Note over S: 检测到 Rd → 判定「有设备接入」+「插头朝向」
    Note over S: 另一根 CC 输出 VCONN (5V)
    Note over K: 检测到 Rp 分压 → 识别供电方 + 默认电流档 (0.42V/0.92V/1.68V)
    Note over S,K: 连接去抖 100~200ms

    S->>K: 开启 VBUS → 5V (vSafe5V)
    Note over K: VBUS 有效后才允许 PD 通信

    S->>K: Source_Capabilities（PDO：5V/9V/15V/20V @ 3A）
    K-->>S: GoodCRC
    K->>S: Request（选 PDO2 → 9V / 3A）
    S-->>K: GoodCRC
    S->>K: Accept
    K-->>S: GoodCRC

    Note over S: VBUS 5V → 9V（数百 ms 内完成）

    S->>K: PS_RDY
    K-->>S: GoodCRC
    Note over S,K: 供电合同生效：9V / 3A / 27W
    Note over K: 确认 VBUS 落入 8.55~9.45V 窗口后，负载加至 3A
```

### 电源保护

- **保险丝**，[比如](https://item.szlcsc.com/199001.html)，顾名思义，保险丝和在各种家电中遇到的保险丝是同一类型的；关键参数有额定电流，额定电压和熔断 $I^2t$（Joule 定律）
- **TVS 二极管**（transient voltage suppressor diode）：处理突然出现的高电压，核心参数有反向工作电压和钳位电压

## ADC 及采样

电路图我改了两个版本，其中第二个版本把 12 路 TX 的独立开关给去掉了，加上了 USB Buck 电源输入；

在电源管理中，ADC 用于让主板能得知目前各电源的当前电压；在 RX 的采集中，ADC 更是直接起到模拟采样的作用。

### ADC
SAR ADC, Successful Approximation Register ADC 逐次逼近型 ADC，STM32G431 中使用的 ADC 类型即为此类。

它的基本原理是：使用一个 DAC（一般为 [R-2R 阶梯 DAC](https://en.wikipedia.org/wiki/Resistor_ladder)）和比较器对输入信号进行二分查找；而这个「输入信号」则经过电容的采样。

其它的 ADC 类型还有：

- Flash，并行比较型；
- Pipeline，流水线型（这个与 SAR 型不一样，可以类比 CPU 的流水线执行，其中递给下一级的是「残差信号」
- $\Delta\Sigma$ 型，这种比较有意思了，简单思想就是用[Delta-sigma 调制](https://en.wikipedia.org/wiki/Delta-sigma_modulation)把信号转化为 0/1 序列再进行计数；（麦克风一般使用这种）
- 积分型，使用积分器先对采样进行积分，然后再接受反向的信号，测量归零的时间。（缓慢而稳定）

## 接线端子

如果打过 USTC 的 [RoboGame](https://www.ustc.edu.cn/info/1360/23958.htm) 等类似比赛，或者调试过真的机械臂的话就会知道，接线稳固程度对于机器人工作的稳定性是非常重要的。

杜邦线（DuPont wire, jumper wire）以及其对应的 2.54mm (0.1in) 针恐怕所有用过面包板和开发版的人都有所耳闻。此处介绍一下线和接线端子的规格：

### 线的种类

![awg](./awg.webp)

- AWG, American Wire Gauge，美国线规，是导体线径的标准编号：数字越小，线越粗；刻画的是导体部分的总横截面积
- OD, Outer Diameter，外径，刻画的是整个线带绝缘层的粗细

AWG 标准中，相邻一档的直径比例为 $2^{\frac{1}{6}}\approx 1.123$，AWG 每 $+3$，电阻减半；可见[详表](https://en.wikipedia.org/wiki/American_wire_gauge#Tables_of_AWG_wire_sizes)，下面有简表：

| 种类 | AWG | 直径（mm） | 最大电流（60 °C）|
|------|-----|------------|------------------|
|杜邦线| 26  |  0.405     | 1.3A             |
|XH2.54| 24  |  0.511     | 2.1A             |
| XT30 | 18  |  1.024     | 10A              |

### 端子种类

- [JST](https://en.wikipedia.org/wiki/JST_connector), Japanese Solderless Terminal，日本免焊端子；
- Amass XT30/60/90

其中 XT 系列的端子在航模供电和机器人比赛中较为常用，而 JST 系列的端子则更接近行业标准，在很多家用的电器中也能经常看见。

[JST 端子的制作方法](https://www.bilibili.com/video/BV1fGRmYrEZJ)，制作接头的时候需要用专门的压线钳把线压到端子上，再把端子插到模具头里。

注意区分端子和模具头这两个概念，购买和询问他人的时候容易弄混。


## 采购

嘉立创有很多[优惠券](https://www.jlc.com/coupons)可供领取；制定采购计划的时候绝对不要忘记它们的存在。

[SMT 计价](https://www.jlc.com/portal/server_guide_4025.html)中一个需要注意的大头是**换料费**：

- **基础库**包含贴片机常驻的常用阻容、二三极管等，不收换料费；
- **推荐库**比基础库多，换料费较低（约5元一种），目前没有明确消息，但是据说是存在的；

采购的时候，如果填写的单位在制裁清单上，可能会出现「受控物料」无法采购的情况；此时可以尝试用其它的物料替代或者在[云汉芯城](https://www.ickey.cn)上购买。