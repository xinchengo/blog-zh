---
title: "浪清，涤非？"
description: "这篇文章仍在撰写中 由于我在科研中需要使用一个比较简单的 Agentic Workflow，所以我学习了 LangChain；这篇文章是我学习 LangChain 过程中的笔记。 沧浪之水清兮，可以濯我衣；沧浪之水浊兮，可以濯我足。——…"
publishDate: 2025-12-23
category: ai
tags:
  - "ai"
language: 'zh'
draft: false
---

## 题记

:::note{title="关于该文章的书写进度"}

这篇文章仍在撰写中

:::

由于我在科研中需要使用一个比较简单的 Agentic Workflow，所以我学习了 LangChain；这篇文章是我学习 LangChain 过程中的笔记。

> 沧浪之水清兮，可以濯我衣；沧浪之水浊兮，可以濯我足。——《楚辞·渔夫》

聪明的你肯定猜到了，标题中的“浪清”指的是 [LangChain](https://github.com/langchain-ai/langchain)，而“涤非”指的是 [Dify](https://github.com/langgenius/dify)，两者都是相当有名的 Agentic Workflow Platform。

非常令人不爽的一点就是，LangChain 的演进太快了，导致用 AI 写出来的代码基本上都有问题，会用很多 `deprecated feature`。好在有一个 MCP Server 叫做 [Context7](https://context7.com/) 就是针对这个问题设计的。

## 可能有用的链接

- [langchain-ai/langchain](https://github.com/langchain-ai/langchain): LangChain 的 Github 仓库

## 基本概念

### 提示词模板
