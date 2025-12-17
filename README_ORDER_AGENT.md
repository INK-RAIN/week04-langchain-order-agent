# 订单查询 Agent 使用指南

本目录下的 `order_agent.py` 实现了一个基于 LangChain 和 LangGraph 的智能订单查询代理。

## 功能特性

1.  **自然语言交互**：用户可以使用自然语言查询订单（例如：“查一下订单1234567890”）。
2.  **参数校验**：自动校验订单号格式（必须为 10-12 位数字）。非法输入会触发错误提示。
3.  **自动重试**：模拟网络不稳定的环境，查询失败时自动重试最多 3 次。
4.  **结果缓存**：查询结果在内存中缓存 5 分钟，避免重复查询。

## 环境准备

### 1. 安装依赖

确保已安装以下 Python 库：

```bash
pip install langchain langchain-openai langgraph pydantic tenacity
```

或者如果您使用 `uv`：

```bash
uv add langchain langchain-openai langgraph pydantic tenacity
```

### 2. 配置 API Key

运行脚本时，程序会提示您输入 API Key。支持 OpenAI 官方 Key 或兼容 OpenAI 协议的其他模型（如 DeepSeek）。

或者，您可以预先设置环境变量：

Linux/macOS:
```bash
export OPENAI_API_KEY="sk-..."
export OPENAI_API_BASE="https://api.deepseek.com/v1" # 如果使用 DeepSeek
```

Windows (PowerShell):
```powershell
$env:OPENAI_API_KEY="sk-..."
```

## 运行

直接运行 Python 脚本：

```bash
python order_agent.py
```

## 测试用例

运行程序后，您可以尝试以下输入：

*   **正常查询**: `查一下订单1234567890`
    *   预期：显示订单状态和物流信息。
*   **格式错误**: `查一下订单 123` 或 `查订单 abc`
    *   预期：Agent 会提示订单号格式不正确。
*   **缓存测试**: 再次输入 `查一下订单1234567890`
    *   预期：直接返回结果，且控制台显示 `[Cache] 命中缓存`，不会再次触发“正在连接数据库...”的日志。
*   **模拟失败**: 系统内置了 30% 的概率模拟网络连接超时，您可能会在日志中看到 `[System] ! 模拟网络连接超时，准备重试...`。
