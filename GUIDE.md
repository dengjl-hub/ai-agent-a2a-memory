# W7+W8 实战项目：A2A 协议 + 长效记忆系统

> 学习目标：掌握 Agent-to-Agent (A2A) 通信协议和长效记忆系统，构建生产级多 Agent 架构的核心能力。

## 项目概述

本项目包含两大模块：

### W7: A2A (Agent-to-Agent) 协议

A2A 是 Google 推出的 Agent 间通信标准协议，2025-2026 年快速发展，已成为多 Agent 系统的事实标准。

**核心概念：**
- **Agent Card**：Agent 的自描述清单（身份、能力、技能、端点），发布在 `/.well-known/agent-card.json`
- **Task**：工作单元，有生命周期状态（submitted → working → completed/failed）
- **Message**：通信回合，包含 Parts（TextPart / DataPart / FilePart）
- **Artifact**：任务输出，由 Parts 组成
- **JSON-RPC 2.0**：传输协议，方法包括 `message/send`、`tasks/get`、`tasks/cancel`、`tasks/list`
- **SSE 流式**：`message/stream` 端点通过 Server-Sent Events 实时推送状态和产物

**三个示例 Agent：**
1. **Researcher Agent**：研究主题，返回结构化发现
2. **Writer Agent**：基于研究材料撰写文章/摘要
3. **Reviewer Agent**：审查内容质量，返回评分和建议

### W8: 长效记忆系统

生产级 Agent 记忆系统，结合事件溯源、向量记忆和上下文工程。

**核心概念：**
- **事件溯源 (Event Sourcing)**：每次交互记录为不可变事件，可重建任何派生状态
- **向量记忆 (Vector Memory)**：语义检索，按相似度查找相关事实/偏好
- **记忆压缩 (Compression)**：旧事件自动压缩为摘要，类比人类记忆巩固
- **上下文工程 (Context Engineering)**：Token 预算管理，智能组装 Prompt
- **自动事实提取**：从用户消息中自动提取偏好和事实

**记忆类型：**
| 类型 | 存储 | 用途 |
|------|------|------|
| 短期记忆 | 最近 N 条事件 | 保持对话连贯性 |
| 语义记忆 | 向量数据库 | 按语义查找历史事实 |
| 长期记忆 | 压缩摘要 | 保留久远对话的关键信息 |

---

## 环境搭建

### 方式一：本地 Python（推荐，最简单）

**要求：Python 3.10+**

```bash
# 1. 解压项目
unzip ai-agent-a2a-memory.zip
cd ai-agent-a2a-memory

# 2. 创建虚拟环境（可选但推荐）
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# 3. 安装依赖
pip install fastapi uvicorn pydantic pydantic-settings httpx numpy python-dotenv rich pytest pytest-asyncio

# 4. 配置环境变量
cp .env.example .env
# 编辑 .env；01、05、06、07 和测试可离线运行，02、03、04、08 会调用 DeepSeek API

# 5. 运行测试（验证环境）
PYTHONPATH=src pytest -v

# 6. 启动服务
PYTHONPATH=src uvicorn ai_agent_a2a_memory.main:app --host 0.0.0.0 --port 8003 --reload
```

### 方式二：GitHub Codespaces（云端环境）

1. 将项目推送到 GitHub 仓库
2. 在仓库页面点击 `Code` → `Codespaces` → `Create codespace`
3. 等待环境初始化（自动安装依赖）
4. 在终端中运行：
   ```bash
   PYTHONPATH=src pytest -v
   PYTHONPATH=src uvicorn ai_agent_a2a_memory.main:app --host 0.0.0.0 --port 8003
   ```
5. Codespaces 会自动提示端口转发，点击即可访问服务

### 方式三：Docker

```bash
# 创建 Dockerfile
cat > Dockerfile << 'EOF'
FROM python:3.12-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir fastapi uvicorn pydantic pydantic-settings httpx numpy python-dotenv rich pytest pytest-asyncio
ENV PYTHONPATH=/app/src
EXPOSE 8003
CMD ["uvicorn", "ai_agent_a2a_memory.main:app", "--host", "0.0.0.0", "--port", "8003"]
EOF

# 构建并运行
docker build -t a2a-memory .
docker run -p 8003:8003 a2a-memory
```

---

## 项目结构

```
ai-agent-a2a-memory/
├── pyproject.toml              # 项目配置
├── .env.example                # 环境变量模板
├── GUIDE.md                    # 本操作指南
├── src/ai_agent_a2a_memory/
│   ├── __init__.py
│   ├── config.py               # 配置管理
│   ├── main.py                 # FastAPI 应用入口
│   ├── a2a/                    # W7: A2A 协议
│   │   ├── models.py           # 数据模型（AgentCard, Task, Message, Artifact...）
│   │   ├── server.py           # A2A Server（FastAPI + JSON-RPC）
│   │   ├── client.py           # A2A Client
│   │   └── agents/             # 三个示例 Agent
│   │       ├── base.py         # Agent 基类
│   │       ├── researcher.py   # 研究 Agent
│   │       ├── writer.py       # 写作 Agent
│   │       └── reviewer.py     # 审查 Agent
│   ├── memory/                 # W8: 长效记忆系统
│   │   ├── event_store.py      # 事件溯源存储（SQLite）
│   │   ├── vector_memory.py    # 向量记忆（语义检索）
│   │   ├── memory_manager.py   # 记忆管理器（压缩、提取、组装）
│   │   └── context_engine.py   # 上下文工程（Token 预算）
│   └── api/
│       └── routes.py           # Memory REST API
├── examples/                   # 8 个可运行示例
│   ├── 01_a2a_agent_card.py
│   ├── 02_a2a_single_agent.py
│   ├── 03_a2a_multi_agent.py
│   ├── 04_a2a_streaming.py
│   ├── 05_memory_event_sourcing.py
│   ├── 06_memory_vector.py
│   ├── 07_memory_compression.py
│   └── 08_memory_agent_integration.py
└── tests/                      # 109 个单元测试
    ├── conftest.py
    ├── test_a2a_models.py
    ├── test_a2a_server.py
    ├── test_a2a_agents.py
    ├── test_event_store.py
    ├── test_vector_memory.py
    ├── test_memory_manager.py
    └── test_context_engine.py
```

---

## 快速开始（按顺序运行示例）

示例分为两类：

- **离线示例**：01（Agent Card）、05（事件溯源）、06（向量记忆）、07（记忆压缩）不需要 API Key。
- **API 示例**：02（单 Agent）、03（多 Agent）、04（流式）、08（记忆+Agent）会真实调用 `.env` 中配置的 DeepSeek API，不再使用 mock 回复。

运行 API 示例前，请在 `.env` 中填写 `LLM_API_KEY`。

```bash
cd ai-agent-a2a-memory

# W7: A2A 协议
python examples/01_a2a_agent_card.py        # Agent Card 发现
python examples/02_a2a_single_agent.py      # 单 Agent 通信
python examples/03_a2a_multi_agent.py       # 多 Agent 协作（研究→写作→审查）
python examples/04_a2a_streaming.py         # SSE 流式通信

# W8: 长效记忆
python examples/05_memory_event_sourcing.py # 事件溯源
python examples/06_memory_vector.py          # 向量语义搜索
python examples/07_memory_compression.py     # 记忆压缩与巩固
python examples/08_memory_agent_integration.py # 记忆+Agent 完整集成
```

---

## API 接口说明

启动服务后访问 `http://localhost:8003/docs` 查看交互式 API 文档。

### A2A 协议端点

| 方法 | 端点 | 说明 |
|------|------|------|
| GET | `/.well-known/agent-card.json` | 获取 Agent Card |
| GET | `/health` | 健康检查 |
| POST | `/` | JSON-RPC 端点（message/send, tasks/get, tasks/cancel, tasks/list） |
| POST | `/message/stream` | SSE 流式消息 |

### Memory API 端点

| 方法 | 端点 | 说明 |
|------|------|------|
| POST | `/memory/user-message` | 记录用户消息 |
| POST | `/memory/agent-message` | 记录 Agent 消息 |
| POST | `/memory/note` | 添加记忆笔记 |
| GET | `/memory/events/{session_id}` | 获取会话事件 |
| POST | `/memory/search` | 语义搜索 |
| POST | `/memory/context` | 构建上下文 |
| POST | `/memory/compress/{session_id}` | 手动压缩 |
| GET | `/memory/stats/{session_id}` | 会话统计 |
| GET | `/memory/sessions` | 列出所有会话 |

### curl 示例

```bash
# 获取 Agent Card
curl http://localhost:8003/.well-known/agent-card.json | jq

# 发送任务（JSON-RPC）
curl -X POST http://localhost:8003/ \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "id": 1,
    "method": "message/send",
    "params": {
      "message": {
        "role": "user",
        "parts": [{"type": "text", "text": "Research LangGraph"}]
      }
    }
  }' | jq

# 记录用户消息
curl -X POST http://localhost:8003/memory/user-message \
  -H "Content-Type: application/json" \
  -d '{"session_id": "test", "text": "I am a backend engineer"}'

# 语义搜索
curl -X POST http://localhost:8003/memory/search \
  -H "Content-Type: application/json" \
  -d '{"session_id": "test", "query": "what is my job", "top_k": 3}'
```

---

## 核心知识点详解

### W7: A2A 协议

#### 1. Agent Card 结构

```json
{
  "name": "Researcher Agent",
  "description": "Researches topics...",
  "version": "1.0.0",
  "supportedInterfaces": [
    {"url": "http://localhost:8003/", "protocolBinding": "JSONRPC", "protocolVersion": "0.3.0"}
  ],
  "provider": {"url": "https://...", "organization": "..."},
  "capabilities": {"streaming": true},
  "skills": [
    {"id": "research-topic", "name": "Topic Research", "description": "...", "tags": ["research"]}
  ]
}
```

**面试要点**：Agent Card 是 A2A 的发现机制，类似 OpenAPI 之于 REST API。其他 Agent 通过它了解你的能力和端点。

#### 2. Task 生命周期

```
submitted → working → completed
                    ↘ failed
                    ↘ canceled
                    ↘ input-required (暂停，等待用户输入)
                    ↘ auth-required (暂停，等待认证)
```

**面试要点**：理解状态机是设计可靠 Agent 系统的基础。`input-required` 状态是 Human-in-the-loop 的关键。

#### 3. JSON-RPC 方法

| 方法 | 用途 |
|------|------|
| `message/send` | 发送消息，创建并处理 Task |
| `message/stream` | 发送消息，SSE 流式返回更新 |
| `tasks/get` | 查询 Task 状态和结果 |
| `tasks/cancel` | 取消正在进行的 Task |
| `tasks/list` | 列出所有 Task |

#### 4. 多 Agent 协作模式

```
用户 → Orchestrator → Researcher Agent (研究)
                        ↓
                     Writer Agent (写作)
                        ↓
                     Reviewer Agent (审查)
                        ↓
                     返回结果给用户
```

每个 Agent 是独立的 A2A Server，有自己的 Agent Card。Orchestrator 通过 A2A Client 调用它们。

**面试要点**：这是微服务架构在 Agent 领域的映射。每个 Agent 可独立开发、测试、部署、扩展。

### W8: 长效记忆系统

#### 1. 事件溯源

```
用户消息 → Event(user_message, seq=1)
Agent 回复 → Event(agent_message, seq=2)
工具调用 → Event(tool_call, seq=3)
工具结果 → Event(tool_result, seq=4)
记忆笔记 → Event(memory_note, seq=5)
压缩摘要 → Event(summary, seq=6)
```

所有事件不可变，按 sequence 排序。可从事件重建任何派生状态（向量索引、摘要）。

**面试要点**：事件溯源是金融系统和分布式系统的经典模式，用在 Agent 记忆中保证了可审计性和可恢复性。

#### 2. 三层记忆架构

| 层级 | 存储 | 检索方式 | 保留策略 |
|------|------|---------|---------|
| 短期记忆 | 最近 N 条事件 | 按时间 | 滑动窗口 |
| 语义记忆 | 向量数据库 | 余弦相似度 | 按重要性 |
| 长期记忆 | 压缩摘要 | 语义+时间 | 永久 |

#### 3. 记忆压缩流程

```
事件数 > 阈值 → 取最旧的 N 条事件 → 生成摘要 → 存为 SUMMARY 事件
                                              → 索引到向量记忆
                                              → 原始事件保留（可审计）
```

类比人类记忆：短期记忆（海马体）→ 长期记忆（大脑皮层）的巩固过程。

#### 4. 上下文工程

构建 Prompt 时的 Token 预算分配：

```
System Prompt:     300 tokens  (角色定义)
Summaries:         400 tokens  (历史摘要)
Semantic Memory:   300 tokens  (相关事实)
Recent Conversation: 800 tokens (最近对话)
Current Query:     200 tokens  (当前问题)
Response Reserve:  800 tokens  (预留输出)
Total:            2800 tokens
```

**面试要点**：上下文工程是 2025-2026 年 Agent 开发的核心技能。不是所有历史都塞进 Prompt，而是按预算智能选择。

---

## 测试

```bash
# 运行全部测试（109 个）
PYTHONPATH=src pytest -v

# 运行特定模块
PYTHONPATH=src pytest tests/test_a2a_server.py -v
PYTHONPATH=src pytest tests/test_memory_manager.py -v

# 覆盖率
PYTHONPATH=src pytest --cov=src --cov-report=term-missing
```

---

## 课后练习

### W7 练习

1. **扩展 Agent**：创建一个新的 `CoderAgent`，能根据需求生成代码并通过 A2A 协议提供服务
2. **错误处理**：在 Agent 中实现 `input-required` 状态，当信息不足时暂停并请求用户补充
3. **跨框架集成**：将本项目的 A2A Server 与 LangGraph Agent 集成，让 LangGraph Agent 作为 A2A Client 调用远程 Agent
4. **认证**：为 A2A Server 添加 API Key 认证（参考 Agent Card 的 securitySchemes）

### W8 练习

1. **真实 Embedding**：将 `SimpleEmbedder` 替换为真实的 embedding 模型（如 `bge-small-zh-v1.5` 或硅基流动 API）
2. **LLM 摘要**：将 `_generate_summary` 替换为调用 LLM 生成抽象摘要
3. **记忆重要性评分**：为每条记忆添加重要性评分，低重要性记忆优先被压缩或遗忘
4. **跨会话记忆**：实现用户级别的全局记忆（不局限于单个 session_id）

---

## 与后续阶段的衔接

本项目为 W9-W16 的旗舰项目（AI 代码审查 Multi-Agent 平台）打下基础：

- **A2A 协议**：代码审查平台中的多个专业 Agent（安全/性能/架构）通过 A2A 协议协作
- **长效记忆**：记住用户的代码风格偏好、历史审查结果、项目规范
- **事件溯源**：完整的审查审计日志
- **上下文工程**：每次审查时智能选择相关的历史审查和项目规范

---

## 常见问题

### Q: 为什么不用官方的 python-a2a SDK？
A: 官方 SDK 仍在快速迭代（0.5.x），API 不稳定。本项目从零实现 A2A 协议核心，让你理解底层原理。理解原理后，切换到官方 SDK 非常容易。

### Q: 向量记忆用的是哈希 embedding，效果好吗？
A: 哈希 embedding 是离线演示用的，效果远不如真实模型。但它让项目零依赖即可运行。生产环境替换为 `bge-small-zh-v1.5` 或 OpenAI embedding 即可，接口完全兼容。

### Q: 记忆压缩会丢失信息吗？
A: 原始事件永远保留在事件存储中（SQLite），压缩只是生成摘要供快速检索。需要时可以回溯原始事件。这是事件溯源架构的优势。

### Q: A2A 和 MCP 有什么区别？
A: **MCP** 是 Agent-to-Tool 协议（Agent 连接工具/数据），**A2A** 是 Agent-to-Agent 协议（Agent 之间通信）。两者互补：一个 Agent 可以用 MCP 访问工具，用 A2A 与其他 Agent 协作。

### Q: 这个项目能直接用于生产吗？
A: 核心架构是生产级的，但需要替换：① 哈希 embedding → 真实模型 ② 提取式摘要 → LLM 摘要 ③ 内存向量存储 → Milvus/Chroma ④ 添加认证和限流 ⑤ 添加持久化配置。
