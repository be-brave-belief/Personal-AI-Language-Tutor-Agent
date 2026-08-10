# Personal AI Language Tutor Agent

一个运行在个人电脑上的飞书语言学习机器人。飞书仅负责聊天入口；FastAPI、SQLite、Ollama、Embedding 和 Qdrant 向量库都在本机运行。

## 当前能力

### Phase 1：飞书本地语言老师

- 飞书企业自建应用 + 机器人长连接，仅响应私聊文本；
- 本地 Ollama `qwen3:4b` 进行中英日语言问答、词义解释、基础语法讲解与纠错；
- SQLite 保存用户、会话、完整收发消息和飞书事件去重记录；
- `/help`、`/status`、`/clear` 命令；
- HTTP 健康检查：`/health`、`/ready`。

### Phase 2：本地 RAG 知识库

- 支持导入 `.pdf`、`.docx`、`.md`、`.txt`、`.xlsx`、`.xlsm`；
- 文档文本提取、清洗、分块和内容哈希去重；
- Ollama 本地 Embedding 模型 `nomic-embed-text`；
- Qdrant Local Mode 持久化向量检索，不需要 Docker 或单独的 Qdrant 服务；
- 回答前检索本地资料，并在回答底部附加文件名、页码或工作表来源；
- 已导入文档、原始资料和向量数据默认都留在本机。

> 图片 OCR、飞书文件上传、多智能体编排、长期学习记忆、测验与计划功能不属于当前阶段。

## 本地数据位置

```text
data/
  tutor.db          # SQLite 对话和知识条目元数据
  knowledge/        # 你的原始学习资料
  qdrant/           # 本地向量索引
```

`data/knowledge/` 和 `data/qdrant/` 已被 Git 忽略，避免私密资料或向量索引被提交。

## 初始化与启动

### 1. 初始化环境和模型

```powershell
.\scripts\bootstrap.ps1
```

该脚本会创建项目隔离虚拟环境、检查 Ollama，并确保下面两个本地模型已安装：

```text
qwen3:4b          # 对话模型
nomic-embed-text  # RAG 向量化模型
```

如果模型下载因网络问题失败，可以分别重试：

```powershell
ollama pull qwen3:4b
ollama pull nomic-embed-text
```

### 2. 配置飞书

复制 `.env.example` 为 `.env`（初始化脚本会自动创建），填入：

```dotenv
FEISHU_APP_ID=cli_xxx
FEISHU_APP_SECRET=your-secret
FEISHU_ENABLED=true
```

飞书开放平台需要完成：添加机器人能力、开通单聊消息读取与应用身份发消息权限、使用长连接订阅 `im.message.receive_v1`、发布应用并将可用范围设置为你自己。

### 3. 启动服务

```powershell
.\scripts\run.ps1
```

浏览器检查：

```text
http://127.0.0.1:8000/
http://127.0.0.1:8000/health
http://127.0.0.1:8000/ready
http://127.0.0.1:8000/docs
```

`/ready` 会同时检查聊天模型和 Embedding 模型；如果 `nomic-embed-text` 尚未下载，RAG 不会准备完成。

## 导入个人资料到 RAG

1. 将资料放入：

```text
data/knowledge/
```

可以建立子目录，例如：

```text
data/knowledge/japanese/grammar.pdf
data/knowledge/english/vocabulary.xlsx
data/knowledge/notes/study-plan.md
```

2. 使用以下任一方式导入。

### 推荐：在服务运行时通过本地 API 导入

打开 `http://127.0.0.1:8000/docs`，使用：

```text
POST /knowledge/import-all
```

点击 **Try it out** → **Execute**，会递归导入 `data/knowledge/` 下所有支持的文件。

导入单个文件时使用：

```text
POST /knowledge/import
```

请求体示例：

```json
{
  "relative_path": "japanese/grammar.pdf"
}
```

查看索引资料：

```text
GET /knowledge/items
```

### 命令行导入

如果 FastAPI 服务没有运行，可执行：

```powershell
uv run python -m tutor_agent.cli ingest --all
```

导入单个文件：

```powershell
uv run python -m tutor_agent.cli ingest "japanese/grammar.pdf"
```

> Qdrant Local Mode 同一时间只能由一个进程使用。FastAPI 正在运行时，请使用 `/docs` 中的导入 API；要使用命令行导入，先停止 `run.ps1` 服务。

## 飞书中的 RAG 效果

资料导入后，在飞书中正常提问，例如：

```text
根据我的日语语法笔记，解释 〜ている 的状态持续用法。
```

智能体会先检索本地资料，再让本地模型生成回答，并追加：

```text
Sources:
- grammar.pdf (Page 12)
- grammar-notes.md (Text)
```

未检索到足够相关资料时，机器人仍会使用本地语言老师能力回答，但不会伪造资料来源。

## 测试

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
```

## 后续路线

1. 图片 OCR 与飞书文件消息导入；
2. 长期学习记忆、词汇本、错题本；
3. 练习与自动判题；
4. 学习计划、复习提醒；
5. LangGraph 多智能体工作流；
6. PostgreSQL、Redis、独立 Qdrant 服务与 Docker 部署。
Phase 3 quiz workflow is available. See `docs/phases/PHASE3_QUIZ.md` for commands and local persistence details.

Phase 4 learning workflow is available. See `docs/phases/PHASE4_LEARNING.md` for profile, wordbook, review, and summary commands.

Phase 5 planning workflow is available. See `docs/phases/PHASE5_PLANNER.md` for plan, task, and progress commands.


Phase 6 reminder and Feishu card workflow is available. See docs/phases/PHASE6_REMINDERS_CARDS.md for commands, local configuration, and callback setup.


Phase 7 question types and open-answer grading are available. See docs/phases/PHASE7_QUESTION_TYPES.md for commands and grading behavior.


Phase 8 adaptive wrong-question review is available. See docs/phases/PHASE8_ADAPTIVE_REVIEW.md for commands and persistence details.



Phase 9 adaptive quiz difficulty is available. See docs/phases/PHASE9_ADAPTIVE_DIFFICULTY.md for commands and selection rules.



Phase 10 RAG reading comprehension and Japanese writing feedback are available. See docs/phases/PHASE10_READING_WRITING.md for commands and storage details.

## Phase 11：图片 OCR 与作业批改

机器人可在飞书私聊中直接接收图片作业。图片仅在内存中从飞书下载并传给本地 Ollama 视觉模型分析；项目不会将原图保存到本地数据库。SQLite 只保存 OCR 文字、批改结果和检索到的学习资料标签。

首次使用前请安装本地视觉模型：

```powershell
ollama pull qwen2.5vl:3b
```

也可以在首次初始化时一并安装：

```powershell
.\scripts\bootstrap.ps1 -InstallVisionModel
```

然后重启服务：

```powershell
.\scripts\run.ps1
```

在飞书中私聊机器人并直接发送一张清晰、完整的日语/英语/中文作业图片。机器人会返回：

- 可辨识的 OCR 文字；
- 逐题题干与识别到的作答；
- 对错、无法确认或未作答标记；
- 参考答案/修改建议与中文讲解；
- 仅当 OCR 文本确实检索到本地知识库时才显示“相关学习资料（供复习）”。

建议单张图片不超过 10 MB（可通过 `MAX_IMAGE_BYTES` 调整），避免图片过暗、倾斜、裁掉题号或把多页内容塞入同一张图。手写内容不清楚时，机器人会明确标记“无法确认”，不会猜答案。

## Phase 12：联网检索兜底与可信来源

智能体会先检索本地 RAG 知识库。当本地未找到足够相关的资料，且问题属于单词、语法、用法、翻译或文化等知识问答时，可以请求你同意后联网搜索。

默认是关闭状态。请选择一种提供方并在 `.env` 中配置：

```dotenv
WEB_SEARCH_ENABLED=true
WEB_SEARCH_MODE=ask
WEB_SEARCH_PROVIDER=tavily
TAVILY_API_KEY=你的_Tavily_API_Key
```

或者使用自建 SearXNG 服务：

```dotenv
WEB_SEARCH_ENABLED=true
WEB_SEARCH_MODE=ask
WEB_SEARCH_PROVIDER=searxng
SEARXNG_BASE_URL=http://127.0.0.1:8080
```

`ask` 表示当本地 RAG 不足时，机器人会先请你确认；`always` 表示对符合知识问答特征的问题自动联网。联网查询只使用 `WEB_TRUSTED_DOMAINS` 中匹配的网站，返回时会单独显示“联网参考资料”。

飞书使用方式：

```text
你：ている的用法
机器人：本地知识库未找到足够相关的资料。如需要联网查询，请回复：联网查
你：联网查
```

也可以立即查询：

```text
联网查 日语 ている 使い方
/web 日语 ている 使い方
```

发送 `联网状态` 或 `/web status` 可查看配置状态。联网结果不会自动写入本地 RAG 知识库。

## Phase 13：日语文字会话教练

日语会话教练是纯文字功能，不需额外下载语音模型。在飞书私聊中发送：

```text
开始日语会话 N4 便利店购物
```

也可以指定场景、级别和纠错方式：

```text
开始日语会话 N3 日语面试 严格纠错
开始日语会话 N5 旅行问路 少纠错
```

支持的纠错策略：

- 默认：关键纠错，每轮只提示 1～2 个重要问题。
- `严格纠错`：每轮纠正清楚的错误。
- `少纠错`：优先保持会话流畅，只纠正影响理解的问题。

会话中发送：

```text
会话状态
结束日语会话
会话记录
```

结束时，机器人会给出场景、轮次、你用得好的地方、需要改进的重点、可复习词汇和下次练习建议。会话状态和总结保存在本地 SQLite；回复仍为纯文本。

## 知识库结构化标签与 RAG 质量

导入知识库文件时，系统会从文件名、文档文本、课次标记等信息中自动推断标签：

```text
language      语言，ja / en / zh
course        教材或课程
level         N5～N1、初级、中级等
lesson        第 X 课
content_type  grammar / vocabulary / reading / writing / exercise
topics        例如 〜ている
```

如果自动推断不准确，可以在 `POST /knowledge/import` 时传入手动标签。对同一文件再次导入会覆盖标签并重建对应向量。

```json
{
  "relative_path": "japanese/minna-lesson-6.pdf",
  "tags": {
    "language": "ja",
    "course": "新版中日交流标准日本语初级上",
    "level": "N5",
    "lesson": "第 6 课",
    "content_type": "grammar",
    "topics": ["〜ている"]
  }
}
```

检索时，如果问题中包含“日语 N5 第 6 课 语法”等条件，系统会优先过滤相同语言、级别、课次和类型的片段；无匹配时才回退到普通语义检索。回复中的本地参考资料会尽量显示“第 X 课”和页码。

已经导入的旧资料不含新的向量标签。修改后请重新导入一次所有知识库文件：

```text
POST /knowledge/import-all
```

## 单词本自动收集与错误知识点沉淀

当你用“X 是什么意思”、“X 怎么读”等方式提问日语汉字、片假名、外来语或英单词时，机器人会在解答后请你确认：

```text
要把“余裕”加入单词本吗？
回复：加入单词  或  不加入单词
```

单词在你确认前不会写入单词本。当前只保存最新的一个待确认单词，新提问会覆盖旧候选词。

错误知识点会自动从以下渠道沉淀到本地 SQLite：

- 测验答错的知识点；
- 作文批改中有明确证据的语法或词汇问题；
- 日语会话结束总结中明确的弱项；
- 图片作业批改中被确认为错误的题目标签；
- 你主动说明“我总是分不清 に 和 で”这类弱项。

查看累积的错误知识点：

```text
错误知识点
```

或：

```text
/insights
```

你也可以继续使用“我的薄弱点”或 `/weak` 查看由掌握度计算得出的薄弱知识点。



## Current project organization

The project is now organized as follows:

- `src/tutor_agent/`: application code
- `tests/`: unit and integration tests
- `scripts/`: Windows bootstrap, run and verification scripts
- `docs/`: architecture, operations, project status and phase documents
- `data/`: local SQLite, RAG source files and Qdrant index

Read `docs/PROJECT_STATUS.md` for the current feature list and `docs/OPERATIONS.md` for local maintenance. Run `.\scripts\verify.ps1` after code changes.
