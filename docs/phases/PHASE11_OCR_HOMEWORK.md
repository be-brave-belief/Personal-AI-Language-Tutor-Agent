# Phase 11：图片 OCR 与作业批改

## 功能

- 飞书机器人仅接收私聊图片消息；群聊及其他消息类型忽略。
- 通过飞书消息资源接口把图片下载到内存，不落地保存原图。
- 使用本地 Ollama `qwen2.5vl:3b` 进行 OCR、题目结构识别和语言作业批改。
- 无法辨识的手写内容标记为“无法确认”，不会编造答案。
- OCR 文字用于查询本地 RAG；只有实际匹配时，回复才附“相关学习资料（供复习）”。
- SQLite 保存 OCR 文字、结构化批改结果、来源标签和时间；不保存图片二进制。

## 启用

```powershell
ollama pull qwen2.5vl:3b
.\scripts\run.ps1
```

或在初始化时：

```powershell
.\scripts\bootstrap.ps1 -InstallVisionModel
```

## 验收

1. `http://127.0.0.1:8000/health` 的 `vision.model_available` 为 `true`。
2. 在飞书私聊发送清晰的日语作业图片。
3. 回复包含 OCR、逐题反馈和讲解。
4. 有知识库匹配时显示相关学习资料；没有匹配时不显示来源。
5. 图片本体不会出现在项目目录或 SQLite 数据库中。
