# RAG Web - 网页版 RAG 系统

基于 Flask 的 Web 版本，支持批量上传 PDF 和网页问答。

## 功能特性

- 📁 **批量上传**: 支持多文件同时上传
- 🔍 **向量库管理**: 网页端生成/清空向量库
- 💬 **网页问答**: 浏览器内直接提问
- 📊 **进度显示**: 上传和索引进度实时显示
- 🔧 **HyDE/Rerank 开关**: 网页端配置检索策略

## 安装依赖

```bash
pip install -r requirements.txt
```

## 启动服务

```bash
python app.py
```

然后访问 http://localhost:5000

## 使用流程

1. 打开网页，上传 PDF 文件（可多选）
2. 点击"生成向量库"建立索引
3. 在对话框中提问

## 项目结构

```
rag_web/
├── app.py              # Flask 主应用
├── rag_core.py         # RAG 核心逻辑（复用之前的代码）
├── templates/
│   └── index.html      # 网页界面
├── static/
│   ├── css/
│   │   └── style.css   # 样式
│   └── js/
│       └── app.js      # 前端逻辑
├── uploads/            # 上传文件存放
├── chroma_db/          # 向量数据库
└── requirements.txt
```
