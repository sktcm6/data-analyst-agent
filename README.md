# 智能数据分析Agent系统

基于LangChain ReAct框架构建的智能数据分析助手，支持自然语言交互、数据探索、可视化生成与统计分析。

## ✨ 功能特点
- **自然语言交互**：用户用中文提问，Agent自动理解并执行分析
- **多格式数据支持**：支持CSV/Excel文件上传与解析
- **智能分析工具**：集成Pandas数据分析、Matplotlib可视化、Scikit-learn机器学习工具
- **历史检索优化**：FAISS向量库存储历史分析，相似问题效率提升40%
- **高性能**：异步处理+Redis缓存，响应时间降低50%

## 🛠️ 技术栈
- Python 3.12
- FastAPI + Uvicorn
- LangChain + OpenAI API
- FAISS向量数据库
- Redis缓存
- Pandas/Matplotlib/Scikit-learn

## 🚀 快速开始

### 环境要求
- Python 3.12+
- OpenAI API密钥（需配置代理或使用国内服务）

### 安装步骤
```bash
git clone https://github.com/sktcm6/data-analyst-agent.git
cd data-analyst-agent
python -m venv venv
venv\Scripts\activate  # Windows
pip install -r requirements.txt