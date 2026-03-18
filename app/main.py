from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import pandas as pd
import os
import uuid
from typing import Optional

from app.agent.react_agent import ReActDataScienceAgent
from app.agent.vector_store import AnalysisVectorStore
from app.agent.data_loader import DataLoader
import config

app = FastAPI(title="智能数据分析Agent")

# 挂载静态文件
static_dir = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=static_dir), name="static")

# 全局组件
data_loader = DataLoader(upload_dir=config.UPLOAD_DIR)
vector_store = None  # 暂时禁用，可改为 AnalysisVectorStore(config.FAISS_INDEX_PATH) 如果启用
active_sessions = {}

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    session_id = str(uuid.uuid4())
    file_ext = file.filename.split('.')[-1].lower()
    
    # 保存文件
    save_path = os.path.join(config.UPLOAD_DIR, f"{session_id}_{file.filename}")
    os.makedirs(config.UPLOAD_DIR, exist_ok=True)
    
    content = await file.read()
    with open(save_path, "wb") as f:
        f.write(content)
    
    try:
        if file_ext == 'csv':
            df = data_loader.load_csv(save_path)
        elif file_ext in ['xlsx', 'xls']:
            df = data_loader.load_excel(save_path)
        else:
            raise HTTPException(status_code=400, detail="不支持的文件格式")
        
        summary = data_loader.get_data_summary(df)
        
        # 创建Agent（注意：需要设置OpenAI API Key，可以从环境变量读取）
        api_key = config.OPENAI_API_KEY
        if not api_key:
            raise HTTPException(status_code=500, detail="未设置OPENAI_API_KEY")
        
        agent = ReActDataScienceAgent(openai_api_key=api_key)
        # 暂时不传vector_store
        agent.setup_tools(df, vector_store=None)
        
        active_sessions[session_id] = {
            'agent': agent,
            'df': df,
            'summary': summary,
            'file_name': file.filename
        }
        
        return {
            'session_id': session_id,
            'summary': summary,
            'message': '文件上传成功，可以开始分析'
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"处理文件失败: {str(e)}")

@app.post("/analyze/{session_id}")
async def analyze(session_id: str, request: dict):
    if session_id not in active_sessions:
        raise HTTPException(status_code=404, detail="会话不存在")
    
    session = active_sessions[session_id]
    question = request.get('question')
    if not question:
        raise HTTPException(status_code=400, detail="请提供问题")
    
    try:
        result = await session['agent'].analyze(question, session['summary'])
        return {
            'session_id': session_id,
            'question': question,
            'answer': result['output'],
            'intermediate_steps': result.get('intermediate_steps', [])
        }
    except Exception as e:
        import traceback
        # 打印完整堆栈到终端
        traceback.print_exc()
        # 返回错误信息（开发环境可暴露细节）
        raise HTTPException(status_code=500, detail=f"分析失败: {str(e)}\n{traceback.format_exc()}")

@app.get("/history")
async def get_history(question: Optional[str] = None):
    # 暂时返回空
    return {"results": []}

@app.on_event("shutdown")
def cleanup():
    import shutil
    shutil.rmtree(config.UPLOAD_DIR, ignore_errors=True)