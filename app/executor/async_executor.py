# app/executor/async_executor.py
import asyncio
import redis
import json
from typing import Dict, Any
import hashlib

class AsyncAnalysisExecutor:
    """异步执行器 + Redis缓存"""
    
    def __init__(self, redis_url="redis://localhost:6379"):
        self.redis = redis.from_url(redis_url)
        self.active_tasks = {}
    
    def _get_cache_key(self, session_id: str, question: str) -> str:
        """生成缓存键"""
        content = f"{session_id}:{question}"
        return f"analysis:{hashlib.md5(content.encode()).hexdigest()}"
    
    async def execute_with_cache(self, session_id: str, question: str, 
                                  analysis_func, ttl=3600):
        """带缓存的执行"""
        cache_key = self._get_cache_key(session_id, question)
        
        # 检查缓存
        cached = self.redis.get(cache_key)
        if cached:
            return json.loads(cached)
        
        # 执行分析
        result = await analysis_func()
        
        # 存入缓存
        self.redis.setex(cache_key, ttl, json.dumps(result))
        
        return result
    
    async def execute_batch(self, sessions: list, questions: list):
        """批量执行多个分析"""
        tasks = []
        for session_id, question in zip(sessions, questions):
            task = asyncio.create_task(
                self.execute_with_cache(session_id, question, lambda: None)
            )
            tasks.append(task)
        
        return await asyncio.gather(*tasks)