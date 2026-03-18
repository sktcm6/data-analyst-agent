from langchain.tools import BaseTool
from pydantic import BaseModel, Field, PrivateAttr
from typing import Type, Optional, Any
import pandas as pd
import matplotlib.pyplot as plt
import io
import base64

class DataFrameAnalysisTool(BaseTool):
    """数据分析工具：执行Pandas操作"""
    name: str = "analyze_dataframe"
    description: str = "执行Pandas数据分析操作。输入应该是有效的Python代码字符串，可以使用df变量访问数据。示例: 'df.describe()' 或 'df.groupby(\"category\").mean()'"
    
    # 使用 PrivateAttr 存储 DataFrame，避免 Pydantic 干预
    _df: pd.DataFrame = PrivateAttr()
    
    def __init__(self, df: pd.DataFrame):
        super().__init__()
        self._df = df
    
    def _run(self, code: str) -> str:
        try:
            # 使用私有属性 _df
            result = eval(code, {"df": self._df, "pd": pd})
            return str(result)
        except Exception as e:
            return f"执行错误: {str(e)}"
    
    async def _arun(self, code: str) -> str:
        return self._run(code)

class VisualizationTool(BaseTool):
    """可视化工具：生成图表"""
    name: str = "create_visualization"
    description: str = "根据数据生成可视化图表，返回base64编码的图片。输入应为绘图代码，可使用df, plt, ax变量。"
    
    _df: pd.DataFrame = PrivateAttr()
    
    def __init__(self, df: pd.DataFrame):
        super().__init__()
        self._df = df
    
    def _run(self, plot_code: str) -> str:
        try:
            fig, ax = plt.subplots(figsize=(10, 6))
            # 将 _df 作为局部变量 df 传入执行环境
            exec(plot_code, {"df": self._df, "plt": plt, "ax": ax})
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
            buf.seek(0)
            img_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
            plt.close()
            return f"![可视化](data:image/png;base64,{img_base64})"
        except Exception as e:
            return f"绘图错误: {str(e)}"
    
    async def _arun(self, plot_code: str) -> str:
        return self._run(plot_code)

# 如果需要机器学习工具，可以稍后添加