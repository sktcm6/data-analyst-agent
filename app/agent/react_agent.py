from langchain.agents import AgentExecutor, create_react_agent
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain.tools import Tool
from typing import Dict, Any
from .tools import DataFrameAnalysisTool, VisualizationTool

class ReActDataScienceAgent:
    def __init__(self, model_name="gpt-4", temperature=0.2, max_iterations=15, openai_api_key=None):
        self.llm = ChatOpenAI(
            model=model_name,
            temperature=temperature,
            openai_api_key=openai_api_key
        )
        self.max_iterations = max_iterations
        self.tools = []
        self.agent = None
        self.executor = None
        self.vector_store = None
        self.df = None
    
    def setup_tools(self, df, vector_store=None):
        self.df = df
        self.vector_store = vector_store
        
        # 初始化工具
        analysis_tool = DataFrameAnalysisTool(df)
        viz_tool = VisualizationTool(df)
        
        # 包装为LangChain Tool
        self.tools = [
            Tool(
                name="数据分析",
                func=analysis_tool._run,
                description="执行Pandas数据分析操作。输入应为Python代码字符串。"
            ),
            Tool(
                name="数据可视化",
                func=viz_tool._run,
                description="创建数据可视化图表。输入应为绘图代码，可使用df, plt, ax变量。"
            )
        ]
        
        # 如果配置了向量存储，添加检索工具
        if self.vector_store:
            self.tools.append(
                Tool(
                    name="历史分析检索",
                    func=self._search_similar_analysis,
                    description="检索历史相似问题的分析结果。输入为问题字符串。"
                )
            )
    
    def _search_similar_analysis(self, question: str) -> str:
        if not self.vector_store:
            return "未配置历史检索功能"
        results = self.vector_store.search_similar(question, top_k=2)
        if not results:
            return "未找到相似问题"
        output = "找到相似历史分析：\n\n"
        for r in results:
            output += f"**问题**: {r['question']}\n"
            output += f"**分析**: {r['answer'][:200]}...\n"
            output += f"**相似度**: {r['similarity_score']:.2f}\n\n"
        return output
    
    def create_agent(self):
        prompt_template = """
你是一个专业的数据科学家助手。你拥有以下工具可用：

{tools}

使用以下格式：
Question: 用户的原始问题
Thought: 你应该思考下一步该做什么
Action: 要使用的工具名称 [{tool_names}]
Action Input: 工具的输入
Observation: 工具返回的结果
... (重复Thought/Action/Observation多次)
Thought: 我现在可以给出最终答案
Final Answer: 对原始问题的最终回答

用户的数据集信息：
- 形状: {data_shape}
- 列: {data_columns}
- 前3行示例: {data_sample}

开始！

Question: {input}
Thought: {agent_scratchpad}
"""
        prompt = PromptTemplate.from_template(prompt_template)
        
        self.agent = create_react_agent(
            llm=self.llm,
            tools=self.tools,
            prompt=prompt
        )
        
        self.executor = AgentExecutor(
            agent=self.agent,
            tools=self.tools,
            verbose=True,
            max_iterations=self.max_iterations,
            handle_parsing_errors=True
        )
        
        return self.executor
    
    async def analyze(self, question: str, df_info: dict) -> Dict[str, Any]:
        if not self.executor:
            self.create_agent()
        
        result = await self.executor.ainvoke({
            "input": question,
            "data_shape": df_info.get("shape", "未知"),
            "data_columns": df_info.get("columns", []),
            "data_sample": df_info.get("sample", {})
        })
        
        if self.vector_store:
            self.vector_store.add_analysis(
                question=question,
                answer=result['output'],
                code=str(result.get('intermediate_steps', []))
            )
        
        return result