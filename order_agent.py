import os
import time
import random
from typing import Dict, Tuple, Any
from datetime import datetime, timedelta
from functools import wraps

# 尝试导入必要的库，如果缺少则提示
try:
    from pydantic import BaseModel, Field, ValidationError
    from langchain_core.tools import tool
    from langchain_core.messages import HumanMessage, SystemMessage
    from langgraph.prebuilt import create_react_agent
    from langchain_openai import ChatOpenAI
    from tenacity import retry, stop_after_attempt, wait_fixed, retry_if_exception_type
except ImportError as e:
    print(f"缺少必要的库: {e}")
    print("请运行: pip install langchain langchain-openai langgraph pydantic tenacity")
    exit(1)

# ==========================================
# 1. 简单的内存 TTL 缓存装饰器
# ==========================================
def ttl_cache(seconds: int):
    """
    一个简单的基于内存的 TTL (Time-To-Live) 缓存装饰器。
    注意：这不是生产级缓存（无最大容量限制，非线程安全），但足以满足 Demo 需求。
    """
    cache: Dict[str, Tuple[Any, datetime]] = {}

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # 生成缓存键 (简单地使用参数字符串)
            key = str(args) + str(kwargs)
            now = datetime.now()
            
            # 检查缓存是否命中且未过期
            if key in cache:
                result, timestamp = cache[key]
                if now - timestamp < timedelta(seconds=seconds):
                    print(f"\n[Cache] 命中缓存: {key}")
                    return result
            
            # 执行函数并更新缓存
            result = func(*args, **kwargs)
            cache[key] = (result, now)
            return result
        return wrapper
    return decorator

# ==========================================
# 2. 定义输入模型 (参数校验)
# ==========================================
class OrderQueryInput(BaseModel):
    order_id: str = Field(
        ..., 
        description="订单号，必须由10到12位数字组成", 
        pattern=r"^\d{10,12}$"
    )

# ==========================================
# 3. 核心业务逻辑 (带重试和缓存)
# ==========================================

# 模拟数据库
MOCK_DB = {
    "1234567890": "状态：已发货 | 当前位置：北京市朝阳区配送站 | 预计送达：2023-12-18",
    "9876543210": "状态：待付款 | 提示：请在 24 小时内完成支付",
    "1122334455": "状态：已签收 | 签收人：本人 | 签收时间：2023-12-15 14:30"
}

@retry(
    stop=stop_after_attempt(3), 
    wait=wait_fixed(1),
    retry=retry_if_exception_type(ConnectionError),
    reraise=True # 让异常抛出，以便在 Tool 层面捕获或让 Agent 处理
)
@ttl_cache(seconds=300) # 缓存 5 分钟 (300秒)
def _fetch_order_data(order_id: str) -> str:
    """实际执行查询的函数，包含重试和缓存逻辑"""
    
    print(f"\n[System] 正在连接数据库查询订单 {order_id} ...")
    
    # 模拟随机网络故障 (30% 概率)
    if random.random() < 0.3:
        print(f"[System] ! 模拟网络连接超时，准备重试...")
        raise ConnectionError("网络连接超时")
    
    # 模拟查询延迟
    time.sleep(0.5)
    
    if order_id in MOCK_DB:
        return MOCK_DB[order_id]
    else:
        return "未找到该订单信息，请检查订单号是否正确。"

# ==========================================
# 4. 定义 LangChain 工具
# ==========================================
@tool(args_schema=OrderQueryInput)
def query_order(order_id: str) -> str:
    """
    根据订单号查询订单状态和物流信息。
    如果查询失败，系统会自动重试。
    """
    try:
        return _fetch_order_data(order_id)
    except ConnectionError:
        return "系统繁忙：经过多次尝试仍无法连接到订单数据库，请稍后再试。"
    except Exception as e:
        return f"查询出错: {str(e)}"

# ==========================================
# 5. 主程序与 Agent 构建
# ==========================================
def build_agent():
    # 配置 API Key
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        # 尝试从本地 DsKey 文件读取
        try:
            key_path = os.path.join(os.path.dirname(__file__), 'DsKey')
            if os.path.exists(key_path):
                with open(key_path, 'r') as f:
                    file_key = f.read().strip()
                    if file_key:
                        print(f"[System] 已从 {key_path} 加载 API Key")
                        api_key = file_key
        except Exception as e:
            print(f"[System] 读取 DsKey 文件失败: {e}")

    if not api_key:
        print("\n未检测到 OPENAI_API_KEY 环境变量，也未找到 DsKey 文件。")
        # 尝试使用 DeepSeek 作为替代 (如果用户有)
        # 这里为了通用性，我们提示用户输入
        api_key = input("请输入您的 OpenAI (或兼容接口) API Key: ").strip()
        if not api_key:
            print("必须提供 API Key 才能运行 Agent。")
            return
    
    # 设置环境变量，供 LangChain 使用
    os.environ["OPENAI_API_KEY"] = api_key

    # 配置 Base URL (可选，方便使用 DeepSeek 等兼容 OpenAI 协议的模型)
    base_url = os.environ.get("OPENAI_API_BASE")
    if not base_url:
        # 默认尝试使用 DeepSeek 的官方 API 地址，因为我们优先支持它
        default_base = "https://api.deepseek.com"
        print(f"\n[System] 未设置 OPENAI_API_BASE，默认使用 DeepSeek API: {default_base}")
        base_url = default_base
    
    # 初始化 LLM
    # 优先使用 deepseek-chat
    default_model = "deepseek-chat"
    if __name__ == "__main__":
        model_name = input(f"\n请输入模型名称 (默认 {default_model}): ").strip() or default_model
    else:
        model_name = default_model
    
    try:
        llm = ChatOpenAI(
            model=model_name, 
            temperature=0,
            base_url=base_url if base_url else None
        )
    except Exception as e:
        print(f"LLM 初始化失败: {e}")
        return None

    # 创建 Agent
    tools = [query_order]
    
    # 使用 LangGraph 预构建的 ReACT Agent
    agent_executor = create_react_agent(llm, tools)
    return agent_executor

def main():
    print("=== 智能订单查询 Agent Demo ===")
    
    agent_executor = build_agent()
    if not agent_executor:
        return

    print("\n=== Agent 已就绪。您可以输入 'q' 退出 ===")
    print("测试指令示例：")
    print("1. 查一下订单1234567890 (正常查询)")
    print("2. 查订单 123 (格式错误)")
    print("3. 查一下订单1234567890 (测试缓存)")

    while True:
        user_input = input("\n用户: ").strip()
        if user_input.lower() in ['q', 'quit', 'exit']:
            break
        
        if not user_input:
            continue

        print("-" * 50)
        try:
            # 执行 Agent
            # stream_mode="values" 会返回每一步的消息状态
            events = agent_executor.stream(
                {"messages": [HumanMessage(content=user_input)]},
                stream_mode="values"
            )
            
            for event in events:
                # 获取最后一条消息
                last_message = event["messages"][-1]
                
                # 如果是 AI 的回复
                if last_message.type == "ai":
                    # 检查是否有工具调用
                    if last_message.tool_calls:
                        print(f"[Agent] 决定调用工具: {last_message.tool_calls[0]['name']}")
                        print(f"        参数: {last_message.tool_calls[0]['args']}")
                    else:
                        print(f"[Agent] 回复: {last_message.content}")
                
                # 如果是工具的输出
                elif last_message.type == "tool":
                    print(f"[Tool] 工具输出: {last_message.content}")
                    
        except ValidationError as e:
            # 虽然 Pydantic 错误通常在 Tool 内部被处理，但如果在 Agent 层面抛出
            print(f"[System Error] 参数校验失败: {e}")
        except Exception as e:
            print(f"[System Error] 发生错误: {e}")

if __name__ == "__main__":
    main()
