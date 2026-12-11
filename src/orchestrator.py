import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from typing import Annotated, NotRequired, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

# ==========================================
# 1. SETUP & PATH RESOLUTION
# ==========================================
script_dir = Path(__file__).resolve().parent
project_root = script_dir.parents[0]

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.agent_tools import query_telemetry_db, fetch_corridor_conditions, search_compliance_sop
from src.demo_shipments import demo_shipment_context

load_dotenv(project_root / ".env")

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    demo_shipment_id: NotRequired[str]
    demo_replay_at: NotRequired[str]

# ==========================================
# 2. FACTORY INITIALIZATION: AGENT REASONER LLM
# ==========================================

AGENT_LLM_SETTING = os.getenv("Agent_llm", "OLLAMA").strip().upper()

if AGENT_LLM_SETTING == "OPENAI":
    print("🤖 Brain Mode: Utilizing Cloud OpenAI Reasoner (gpt-4o)...")
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

elif AGENT_LLM_SETTING == "COARENA":
    from langchain_openai import ChatOpenAI

    coarena_api_key = os.getenv("COARENA_API_KEY", "").strip()
    if not coarena_api_key:
        raise ValueError("Set COARENA_API_KEY in .env to use CoArena Ergo.")

    llm = ChatOpenAI(
        model="ergo-1-0",
        base_url="https://coarena.ai/api/v1",
        api_key=coarena_api_key,
    )

elif AGENT_LLM_SETTING == "DEEPSEEK":
    print("🐳 Brain Mode: Utilizing Flagship DeepSeek Cloud Reasoner (deepseek-v4-pro)...")
    from langchain_openai import ChatOpenAI
    
    # Fully updated to match 2026 DeepSeek API parameters and endpoint contracts
    llm = ChatOpenAI(
        model="deepseek-v4-flash",                           # deepseek-v4-flash, deepseek-v4-pro
        temperature=0,
        openai_api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url="https://api.deepseek.com",     # Fixed connection string url endpoint
        max_tokens=2048,                                   # Gives the deep reasoner plenty of output runway
        # extra_body={
        #     "thinking": {"type": "enabled"},              # Activates DeepSeek Deep-Thinking mode
        #     "reasoning_effort": "high"                     # Drives maximal reasoning depth for logic maps
        # }
    )

else:  # FALLBACK / DEFAULT RUNNER MODE
    print("🤗 Brain Mode: Local Ollama Activated. Binding Qwen 3...")
    from langchain_ollama  import ChatOllama
    llm = ChatOllama(model="qwen3:latest", temperature=0, num_predict=1024)

fde_tools = [query_telemetry_db, fetch_corridor_conditions, search_compliance_sop]
llm_with_tools = llm.bind_tools(fde_tools)

# ==========================================
# 3. GRAPH ARCHITECTURE ASSEMBLY
# ==========================================
def reasoning_node(state: AgentState):
    if shipment_id := state.get("demo_shipment_id"):
        context = demo_shipment_context(shipment_id, state.get("demo_replay_at"))
        if context is None:
            message = f"No readings for demo shipment {shipment_id} are available at this point in the replay."
            return {"messages": [AIMessage(content=message)]}

        demo_instructions = SystemMessage(content=(
            "Answer questions about the selected shipment using the synthetic historical records below. "
            "Label the answer as demo data. If a replay time is given, state it and use only readings available by then. "
            "Use the final reading for the latest values. The application calculates risk and supplies its reason. "
            "When explaining a risk classification or recommended action, lead with the exact product name, "
            "shipment ID, and vehicle ID. Explain what the risk means for that product on that vehicle by "
            "comparing the latest cargo temperature with its allowed range. "
            "Explain any temperature excursion as a cold-chain concern. Claims about spoilage or damage require evidence. "
            "Distinguish cargo risk and SOP actions from weather risk and demo weather guidance. "
            "Weather describes the last reported location at the supplied hourly UTC timestamp, not the remaining route. "
            "If weather risk is Unknown, say that matching historical data is unavailable. "
            "Cite only the SOP references supplied for the recommended actions. "
            "Say when information such as live status, ETA, or another shipment's details is unavailable.\n\n"
            f"Shipment data:\n{context}"
        ))
        response = llm.invoke([demo_instructions, *state["messages"]])
        return {"messages": [response]}

    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

print("⚙️ Compiling LangGraph FDE Orchestrator...")
graph_builder = StateGraph(AgentState)
graph_builder.add_node("reasoner", reasoning_node)
graph_builder.add_node("tools", ToolNode(fde_tools))

graph_builder.add_edge(START, "reasoner")
graph_builder.add_conditional_edges("reasoner", tools_condition)
graph_builder.add_edge("tools", "reasoner")

fde_agent = graph_builder.compile(checkpointer=MemorySaver())

# ==========================================
# 4. CHAT LOOP TESTING PANEL
# ==========================================
if __name__ == "__main__":
    print("\n" + "="*55)
    print("🚀 FDE Supply Chain Orchestrator State Machine Online")
    print(f"   Configured Execution: [LLM: {AGENT_LLM_SETTING}] -> [Embeddings: {os.getenv('Embeddings_model', 'LOCAL')}]")
    print("="*55 + "\n")
    
    # Load the business-structured system prompt from the external file
    prompt_path = project_root / "src" / "prompts" / "system.txt"
    try:
        with open(prompt_path, "r", encoding="utf-8") as f:
            system_instructions = f.read()
    except FileNotFoundError:
        print(f"Error: Could not find {prompt_path}")
        system_instructions = "You are a helpful AI assistant." # Basic fallback

    system_prompt = SystemMessage(content=system_instructions)
    
    thread_config = {"configurable": {"thread_id": "production_test_1"}}
    
    
    while True:
        user_input = input("\nDispatcher > ")
        if user_input.lower() in ['exit', 'quit']:
            break
            
        events = fde_agent.stream({"messages": [("user", user_input)]}, config=thread_config, stream_mode="updates")
        for event in events:
            for node_name, node_state in event.items():
                if node_name == "tools":
                    print("   [System] 🔄 Retrieving external data elements via ToolNode...")
                elif node_name == "reasoner":
                    latest_msg = node_state["messages"][-1]
                    if latest_msg.content:
                        print(f"\n🤖 FDE Agent:\n{latest_msg.content}")
