import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from typing import Annotated, NotRequired, TypedDict

import httpx
import openai
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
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

coarena_api_key = os.getenv("COARENA_API_KEY", "").strip()
AGENT_LLM_SETTING = os.getenv("Agent_llm", "").strip().upper() or ("COARENA" if coarena_api_key else "OLLAMA")
COARENA_MODEL_ID = "gpt-6-2-sol"
PRIMARY_MODEL_NAME = {
    "OPENAI": "GPT-4o (OpenAI)",
    "COARENA": "GPT-6.2 Sol (CoArena)",
    "DEEPSEEK": "DeepSeek V4 Flash",
}.get(AGENT_LLM_SETTING, "Qwen3 (Ollama)")
FALLBACK_MODEL_NAME = "Qwen3 (Ollama fallback)"
fallback_llm = None
ollama_errors = ()
if AGENT_LLM_SETTING not in {"OPENAI", "DEEPSEEK"}:
    try:
        from langchain_ollama import ChatOllama
        from ollama import ResponseError as OllamaResponseError
    except ModuleNotFoundError as error:
        if error.name not in {"ollama", "langchain_ollama"}:
            raise
        ChatOllama = None
    else:
        ollama_errors = (OllamaResponseError,)

if AGENT_LLM_SETTING == "OPENAI":
    print("🤖 Brain Mode: Utilizing Cloud OpenAI Reasoner (gpt-4o)...")
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

elif AGENT_LLM_SETTING == "COARENA":
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(
        model=COARENA_MODEL_ID,
        base_url="https://coarena.ai/api/v1",
        api_key=coarena_api_key,
        timeout=60.0,
        max_retries=0,
    ) if coarena_api_key else None
    if ChatOllama is not None:
        fallback_llm = ChatOllama(
            model="qwen3:latest",
            temperature=0,
            reasoning=False,
            num_predict=2048,
            # Local CPU inference can take several minutes to load a model and process a long prompt.
            client_kwargs={"timeout": httpx.Timeout(300.0, connect=5.0)},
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
    llm = ChatOllama(model="qwen3:latest", temperature=0, num_predict=1024) if ChatOllama else None

fde_tools = [query_telemetry_db, fetch_corridor_conditions, search_compliance_sop]
llm_with_tools = llm.bind_tools(fde_tools) if llm is not None else None
fallback_with_tools = fallback_llm.bind_tools(fde_tools) if fallback_llm is not None else None


def invoke_reasoner(messages: list[BaseMessage], *, use_tools: bool) -> AIMessage:
    primary = llm_with_tools if use_tools else llm
    fallback = fallback_with_tools if use_tools else fallback_llm
    using_fallback = False

    if fallback is not None:
        # Keep one provider for the rest of a failed-over turn. Try CoArena again on the next question.
        for message in reversed(messages):
            if isinstance(message, HumanMessage):
                break
            if isinstance(message, AIMessage) and message.response_metadata.get("fde_model") == FALLBACK_MODEL_NAME:
                using_fallback = True
                break

    if not using_fallback and primary is not None:
        try:
            response = primary.invoke(messages)
        except (openai.APIConnectionError, openai.APIStatusError) as error:
            if AGENT_LLM_SETTING != "COARENA":
                raise
            if isinstance(error, openai.APIStatusError):
                status = error.status_code
                if status not in (401, 402, 403, 404, 408, 429) and not 500 <= status <= 599:
                    raise
            print(f"CoArena unavailable ({type(error).__name__}); switching to local Qwen3.")
        else:
            actual_model = response.response_metadata.get("model_name")
            display_name = PRIMARY_MODEL_NAME
            if AGENT_LLM_SETTING == "COARENA" and actual_model and actual_model != COARENA_MODEL_ID:
                display_name = f"{actual_model} (CoArena)"
            response.response_metadata["fde_model"] = display_name
            return response

    if fallback is None:
        if AGENT_LLM_SETTING == "COARENA" and coarena_api_key:
            message = f"{PRIMARY_MODEL_NAME} is unavailable. Local fallback requires Ollama."
        else:
            message = 'For cloud chat, set Agent_llm = "COARENA" and COARENA_API_KEY in Streamlit Secrets.'
        return AIMessage(content=message, response_metadata={"fde_model": "Unavailable", "fde_unavailable": True})

    try:
        response = fallback.invoke(messages)
    except (ConnectionError, httpx.HTTPError, *ollama_errors) as error:
        if isinstance(error, httpx.TimeoutException):
            detail = "Local Qwen3 timed out while processing the question."
        elif isinstance(error, (ConnectionError, httpx.ConnectError)):
            detail = "The app could not connect to the local Ollama service."
        elif isinstance(error, ollama_errors):
            detail = f"The Ollama service returned HTTP {error.status_code}."
        else:
            detail = f"Local Qwen3 request failed ({type(error).__name__})."
        print(detail)
        return AIMessage(
            content=f"{PRIMARY_MODEL_NAME} is unavailable. {detail} Please retry your question.",
            response_metadata={"fde_model": "Unavailable", "fde_unavailable": True},
        )
    response.response_metadata["fde_model"] = FALLBACK_MODEL_NAME
    return response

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
        response = invoke_reasoner([demo_instructions, *state["messages"]], use_tools=False)
        return {"messages": [response]}

    response = invoke_reasoner(state["messages"], use_tools=True)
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
