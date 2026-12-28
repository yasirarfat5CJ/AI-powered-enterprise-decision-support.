import os
import re
import sys
import uuid
import json
import urllib
from pathlib import Path
from dotenv import load_dotenv
import streamlit as st
import pandas as pd
from sqlalchemy import create_engine, text
from langchain_core.messages import HumanMessage, ToolMessage

# ==========================================
# 1. IMMEDIATE PATH & ENVIRONMENT RESOLUTION
# ==========================================
script_dir = Path(__file__).resolve().parent  # points to src/
project_root = script_dir.parent              # climbs to project root

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

load_dotenv(project_root / ".env")

# Import the compiled graph and tools list dynamically
from src.orchestrator import FALLBACK_MODEL_NAME, PRIMARY_MODEL_NAME, fde_agent
from src.demo_shipments import high_risk_products

# ==========================================
# 2. SQL CREDENTIALS MAPPING FROM .ENV
# ==========================================
db_host = os.getenv("SQL_SERVER_HOST", "localhost")
db_port = os.getenv("SQL_SERVER_PORT", "1433")
db_user = os.getenv("SQL_AGENT_USER", "USR_FDE_RO")
db_password = os.getenv("SQL_AGENT_PASSWORD")

# Engine for the Agent to write logs using its standard credentials
connection_string = (
    f"DRIVER={{ODBC Driver 18 for SQL Server}};"
    f"SERVER={db_host},{db_port};"
    f"DATABASE=master;"
    f"UID={db_user};"
    f"PWD={db_password};"
    f"Encrypt=no;"
    f"TrustServerCertificate=yes;"
)

log_params = urllib.parse.quote_plus(connection_string)

log_engine = create_engine(f"mssql+pyodbc:///?odbc_connect={log_params}")

def write_audit_log(session_id, node_name, tool_name, content):
    """Silently writes agent execution traces to the SQL audit table using agent permissions."""
    try:
        with log_engine.connect() as conn:
            conn.execute(text("""
                INSERT INTO FDE_VIEWS.AgentAuditLog (SessionID, NodeExecuted, ToolName, Content)
                VALUES (:session_id, :node_name, :tool_name, :content)
            """), {
                "session_id": session_id,
                "node_name": node_name,
                "tool_name": tool_name,
                "content": content
            })
            conn.commit()
    except Exception as e:
        print(f"Audit Log Failed (Silent): {e}")

# ==========================================
# 3. PAGE CONFIGURATION & ENTERPRISE THEME
# ==========================================
st.set_page_config(
    page_title="FDE Supply Chain Dispatch Console",
    page_icon="🧊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp { background-color: #0B0E14; color: #E2E8F0; }
    div[data-testid="stSidebar"] { background-color: #111622; border-right: 1px solid #1E293B; }
    .stMarkdown code { background-color: #1E293B !important; color: #38BDF8 !important; }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 4. MULTI-USER STATE & THREAD MANAGEMENT
# ==========================================
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "ui_messages" not in st.session_state:
    st.session_state.ui_messages = []

DISPATCH_MODE = "🧊 Dispatch Console"
INCIDENT_MODE = "Incident Inbox"


def ask_about_shipment(shipment_id: str, replay_at: str) -> None:
    st.session_state.system_mode = DISPATCH_MODE
    st.session_state.dispatch_shipment_id = shipment_id
    st.session_state.dispatch_replay_at = replay_at
    st.session_state.dispatch_question = f"What is the risk to the product in {shipment_id}, and what should I do next?"


def open_incident(shipment_id: str) -> None:
    st.session_state.system_mode = INCIDENT_MODE
    st.session_state.inbox_shipment = shipment_id


def select_shipment_from_question() -> None:
    question = st.session_state.get("dispatch_question") or ""
    if match := re.search(r"\bDEMO-\d+\b", question, re.IGNORECASE):
        st.session_state.dispatch_shipment_id = match[0].upper()


def clear_shipment_context() -> None:
    st.session_state.pop("dispatch_shipment_id", None)
    st.session_state.pop("dispatch_replay_at", None)
    st.session_state.dispatch_question = ""

# ==========================================
# 5. SIDEBAR NAVIGATION & METADATA
# ==========================================
with st.sidebar:
    st.image(str(script_dir / "image_L25X5q.png") if (script_dir / "image_L25X5q.png").exists() else "https://cdn-icons-png.flaticon.com/512/2830/2830305.png", width=65)
    st.title("FDE Command Center")
    
    app_mode = st.radio(
        "System Mode", [DISPATCH_MODE, "🛡️ Security & Audit Logs", "🚚 Shipment Monitor", INCIDENT_MODE],
        key="system_mode",
    )
    
    st.markdown("---")
    st.caption(f"Session Token: `{st.session_state.thread_id[:8]}...`")
    reasoning_model = st.empty()
    reasoning_model.markdown(f"**Reasoning Architecture:** `{st.session_state.get('active_reasoner', PRIMARY_MODEL_NAME)}`")
    
    st.markdown("---")
    if st.button("🗑️ Purge Dispatch Workspace Session", use_container_width=True):
        st.session_state.ui_messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.pop("active_reasoner", None)
        clear_shipment_context()
        st.rerun()

# ==========================================
# 6. VIEW ROUTING (DISPATCH VS AUDIT)
# ==========================================

if app_mode == DISPATCH_MODE:
    # ------------------------------------------
    # TAB 1: CHAT UI & AGENT EXECUTION
    # ------------------------------------------
    st.title("Cold-Chain Incident Control Dashboard")
    st.caption("Production Data Engineering Pipeline • Real-Time Decision Optimization Platform")

    shipment_id = st.session_state.get("dispatch_shipment_id")
    replay_at = st.session_state.get("dispatch_replay_at")
    fleet_thread_id = st.session_state.thread_id
    chat_thread_id = fleet_thread_id
    if shipment_id:
        chat_thread_id = f"{fleet_thread_id}:demo:{shipment_id}"
        context = f"Chat context · Demo shipment {shipment_id}"
        if replay_at:
            chat_thread_id = f"{chat_thread_id}:{replay_at}"
            replay_label = pd.Timestamp(replay_at).strftime("%d %b %Y, %H:%M UTC")
            context = f"{context} · Replay as of {replay_label}"
        st.caption(context)
        st.button("Return to fleet chat", on_click=clear_shipment_context)

    for entry in st.session_state.ui_messages:
        if entry.get("thread_id", fleet_thread_id) != chat_thread_id:
            continue
        with st.chat_message(entry["role"], avatar="👤" if entry["role"] == "user" else "🤖"):
            if "traces" in entry:
                for trace in entry["traces"]:
                    if trace["type"] == "tool_input":
                        st.markdown(f"**⚡ Intent Recognized:** `{trace['name']}`")
                        with st.expander(f"📥 View Generated Input ({trace['name']})", expanded=False):
                            st.json(trace["args"])
                    elif trace["type"] == "tool_output":
                        with st.expander(f"📤 View Raw Output ({trace['name']})", expanded=False):
                            st.code(trace["content"], language="text")
            st.markdown(entry["content"])
            if entry.get("model"):
                st.caption(f"Reasoner · {entry['model']}")

    user_input = st.chat_input(
        f"Ask about {shipment_id}…" if shipment_id else "Query fleet telemetry, corridor updates, or compliance thresholds...",
        key="dispatch_question",
        on_submit=select_shipment_from_question,
    )
    if user_input and not shipment_id and re.fullmatch(
        r"(?:what|which|list|show)\s*(?:me\s+)?(?:are\s+)?(?:the\s+)?(?:demo\s+)?products?\s+(?:are\s+)?(?:at\s+)?high\s+(?:cargo\s+)?risk[?!.\s]*",
        user_input.strip(), re.IGNORECASE,
    ):
        summary = high_risk_products(st.session_state.get("last_shipment_replay"))
        for role, content in (("user", user_input), ("assistant", summary)):
            st.session_state.ui_messages.append({"role": role, "content": content, "thread_id": chat_thread_id})
            with st.chat_message(role):
                st.markdown(content)
    elif user_input:
        
        st.session_state.ui_messages.append({"role": "user", "content": user_input, "thread_id": chat_thread_id})
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_input)

        with st.chat_message("assistant", avatar="🤖"):
            final_response = ""
            current_traces = [] 
            answer_model = None
            model_unavailable = False
            
            graph_input = {"messages": [HumanMessage(content=user_input)]}
            if shipment_id:
                graph_input["demo_shipment_id"] = shipment_id
                if replay_at:
                    graph_input["demo_replay_at"] = replay_at

            with st.status("Reviewing demo shipment…" if shipment_id else "🧠 Initializing Core Reasoner Node...", expanded=True) as status:
                events = fde_agent.stream(
                    graph_input,
                    config={"configurable": {"thread_id": chat_thread_id}},
                    stream_mode="updates"
                )
                
                for event in events:
                    for node_name, node_state in event.items():
                        
                        if node_name == "reasoner":
                            latest_msg = node_state["messages"][-1]
                            model_name = latest_msg.response_metadata.get("fde_model")
                            if model_name:
                                if model_name == FALLBACK_MODEL_NAME and answer_model != FALLBACK_MODEL_NAME:
                                    st.info(f"{PRIMARY_MODEL_NAME} is unavailable. Using local Qwen3 for this question.")
                                answer_model = model_name
                                st.session_state.active_reasoner = model_name
                                reasoning_model.markdown(f"**Reasoning Architecture:** `{model_name}`")
                            model_unavailable = latest_msg.response_metadata.get("fde_unavailable", False)
                            
                            # A. Intercept Tool Call Requests (Inputs)
                            if hasattr(latest_msg, "tool_calls") and latest_msg.tool_calls:
                                status.update(label="🧠 Agent generated tool parameters...")
                                for tool_call in latest_msg.tool_calls:
                                    st.markdown(f"**⚡ Intent Recognized:** `{tool_call['name']}`")
                                    with st.expander(f"📥 View Generated Input ({tool_call['name']})", expanded=False):
                                        st.json(tool_call['args'])
                                    
                                    current_traces.append({
                                        "type": "tool_input",
                                        "name": tool_call['name'],
                                        "args": tool_call['args']
                                    })
                                    
                                    write_audit_log(
                                        session_id=st.session_state.thread_id,
                                        node_name="reasoner",
                                        tool_name=tool_call['name'],
                                        content=json.dumps(tool_call['args'])
                                    )
                            
                            # B. Intercept Final Generation
                            if latest_msg.content:
                                final_response = latest_msg.content
                                status.update(label="📝 Generating Operational Resolution Report...")
                                
                                if not shipment_id and not model_unavailable:
                                    write_audit_log(
                                        session_id=st.session_state.thread_id,
                                        node_name="reasoner_final",
                                        tool_name="LLM Text Synthesis",
                                        content=final_response
                                    )
                                
                        elif node_name == "tools":
                            status.update(label="🔧 Executing Enterprise Subsystem Tools...")
                            for msg in node_state.get("messages", []):
                                if isinstance(msg, ToolMessage):
                                    with st.expander(f"📤 View Raw Output ({msg.name})", expanded=False):
                                        st.code(msg.content, language="text")
                                        
                                    current_traces.append({
                                        "type": "tool_output",
                                        "name": msg.name,
                                        "content": msg.content
                                    })
                                    
                                    write_audit_log(
                                        session_id=st.session_state.thread_id,
                                        node_name="tools",
                                        tool_name=msg.name,
                                        content=msg.content
                                    )
                
                status.update(
                    label="Reasoner unavailable" if model_unavailable else "Incident Matrix Evaluation Complete",
                    state="error" if model_unavailable else "complete",
                    expanded=False,
                )
                
            if final_response:
                st.markdown(final_response)
                if answer_model:
                    st.caption(f"Reasoner · {answer_model}")
                st.session_state.ui_messages.append({
                    "role": "assistant",
                    "content": final_response,
                    "traces": current_traces,
                    "thread_id": chat_thread_id,
                    "model": answer_model,
                })
            else:
                error_fallback = "⚠️ Execution Timeout: System engine encountered an unresolved processing edge case."
                st.error(error_fallback)


elif app_mode == "🚚 Shipment Monitor":
    from src.shipment_monitor import render_shipment_monitor

    render_shipment_monitor(on_ask=ask_about_shipment, on_incident=open_incident)


elif app_mode == INCIDENT_MODE:
    from src.incident_inbox import render_incident_inbox

    render_incident_inbox()


elif app_mode == "🛡️ Security & Audit Logs":
    # ------------------------------------------
    # TAB 2: AUDIT LOG VIEWER (REQUIRES ADMIN CREDENTIALS FROM .ENV OR INPUT)
    # ------------------------------------------
    st.title("🛡️ Enterprise Agent Audit Trail")
    st.caption("Secure database inspection of FDE_VIEWS.AgentAuditLog")
    
    st.markdown("### Database Authorization Gate")
    st.markdown("Enter high-privilege administrative credentials (defined in `.env` as `SQL_ADMIN_USER`) to query audit logs.")
    
    with st.form("admin_auth_form"):
        col1, col2 = st.columns(2)
        with col1:
            input_user = st.text_input("Admin Username", value=os.getenv("SQL_ADMIN_USER", ""))
        with col2:
            input_pass = st.text_input("Admin Password", type="password", value="")
            
        submit_admin = st.form_submit_button("Authenticate & Load Logs", use_container_width=True)

    if submit_admin:
        expected_admin_user = os.getenv("SQL_ADMIN_USER")
        expected_admin_pass = os.getenv("SQL_ADMIN_PASSWORD")
        
        if input_user == expected_admin_user and input_pass == expected_admin_pass:
            try:
                # Build an isolated admin connection string for viewing data
                admin_params = urllib.parse.quote_plus(
                    "DRIVER={ODBC Driver 18 for SQL Server};"
                    f"SERVER={db_host},{db_port};"
                    "DATABASE=master;"
                    f"UID={input_user};"
                    f"PWD={input_pass};"
                    "Encrypt=no;"
                    "TrustServerCertificate=yes;"
                )
                admin_engine = create_engine(f"mssql+pyodbc:///?odbc_connect={admin_params}")
                
                with admin_engine.connect() as conn:
                    query = """
                        SELECT LogID, Timestamp, SessionID, NodeExecuted, ToolName, Content 
                        FROM FDE_VIEWS.AgentAuditLog 
                        ORDER BY Timestamp DESC
                    """
                    df = pd.read_sql(query, conn)
                
                st.success("✅ Authenticated successfully as Admin.")
                
                if not df.empty:
                    st.dataframe(
                        df,
                        column_config={
                            "LogID": st.column_config.NumberColumn("ID", format="%d"),
                            "Timestamp": st.column_config.DatetimeColumn("Execution Time", format="DD/MM/YYYY-h:mm a"),
                            "SessionID": "Session Token",
                            "NodeExecuted": "Graph Node",
                            "ToolName": "Tool Triggered",
                            "Content": "Raw Payload Data"
                        },
                        hide_index=True,
                        use_container_width=True,
                        height=600
                    )
                else:
                    st.info("No audit logs found in the database. Run a query in the Dispatch Console first.")
                    
            except Exception as e:
                st.error(f"Database Query Failed: {e}")
        else:
            st.error("❌ Invalid Administrator Credentials.")
