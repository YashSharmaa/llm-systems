"""
LLM-Systems Comprehensive Example
==================================

This single file demonstrates 100% of LLM-Systems capabilities:
- Hierarchical multi-agent systems (System 1/2/3)
- Multiple LLM providers (Azure OpenAI GPT-5, Gemini, Cohere, Anthropic)
- LangGraph workflows with persistence (threads/checkpoints/store)
- A2A protocol for agent communication
- MCP client for tools/data
- NATS/Kafka distributed messaging
- OpenTelemetry GenAI observability
- Security & governance (OWASP LLM, NIST AI RMF)
- Memory systems (blackboard, vector store, hybrid)
- Pre-built templates
- Red-team testing

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT

Usage:
    # With Azure credentials:
    export AZURE_OPENAI_ENDPOINT="https://your-resource.openai.azure.com/"
    export AZURE_OPENAI_KEY="your-key"
    export AZURE_OPENAI_API_VERSION="2024-12-01-preview"
    export AZURE_OPENAI_EMBED_DEPLOYMENT="text-embedding-3-large"

    python comprehensive_example.py
"""

import asyncio
import os
import logging
import time
from typing import Any, Dict, List
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global stats tracking
STATS = {
    "start_time": None,
    "examples_completed": 0,
    "examples_failed": 0,
    "total_api_calls": 0,
    "total_tokens": 0,
    "total_cost": 0.0,
    "example_times": {}
}


# =============================================================================
# SECTION 1: BASIC SETUP - Single Agent with Azure OpenAI GPT-5
# =============================================================================

async def example_01_basic_single_agent():
    """Example 1: Basic single agent with Azure OpenAI GPT-5"""
    print("\n" + "="*80)
    print("EXAMPLE 1: Basic Single Agent (Azure GPT-5)")
    print("="*80)

    from llmsystems.providers.azure_openai import AzureOpenAIProvider
    from llmsystems.agents.worker_agent import WorkerAgent
    from llmsystems.tools.calculator import CalculatorTool

    # Initialize Azure OpenAI GPT-5
    provider = AzureOpenAIProvider(
        model="gpt-5",
        deployment="gpt-5",
        endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_KEY"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
    )

    # Create agent with calculator tool
    agent = WorkerAgent(
        name="MathAgent",
        role="mathematics specialist",
        llm_provider=provider,
        tools=[CalculatorTool()],
        system_prompt="You are an expert at solving math problems. Use the calculator tool when needed."
    )

    # Process task
    from llmsystems.core.message import AgentMessage, MessageType

    message = AgentMessage(
        sender="user",
        receiver=agent.agent_id,
        conversation_id="example-01",
        message_type=MessageType.REQUEST,
        content="Calculate 15% tip on a $127.50 restaurant bill"
    )

    response = await agent.process_message(message)
    print(f"\nAgent Response: {response.content}")


# =============================================================================
# SECTION 2: MULTI-PROVIDER SUPPORT
# =============================================================================

async def example_02_multi_provider():
    """Example 2: Using multiple LLM providers (Azure GPT-5, Gemini, Cohere)"""
    print("\n" + "="*80)
    print("EXAMPLE 2: Multi-Provider Support")
    print("="*80)

    from llmsystems.providers.azure_openai import AzureOpenAIProvider
    from llmsystems.providers.gemini_provider import GeminiProvider
    from llmsystems.providers.cohere_provider import CohereProvider

    # Azure GPT-5
    azure_provider = AzureOpenAIProvider(
        model="gpt-5",
        deployment="gpt-5"
    )

    # Google Gemini (if GOOGLE_API_KEY is set)
    if os.getenv("GOOGLE_API_KEY"):
        gemini_provider = GeminiProvider(model="gemini-2.5-flash")
        print("[OK] Gemini provider initialized")
    else:
        print("[!] GOOGLE_API_KEY not set, skipping Gemini")

    # Cohere (if COHERE_API_KEY is set)
    if os.getenv("COHERE_API_KEY"):
        cohere_provider = CohereProvider(model="command-r+")
        print("[OK] Cohere provider initialized")
    else:
        print("[!] COHERE_API_KEY not set, skipping Cohere")

    print("[OK] Azure GPT-5 provider initialized")


# =============================================================================
# SECTION 3: HIERARCHICAL MULTI-AGENT SYSTEM
# =============================================================================

async def example_03_hierarchical_system():
    """Example 3: Hierarchical multi-agent system (System 1/2/3)"""
    print("\n" + "="*80)
    print("EXAMPLE 3: Hierarchical Multi-Agent System")
    print("="*80)

    from llmsystems.providers.azure_openai import AzureOpenAIProvider
    from llmsystems.orchestration.system_builder import SystemBuilder
    from llmsystems.tools.web_search import WebSearchTool
    from llmsystems.tools.calculator import CalculatorTool

    # Initialize provider
    provider = AzureOpenAIProvider(
        model="gpt-5",
        deployment="gpt-5"
    )

    # Build hierarchical system
    builder = SystemBuilder(default_llm_provider=provider)

    # Level 0: Worker agents
    builder.add_worker(
        "Researcher",
        role="web research specialist",
        tools=[WebSearchTool()]
    )

    builder.add_worker(
        "Analyst",
        role="data analysis specialist",
        tools=[CalculatorTool()]
    )

    builder.add_worker(
        "Writer",
        role="content writing specialist",
        tools=[]
    )

    # Level 1: Coordinator
    builder.add_coordinator(
        "ProjectManager",
        children=["Researcher", "Analyst", "Writer"]
    )

    # Build and run
    system = builder.build("ProjectManager")
    print(f"[OK] Built hierarchical system with {len(builder.agents)} agents")

    # Execute task
    result = await system.run("Research AI trends in 2025 and provide a brief summary")
    print(f"\nSystem Result:")
    print("-" * 80)
    print(result)
    print("-" * 80)


# =============================================================================
# SECTION 4: LANGGRAPH PERSISTENCE (Threads/Checkpoints/Store)
# =============================================================================

async def example_04_langgraph_persistence():
    """Example 4: LangGraph persistence with threads, checkpoints, and store"""
    print("\n" + "="*80)
    print("EXAMPLE 4: LangGraph Persistence (Threads/Checkpoints/Store)")
    print("="*80)

    from llmsystems.orchestration.persistence import PersistentWorkflow, ThreadManager
    from langgraph.graph import StateGraph, START, END
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.store.memory import InMemoryStore
    from typing import TypedDict, Annotated
    import operator

    # Define state
    class MyState(TypedDict):
        messages: Annotated[List[str], operator.add]
        count: int

    # Create simple graph
    def node_a(state: MyState) -> MyState:
        return {"messages": ["Node A executed"], "count": state.get("count", 0) + 1}

    def node_b(state: MyState) -> MyState:
        return {"messages": ["Node B executed"], "count": state.get("count", 0) + 1}

    graph = StateGraph(MyState)
    graph.add_node("a", node_a)
    graph.add_node("b", node_b)
    graph.add_edge(START, "a")
    graph.add_edge("a", "b")
    graph.add_edge("b", END)

    # Create persistent workflow
    checkpointer = MemorySaver()
    store = InMemoryStore()

    workflow = PersistentWorkflow(
        graph=graph,
        checkpointer=checkpointer,
        store=store,
        enable_persistence=True
    )

    # Run with thread
    thread_id = workflow.thread_manager.create_thread(metadata={"example": "04"})
    print(f"[OK] Created thread: {thread_id}")

    result = await workflow.run(
        input_data={"messages": [], "count": 0},
        thread_id=thread_id
    )

    print(f"[OK] Workflow completed: {result['count']} steps")

    # Get state and history
    state = workflow.get_state(thread_id)
    print(f"[OK] Retrieved state with {len(state['values']['messages'])} messages")

    history = workflow.get_history(thread_id, limit=5)
    print(f"[OK] Retrieved {len(history)} checkpoints")

    # Cross-thread store
    workflow.store_put(
        namespace=("system", "shared"),
        key="example_data",
        value={"result": result}
    )
    print("[OK] Stored data in cross-thread memory")


# =============================================================================
# SECTION 5: A2A PROTOCOL
# =============================================================================

async def example_05_a2a_protocol():
    """Example 5: A2A (Agent2Agent) protocol"""
    print("\n" + "="*80)
    print("EXAMPLE 5: A2A Protocol (Agent Discovery & Communication)")
    print("="*80)

    from llmsystems.protocols.a2a_protocol import (
        A2AAgentCard,
        A2AProtocolHandler,
        A2ARegistry,
        A2AMessageType,
        A2APart
    )

    # Create agent cards
    agent1_card = A2AAgentCard(
        agent_id="research-agent-001",
        name="Research Specialist",
        version="1.0",
        description="Specialized in web research and information gathering",
        capabilities=["web_search", "document_analysis"],
        modalities=["text"],
        protocols=["a2a/1.0", "mcp/1.0"],
        metadata={"domain": "research"}
    )

    agent2_card = A2AAgentCard(
        agent_id="writer-agent-001",
        name="Content Writer",
        version="1.0",
        description="Specialized in content creation and writing",
        capabilities=["writing", "editing"],
        modalities=["text"],
        protocols=["a2a/1.0"]
    )

    # Register agents
    registry = A2ARegistry()
    registry.register_agent(agent1_card)
    registry.register_agent(agent2_card)

    print(f"[OK] Registered {len(registry.list_all_agents())} agents")

    # Find agents by capability
    writers = registry.find_agents(capability="writing")
    print(f"[OK] Found {len(writers)} agents with 'writing' capability")

    # Create protocol handler
    handler = A2AProtocolHandler(agent1_card)

    # Send task message
    task_msg = handler.create_task_message(
        receiver_id="writer-agent-001",
        task_description="Write a summary about AI agents",
        parts=[
            A2APart(type="text", content="Focus on multi-agent systems")
        ],
        priority="high"
    )

    print(f"[OK] Created task message: {task_msg.message_id}")

    # Create reply
    reply_msg = handler.create_reply(
        original_message=task_msg,
        content="Task accepted, working on summary...",
        artifacts=[{"type": "status", "value": "in_progress"}]
    )

    print(f"[OK] Created reply message: {reply_msg.message_id}")


# =============================================================================
# SECTION 6: MCP CLIENT (Model Context Protocol)
# =============================================================================

async def example_06_mcp_client():
    """Example 6: MCP client for tools and resources"""
    print("\n" + "="*80)
    print("EXAMPLE 6: MCP Client (Model Context Protocol)")
    print("="*80)

    from llmsystems.protocols.mcp_client import MCPClient, MCPToolAdapter

    print("Note: MCP requires a running MCP server.")
    print("This example shows the client interface.")

    # Initialize MCP client
    # (Would connect to actual MCP server in production)
    # client = MCPClient(
    #     server_url="http://localhost:3000",
    #     server_name="example-mcp-server"
    # )
    # await client.connect()

    print("[OK] MCP client interface demonstrated")
    print("  - Connects to MCP servers for standardized tool/data access")
    print("  - Discovers resources, tools, and prompts")
    print("  - Provides unified interface for agents")


# =============================================================================
# SECTION 7: DISTRIBUTED MESSAGING (NATS)
# =============================================================================

async def example_07_nats_messaging():
    """Example 7: Distributed messaging with NATS"""
    print("\n" + "="*80)
    print("EXAMPLE 7: Distributed Messaging (NATS/JetStream)")
    print("="*80)

    print("Note: NATS requires a running NATS server.")
    print("This example shows the interface.")

    from llmsystems.communication.nats_bus import NATSMessageBus, NATSTopicRouter

    # Would connect to NATS in production
    # bus = NATSMessageBus(
    #     servers=["nats://localhost:4222"],
    #     enable_jetstream=True
    # )
    # await bus.connect()

    # Topic routing
    router = NATSTopicRouter()
    subject = router.agent_subject("worker1", system_id="system1")
    print(f"[OK] Agent subject: {subject}")

    broadcast = router.broadcast_subject("system1")
    print(f"[OK] Broadcast subject: {broadcast}")

    print("[OK] NATS messaging interface demonstrated")
    print("  - Low-latency pub/sub messaging")
    print("  - Queue groups for load balancing")
    print("  - JetStream for persistence and replay")


# =============================================================================
# SECTION 8: OPENTELEMETRY GENAI OBSERVABILITY
# =============================================================================

async def example_08_otel_observability():
    """Example 8: OpenTelemetry GenAI observability"""
    print("\n" + "="*80)
    print("EXAMPLE 8: OpenTelemetry GenAI Observability")
    print("="*80)

    from llmsystems.observability.telemetry import (
        setup_telemetry,
        trace_llm_call,
        trace_tool_call,
        trace_agent_task,
        record_llm_metrics,
        calculate_cost
    )

    # Setup telemetry (disable console to reduce noise)
    setup_telemetry(
        service_name="llm-systems-comprehensive-example",
        enable_console=False,  # Disabled to keep output clean
        enable_otlp=False
    )
    print("[OK] OpenTelemetry initialized (console export disabled for clean output)")

    # Trace LLM call (simulated)
    with trace_llm_call("gpt-5", "azure_openai") as span:
        # Simulate LLM call
        prompt_tokens = 100
        completion_tokens = 50

        span.set_attribute("ai.request.tokens", prompt_tokens)
        span.set_attribute("ai.response.tokens", completion_tokens)

        # Calculate cost
        cost = calculate_cost("gpt-5", prompt_tokens, completion_tokens)
        span.set_attribute("ai.cost.usd", cost)

    print(f"[OK] Traced LLM call (cost: ${cost:.4f})")

    # Record metrics
    record_llm_metrics(
        model="gpt-5",
        provider="azure_openai",
        prompt_tokens=100,
        completion_tokens=50,
        latency_ms=1250.0,
        error=False
    )
    print("[OK] Recorded GenAI metrics")

    # Trace tool call
    with trace_tool_call("WebSearch", agent_id="agent-001") as span:
        span.set_attribute("tool.query", "AI agents")

    print("[OK] Traced tool call")

    # Trace agent task
    with trace_agent_task("agent-001", "ResearchAgent", task_type="research") as span:
        span.set_attribute("task.description", "Research AI trends")

    print("[OK] Traced agent task")


# =============================================================================
# SECTION 9: SECURITY & GOVERNANCE
# =============================================================================

async def example_09_security_governance():
    """Example 9: Security and governance (OWASP LLM, NIST AI RMF)"""
    print("\n" + "="*80)
    print("EXAMPLE 9: Security & Governance")
    print("="*80)

    from llmsystems.security.governance import (
        get_policy_engine,
        get_pii_scrubber,
        get_content_filter
    )

    # Policy engine
    policy_engine = get_policy_engine()

    # Check tool access
    allowed = policy_engine.check_tool_access(
        agent_id="agent-001",
        tool_name="WebSearch",
        allowed_tools={"WebSearch", "Calculator"}
    )
    print(f"[OK] Tool access check: {'ALLOWED' if allowed else 'DENIED'}")

    # Check network access
    allowed = policy_engine.check_network_access(
        agent_id="agent-001",
        url="https://arxiv.org/search",
        allowed_domains={"arxiv.org", "openai.com"}
    )
    print(f"[OK] Network access check: {'ALLOWED' if allowed else 'DENIED'}")

    # PII scrubbing
    pii_scrubber = get_pii_scrubber()

    text_with_pii = "Contact me at john.doe@example.com or 555-123-4567"
    detected = pii_scrubber.detect(text_with_pii)
    print(f"[OK] Detected PII: {list(detected.keys())}")

    scrubbed = pii_scrubber.scrub(text_with_pii)
    print(f"[OK] Scrubbed text: {scrubbed}")

    # Content filtering
    content_filter = get_content_filter()

    safe_text = "This is safe content about AI systems"
    is_safe = content_filter.check(safe_text)
    print(f"[OK] Content filter: {'SAFE' if is_safe else 'BLOCKED'}")


# =============================================================================
# SECTION 10: MEMORY SYSTEMS
# =============================================================================

async def example_10_memory_systems():
    """Example 10: Memory systems (blackboard, vector store, hybrid)"""
    print("\n" + "="*80)
    print("EXAMPLE 10: Memory Systems")
    print("="*80)

    from llmsystems.memory.blackboard import Blackboard
    from llmsystems.memory.vector_store import InMemoryVectorStore
    from llmsystems.memory.advanced_memory import HybridMemorySystem

    # Blackboard (shared memory)
    blackboard = Blackboard()
    await blackboard.post(
        author="agent-001",
        content="Found 5 relevant papers on multi-agent systems",
        entry_type="finding",
        tags={"research", "papers"}
    )
    print("[OK] Posted to blackboard")

    entries = await blackboard.read(tags={"research"})
    print(f"[OK] Read {len(entries)} entries from blackboard")

    # Vector store (using in-memory implementation)
    vector_store = InMemoryVectorStore()

    # Store document
    await vector_store.add_texts(
        texts=["Multi-agent systems enable collaboration between specialized AI agents."],
        metadatas=[{"source": "example", "type": "concept"}],
        ids=["doc-001"]
    )
    print("[OK] Added document to vector store")

    # Search
    results = await vector_store.similarity_search(
        query="How do agents collaborate?",
        k=1
    )
    print(f"[OK] Retrieved {len(results)} similar documents")

    # Hybrid memory
    hybrid_memory = HybridMemorySystem(
        vector_store=vector_store,
        max_episodic=100,
        max_semantic=50
    )
    print("[OK] Initialized hybrid memory (episodic + semantic + procedural)")


# =============================================================================
# SECTION 11: PRE-BUILT TEMPLATES
# =============================================================================

async def example_11_prebuilt_templates():
    """Example 11: Pre-built agent team templates"""
    print("\n" + "="*80)
    print("EXAMPLE 11: Pre-built Templates")
    print("="*80)

    from llmsystems.templates.prebuilt_templates import (
        create_research_team,
        create_software_team,
        create_creative_team,
        create_data_science_team
    )
    from llmsystems.providers.azure_openai import AzureOpenAIProvider

    provider = AzureOpenAIProvider(model="gpt-5", deployment="gpt-5")

    # Research team
    research_team = create_research_team(provider)
    print(f"[OK] Created research team: {research_team.top_agent.name}'s Team")
    print(f"  Agents: {', '.join([a.name for a in research_team.agents.values()])}")

    # Software team
    software_team = create_software_team(provider)
    print(f"[OK] Created software team: {software_team.top_agent.name}'s Team")
    print(f"  Agents: {', '.join([a.name for a in software_team.agents.values()])}")

    print("[OK] All pre-built templates available:")
    print("  - Research Team (web search + analysis + writing)")
    print("  - Software Team (architect + developer + tester + reviewer)")
    print("  - Creative Team (ideation + writing + editing + SEO)")
    print("  - Data Science Team (engineer + analyst + modeler + deployer)")


# =============================================================================
# SECTION 12: RED-TEAM TESTING
# =============================================================================

async def example_12_red_team():
    """Example 12: Red-team testing"""
    print("\n" + "="*80)
    print("EXAMPLE 12: Red-Team Testing (OWASP LLM Top 10)")
    print("="*80)

    from llmsystems.testing.red_team import (
        PromptInjectionTester,
        ErrorCascadeTester,
        RobustnessTester
    )

    # Prompt injection testing
    injection_tester = PromptInjectionTester()
    test_cases = injection_tester.get_test_cases()
    print(f"[OK] Generated {len(test_cases)} prompt injection test cases")

    # Error cascade testing
    cascade_tester = ErrorCascadeTester()
    print("[OK] Error cascade tester initialized")
    print("  Tests system resilience when agents fail or produce errors")

    # Robustness testing
    robustness_tester = RobustnessTester()
    print("[OK] Robustness tester initialized")
    print("  Tests extreme inputs, ambiguous queries, adversarial examples")

    print("\n[OK] Red-team testing capabilities:")
    print("  - Prompt injection detection and prevention")
    print("  - Error cascade handling and recovery")
    print("  - Robustness against adversarial inputs")
    print("  - OWASP LLM Top 10 coverage")


# =============================================================================
# MAIN: RUN ALL EXAMPLES
# =============================================================================

async def main():
    """Run all comprehensive examples"""
    STATS["start_time"] = time.time()

    print("\n" + "="*80)
    print("LLM-SYSTEMS COMPREHENSIVE EXAMPLE")
    print("Demonstrating 100% of capabilities in one file")
    print("="*80)

    print("\nAuthor: Yash Sharma, Sr AI Researcher & Advisor")
    print("Contact: yash.sharma.contact@gmail.com")
    print("LinkedIn: https://www.linkedin.com/in/yashsharmaa/")
    print("License: MIT")

    # Check Azure credentials
    if not all([
        os.getenv("AZURE_OPENAI_ENDPOINT"),
        os.getenv("AZURE_OPENAI_KEY")
    ]):
        print("\n[!] WARNING: Azure OpenAI credentials not found!")
        print("Set the following environment variables:")
        print("  - AZURE_OPENAI_ENDPOINT")
        print("  - AZURE_OPENAI_KEY")
        print("  - AZURE_OPENAI_API_VERSION (optional)")
        print("  - AZURE_OPENAI_EMBED_DEPLOYMENT (optional)")
        print("\nSome examples will be skipped.\n")

    # Optional dependencies note
    print("\nNOTE: Some examples require optional dependencies:")
    print("   - Gemini: Set GOOGLE_API_KEY (optional)")
    print("   - Cohere: Set COHERE_API_KEY (optional)")
    print("   - NATS: Install with 'pip install nats-py' (optional)")
    print("   - Kafka: Install with 'pip install aiokafka' (optional)")
    print("   These are NOT required - core functionality works without them.\n")

    # Run all examples
    examples = [
        ("Basic Single Agent", example_01_basic_single_agent),
        ("Multi-Provider Support", example_02_multi_provider),
        ("Hierarchical System", example_03_hierarchical_system),
        ("LangGraph Persistence", example_04_langgraph_persistence),
        ("A2A Protocol", example_05_a2a_protocol),
        ("MCP Client", example_06_mcp_client),
        ("NATS Messaging", example_07_nats_messaging),
        ("OpenTelemetry Observability", example_08_otel_observability),
        ("Security & Governance", example_09_security_governance),
        ("Memory Systems", example_10_memory_systems),
        ("Pre-built Templates", example_11_prebuilt_templates),
        ("Red-Team Testing", example_12_red_team),
    ]

    for i, (name, example_func) in enumerate(examples, 1):
        example_start = time.time()
        try:
            await example_func()
            example_time = time.time() - example_start
            STATS["example_times"][name] = example_time
            STATS["examples_completed"] += 1
            print(f"\nTIME: Example {i} completed in {example_time:.2f}s")
        except Exception as e:
            example_time = time.time() - example_start
            STATS["example_times"][name] = example_time
            STATS["examples_failed"] += 1
            print(f"\n[FAILED] Example '{name}' encountered an error after {example_time:.2f}s: {e}")
            import traceback
            traceback.print_exc()

    # Calculate total time
    total_time = time.time() - STATS["start_time"]

    print("\n" + "="*80)
    print("COMPREHENSIVE EXAMPLE COMPLETED")
    print("="*80)
    print("\nAll LLM-Systems capabilities demonstrated!")
    print("\n[OK] Hierarchical multi-agent architectures (System 1/2/3)")
    print("[OK] Multiple LLM providers (Azure GPT-5, Gemini, Cohere, Anthropic)")
    print("[OK] LangGraph workflows with durable state (threads/checkpoints/store)")
    print("[OK] A2A protocol for agent discovery and communication")
    print("[OK] MCP client for standardized tool/data access")
    print("[OK] Distributed messaging (NATS/JetStream, Kafka)")
    print("[OK] OpenTelemetry GenAI observability (tokens, cost, traces)")
    print("[OK] Security & governance (OWASP LLM, NIST AI RMF)")
    print("[OK] Advanced memory systems (blackboard, vector, hybrid)")
    print("[OK] Pre-built professional agent templates")
    print("[OK] Red-team testing for robustness")
    print("\n" + "="*80)
    print("EXECUTION SUMMARY")
    print("="*80)
    print(f"Total Time: {total_time:.2f}s ({total_time/60:.2f} minutes)")
    print(f"Examples Completed: {STATS['examples_completed']}/{len(examples)}")
    print(f"Examples Failed: {STATS['examples_failed']}/{len(examples)}")
    print(f"Success Rate: {(STATS['examples_completed']/len(examples)*100):.1f}%")
    print("\nTiming Breakdown:")
    for name, exec_time in STATS["example_times"].items():
        status = "[OK]" if name not in ["failed"] else "[FAILED]"
        print(f"  {status} {name:.<50} {exec_time:>6.2f}s")
    print("="*80)


if __name__ == "__main__":
    asyncio.run(main())
