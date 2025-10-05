# LLM-Systems

<p align="center">
  <img src="assets/logo.svg" width="160" alt="LLM-Systems Logo"/>
</p>

**A hierarchical multi-agent framework for building scalable AI systems**

**Author:** Yash Sharma, Sr AI Researcher & Advisor
**Email:** yash.sharma.contact@gmail.com
**LinkedIn:** [yashsharmaa](https://www.linkedin.com/in/yashsharmaa/)
**License:** MIT
**Date:** October 2025

---

## ⚠️ Maintenance Notice

**This repository is no longer actively maintained.** The code is provided as-is under the MIT License. Feel free to fork and adapt for your own use, but no further updates, bug fixes, or support will be provided by the original author.

For questions or discussions, you may reach out via LinkedIn, but please note that responses are not guaranteed.

---

## What Makes LLM-Systems Different?

### Understanding "Systems" vs Traditional Agent Libraries

Most agent libraries give you individual agents or flat teams. **LLM-Systems** introduces a hierarchical "Systems" architecture that organizes agents in military/corporate-style command chains, enabling massive scale and fault tolerance that flat architectures cannot achieve.

### The Hierarchical Systems Architecture

```
System 3 (CEO Level)
    ├── System 2 Department A (VP Level)
    │   ├── System 1 Team A1 (Manager Level)
    │   │   └── Agent Group 1 (Team Level)
    │   │       ├── Worker Agent (Code Generator)
    │   │       ├── Worker Agent (Tester)
    │   │       └── Critic Agent (Reviewer)
    │   └── System 1 Team A2
    │       └── Agent Group 2
    └── System 2 Department B
        └── System 1 Team B1
            └── Agent Group 3
```

**Level 0 - Agent Group:** A parent coordinator managing 3-5 specialized worker agents (e.g., Coder + Tester + Critic)

**Level 1 - System 1:** A coordinator managing multiple Agent Groups (like a team manager overseeing different specialist teams)

**Level 2 - System 2:** A high-level coordinator managing multiple System 1 units (like a department head managing multiple team managers)

**Level 3 - System 3:** The top orchestrator managing multiple System 2 units (like a CEO directing multiple department heads)

### Why This Matters

**Traditional Approach (Flat):**
- User → Agent1, Agent2, Agent3... (all at same level)
- Coordination chaos with 10+ agents
- Single point of failure
- Limited scalability

**LLM-Systems Approach (Hierarchical):**
- Clear command chains prevent coordination chaos
- Each coordinator manages only 3-7 direct reports (cognitive load stays manageable)
- Fault isolation: if one System 2 fails, others continue
- Proven to deliver **~90% better performance** and **40% fewer errors** on complex tasks vs single-agent approaches
- Scale to hundreds of agents without losing coherence

### How to Think About It

Think of it like a company or military unit:
- **Workers** (Level 0): Individual contributors with specific skills
- **Team Leads** (System 1): Manage small teams, break down manager requests
- **Department Heads** (System 2): Manage multiple teams, strategic planning
- **CEO/General** (System 3): Overall vision and coordination

Each level only talks to adjacent levels (CEO talks to VPs, not individual workers), maintaining clean information flow and preventing overwhelm.

---

## Features

- **Hierarchical Multi-Agent Systems** - Organize agents in parent-child hierarchies
- **Multiple LLM Providers** - Azure OpenAI, OpenAI, Anthropic, Gemini, Cohere, Local models
- **LangGraph Integration** - Stateful workflows with threads/checkpoints
- **Communication Protocols** - A2A, MCP support
- **Distributed Messaging** - NATS, Kafka
- **Memory Systems** - Blackboard, Vector stores, Hybrid memory
- **Observability** - OpenTelemetry with GenAI semantic conventions
- **Security** - Red-team testing, policy enforcement
- **Pre-built Templates** - Research, Software, Data Science teams

## Installation

```bash
git clone https://github.com/yourusername/llm-systems.git
cd llm-systems
pip install -e .
```

## Quick Start

```python
import asyncio
from llmsystems.providers.azure_openai import AzureOpenAIProvider
from llmsystems.agents.worker_agent import WorkerAgent
from llmsystems.tools.calculator import CalculatorTool

async def main():
    provider = AzureOpenAIProvider(
        model="gpt-4",
        deployment="gpt-4"
    )

    agent = WorkerAgent(
        name="MathAgent",
        role="mathematics specialist",
        llm_provider=provider,
        tools=[CalculatorTool()]
    )

    from llmsystems.core.message import AgentMessage, MessageType

    message = AgentMessage(
        sender="user",
        receiver=agent.agent_id,
        conversation_id="test",
        message_type=MessageType.REQUEST,
        content="Calculate 15% tip on $127.50"
    )

    response = await agent.process_message(message)
    print(response.content)

if __name__ == "__main__":
    asyncio.run(main())
```

## Configuration

Set environment variables:

```bash
# Azure OpenAI
export AZURE_OPENAI_ENDPOINT="https://your-resource.openai.azure.com/"
export AZURE_OPENAI_KEY="your-key"
export AZURE_OPENAI_API_VERSION="2024-12-01-preview"
export AZURE_OPENAI_EMBED_DEPLOYMENT="text-embedding-3-large"

# Or OpenAI
export OPENAI_API_KEY="sk-..."

# Or others
export GOOGLE_API_KEY="..."
export ANTHROPIC_API_KEY="..."
export COHERE_API_KEY="..."
```

## Examples

See `examples/comprehensive_example.py` for a complete demonstration.

## License

MIT License - See LICENSE file

## Credits

**LLM-Systems © 2025 Yash Sharma**

Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
