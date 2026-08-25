# A2A Protocol + Long-term Memory System

W7: Agent-to-Agent (A2A) Protocol implementation
W8: Long-term memory with event sourcing, vector memory, and context engineering

## Quick Start

```bash
pip install fastapi uvicorn pydantic pydantic-settings httpx numpy python-dotenv rich pytest pytest-asyncio
PYTHONPATH=src pytest -v
PYTHONPATH=src uvicorn ai_agent_a2a_memory.main:app --port 8003
```

See [GUIDE.md](GUIDE.md) for full documentation.

## Examples

```bash
python examples/01_a2a_agent_card.py
python examples/02_a2a_single_agent.py
python examples/03_a2a_multi_agent.py
python examples/04_a2a_streaming.py
python examples/05_memory_event_sourcing.py
python examples/06_memory_vector.py
python examples/07_memory_compression.py
python examples/08_memory_agent_integration.py
```
"# ai-agent-a2a-memory" 
