"""Pipeline service entrypoint."""
import asyncio
from pipeline.main import PipelineOrchestrator

if __name__ == "__main__":
    orchestrator = PipelineOrchestrator()
    asyncio.run(orchestrator.run())
