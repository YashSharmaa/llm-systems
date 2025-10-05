"""
REST API for LLM-Systems

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Any, Dict, Optional
import uvicorn
import logging

from llmsystems.config.loader import load_system
from llmsystems.orchestration.system_builder import MultiAgentSystem

logger = logging.getLogger(__name__)

# Global system instance
_system: Optional[MultiAgentSystem] = None


# Request/Response models
class TaskRequest(BaseModel):
    """Request body for task execution"""
    task: str
    conversation_id: Optional[str] = None


class TaskResponse(BaseModel):
    """Response body for task execution"""
    result: str
    conversation_id: str
    status: str = "success"


class StatusResponse(BaseModel):
    """System status response"""
    num_agents: int
    agents: list
    top_agent: str
    blackboard_entries: int
    message_count: int


class ErrorResponse(BaseModel):
    """Error response"""
    error: str
    detail: Optional[str] = None


# Create FastAPI app
app = FastAPI(
    title="LLM-Systems API",
    description="REST API for hierarchical multi-agent LLM systems",
    version="0.1.0"
)


@app.post("/api/v1/task", response_model=TaskResponse)
async def execute_task(request: TaskRequest):
    """
    Execute a task on the multi-agent system

    Args:
        request: Task request with task description

    Returns:
        Task result
    """
    if _system is None:
        raise HTTPException(
            status_code=503,
            detail="System not initialized. Load a system first."
        )

    try:
        result = await _system.run(
            task=request.task,
            conversation_id=request.conversation_id
        )

        return TaskResponse(
            result=result,
            conversation_id=request.conversation_id or "default",
            status="success"
        )

    except Exception as e:
        logger.error(f"Error executing task: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/status", response_model=StatusResponse)
async def get_status():
    """
    Get system status

    Returns:
        System status information
    """
    if _system is None:
        raise HTTPException(
            status_code=503,
            detail="System not initialized"
        )

    try:
        status = _system.get_status()
        return StatusResponse(**status)

    except Exception as e:
        logger.error(f"Error getting status: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/load")
async def load_system_config(config_path: str):
    """
    Load a system from configuration file

    Args:
        config_path: Path to configuration file

    Returns:
        Success message
    """
    global _system

    try:
        _system = load_system(config_path)
        return {
            "status": "success",
            "message": f"System loaded from {config_path}",
            "num_agents": len(_system.agents)
        }

    except Exception as e:
        logger.error(f"Error loading system: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "name": "LLM-Systems API",
        "version": "0.1.0",
        "status": "running",
        "system_loaded": _system is not None
    }


@app.get("/health")
async def health():
    """Health check endpoint"""
    return {"status": "healthy"}


def create_api(system: Optional[MultiAgentSystem] = None) -> FastAPI:
    """
    Create and configure the API with a system

    Args:
        system: Optional system to load

    Returns:
        FastAPI app
    """
    global _system
    if system:
        _system = system

    return app


def run_api(
    config_path: Optional[str] = None,
    host: str = "0.0.0.0",
    port: int = 8000,
    reload: bool = False
):
    """
    Run the API server

    Args:
        config_path: Optional path to system configuration
        host: Host to bind to
        port: Port to bind to
        reload: Enable auto-reload
    """
    global _system

    if config_path:
        logger.info(f"Loading system from {config_path}")
        _system = load_system(config_path)
        logger.info(f"System loaded with {len(_system.agents)} agents")

    logger.info(f"Starting API server on {host}:{port}")
    uvicorn.run(
        "llmsystems.api.rest_api:app",
        host=host,
        port=port,
        reload=reload
    )


if __name__ == "__main__":
    import sys

    config = sys.argv[1] if len(sys.argv) > 1 else None
    run_api(config_path=config)
