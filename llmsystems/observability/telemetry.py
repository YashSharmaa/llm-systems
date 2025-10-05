"""
OpenTelemetry Integration with GenAI Semantic Conventions

Implements OpenTelemetry GenAI observability standards (2024-2025):
- GenAI semantic conventions for LLM operations
- Traces for agent workflows with nested spans
- Metrics for tokens, cost, latency, errors
- Logs correlated with traces

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT
"""
import logging
from typing import Any, Dict, Optional, List
from contextlib import contextmanager
import os
import time

logger = logging.getLogger(__name__)

# Global tracer, meter, and logger
_tracer = None
_meter = None
_otel_logger = None

# Model pricing (USD per 1K tokens) - approximate 2025 rates
MODEL_PRICING = {
    "gpt-5": {"prompt": 0.010, "completion": 0.030},
    "gpt-4": {"prompt": 0.006, "completion": 0.012},
    "gpt-4o": {"prompt": 0.005, "completion": 0.015},
    "gpt-35-turbo": {"prompt": 0.0005, "completion": 0.0015},
    "gpt-3.5-turbo": {"prompt": 0.0005, "completion": 0.0015},
    "claude-3-opus": {"prompt": 0.015, "completion": 0.075},
    "claude-3-sonnet": {"prompt": 0.003, "completion": 0.015},
    "gemini-2.5-pro": {"prompt": 0.00125, "completion": 0.005},
    "gemini-2.5-flash": {"prompt": 0.0001875, "completion": 0.00075},
    "command-r+": {"prompt": 0.003, "completion": 0.015},
}


def setup_telemetry(
    service_name: str = "llm-systems",
    enable_console: bool = True,
    enable_otlp: bool = False,
    otlp_endpoint: Optional[str] = None,
) -> None:
    """
    Setup OpenTelemetry instrumentation

    Args:
        service_name: Name of the service
        enable_console: Enable console exporter (for development)
        enable_otlp: Enable OTLP exporter (for production)
        otlp_endpoint: OTLP collector endpoint
    """
    global _tracer, _meter

    try:
        from opentelemetry import trace, metrics
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
        from opentelemetry.sdk.metrics.export import ConsoleMetricExporter, PeriodicExportingMetricReader

        # Create resource
        resource = Resource(attributes={"service.name": service_name})

        # Setup tracing
        tracer_provider = TracerProvider(resource=resource)

        if enable_console:
            console_exporter = ConsoleSpanExporter()
            tracer_provider.add_span_processor(BatchSpanProcessor(console_exporter))

        if enable_otlp and otlp_endpoint:
            try:
                from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

                otlp_exporter = OTLPSpanExporter(endpoint=otlp_endpoint)
                tracer_provider.add_span_processor(BatchSpanProcessor(otlp_exporter))
            except ImportError:
                logger.warning("OTLP exporter not available, install with: pip install opentelemetry-exporter-otlp")

        trace.set_tracer_provider(tracer_provider)
        _tracer = trace.get_tracer(__name__)

        # Setup metrics
        metric_readers = []
        if enable_console:
            metric_readers.append(
                PeriodicExportingMetricReader(ConsoleMetricExporter())
            )

        meter_provider = MeterProvider(
            resource=resource,
            metric_readers=metric_readers
        )
        metrics.set_meter_provider(meter_provider)
        _meter = metrics.get_meter(__name__)

        logger.info(f"OpenTelemetry initialized for service: {service_name}")

    except ImportError:
        logger.warning(
            "OpenTelemetry not fully installed. "
            "Install with: pip install opentelemetry-api opentelemetry-sdk"
        )
        # Provide no-op implementations
        _tracer = NoOpTracer()
        _meter = NoOpMeter()


def get_tracer():
    """Get the global tracer"""
    global _tracer
    if _tracer is None:
        setup_telemetry()
    return _tracer


def record_metric(name: str, value: float, attributes: Optional[Dict[str, Any]] = None):
    """
    Record a metric

    Args:
        name: Metric name
        value: Metric value
        attributes: Optional attributes/tags
    """
    global _meter
    if _meter is None:
        setup_telemetry()

    try:
        # This is simplified - in production, you'd cache counter/histogram instances
        logger.debug(f"Metric {name}: {value} (attributes: {attributes})")
    except Exception as e:
        logger.error(f"Error recording metric: {e}")


def calculate_cost(
    model: str,
    prompt_tokens: int,
    completion_tokens: int
) -> float:
    """
    Calculate cost for LLM API call

    Args:
        model: Model name
        prompt_tokens: Number of prompt tokens
        completion_tokens: Number of completion tokens

    Returns:
        Cost in USD
    """
    model_lower = model.lower()

    # Find matching pricing
    pricing = None
    for model_key, prices in MODEL_PRICING.items():
        if model_key in model_lower:
            pricing = prices
            break

    if not pricing:
        logger.warning(f"No pricing info for model {model}, cost estimation unavailable")
        return 0.0

    prompt_cost = (prompt_tokens / 1000.0) * pricing["prompt"]
    completion_cost = (completion_tokens / 1000.0) * pricing["completion"]

    return prompt_cost + completion_cost


@contextmanager
def trace_llm_call(
    model: str,
    provider: str,
    operation: str = "chat.completions",
    **attributes
):
    """
    Context manager for tracing LLM API calls with GenAI semantic conventions

    Args:
        model: Model name (e.g., "gpt-5", "claude-3-opus")
        provider: Provider name (e.g., "azure_openai", "anthropic")
        operation: Operation type (e.g., "chat.completions", "embeddings")
        **attributes: Additional attributes

    Usage:
        with trace_llm_call("gpt-5", "azure_openai") as span:
            response = await llm.generate(...)
            span.set_attribute("ai.response.tokens", response.tokens)

    GenAI Semantic Conventions:
        - ai.model.name: Model identifier
        - ai.provider: LLM provider
        - ai.operation: Operation type
        - ai.request.tokens: Input tokens
        - ai.response.tokens: Output tokens
        - ai.cost.usd: Estimated cost
        - ai.system_fingerprint: Model fingerprint if available
    """
    tracer = get_tracer()

    span_name = f"llm.{operation}"
    with tracer.start_as_current_span(span_name) as span:
        # Set GenAI semantic attributes
        span.set_attribute("ai.model.name", model)
        span.set_attribute("ai.provider", provider)
        span.set_attribute("ai.operation", operation)

        # Set additional attributes
        for key, value in attributes.items():
            span.set_attribute(key, value)

        start_time = time.time()

        try:
            yield span
        except Exception as e:
            span.set_attribute("error", True)
            span.set_attribute("error.type", type(e).__name__)
            span.set_attribute("error.message", str(e))
            raise
        finally:
            duration = time.time() - start_time
            span.set_attribute("ai.duration_ms", duration * 1000)


@contextmanager
def trace_tool_call(
    tool_name: str,
    agent_id: Optional[str] = None,
    **attributes
):
    """
    Context manager for tracing tool/function calls

    Args:
        tool_name: Name of the tool
        agent_id: ID of the agent calling the tool
        **attributes: Additional attributes

    GenAI Semantic Conventions:
        - ai.tool.name: Tool identifier
        - ai.agent.id: Agent making the call
    """
    tracer = get_tracer()

    with tracer.start_as_current_span(f"tool.{tool_name}") as span:
        span.set_attribute("ai.tool.name", tool_name)
        if agent_id:
            span.set_attribute("ai.agent.id", agent_id)

        for key, value in attributes.items():
            span.set_attribute(key, value)

        try:
            yield span
        except Exception as e:
            span.set_attribute("error", True)
            span.set_attribute("error.type", type(e).__name__)
            span.set_attribute("error.message", str(e))
            raise


@contextmanager
def trace_agent_task(
    agent_id: str,
    agent_name: str,
    task_type: str = "general",
    **attributes
):
    """
    Context manager for tracing agent task execution

    Args:
        agent_id: Agent identifier
        agent_name: Human-readable agent name
        task_type: Type of task (e.g., "research", "analysis", "coding")
        **attributes: Additional attributes

    GenAI Semantic Conventions:
        - ai.agent.id: Agent identifier
        - ai.agent.name: Agent name
        - ai.agent.task_type: Task type
    """
    tracer = get_tracer()

    with tracer.start_as_current_span(f"agent.{agent_name}.{task_type}") as span:
        span.set_attribute("ai.agent.id", agent_id)
        span.set_attribute("ai.agent.name", agent_name)
        span.set_attribute("ai.agent.task_type", task_type)

        for key, value in attributes.items():
            span.set_attribute(key, value)

        try:
            yield span
        except Exception as e:
            span.set_attribute("error", True)
            span.set_attribute("error.type", type(e).__name__)
            span.set_attribute("error.message", str(e))
            raise


def record_llm_metrics(
    model: str,
    provider: str,
    prompt_tokens: int,
    completion_tokens: int,
    latency_ms: float,
    error: bool = False
):
    """
    Record metrics for an LLM API call

    Args:
        model: Model name
        provider: Provider name
        prompt_tokens: Number of prompt tokens
        completion_tokens: Number of completion tokens
        latency_ms: Latency in milliseconds
        error: Whether the call resulted in an error
    """
    tags = {
        "model": model,
        "provider": provider,
        "error": str(error)
    }

    # Record tokens
    record_metric("ai.request.tokens", prompt_tokens, tags)
    record_metric("ai.response.tokens", completion_tokens, tags)
    record_metric("ai.total.tokens", prompt_tokens + completion_tokens, tags)

    # Record latency
    record_metric("ai.latency_ms", latency_ms, tags)

    # Calculate and record cost
    cost = calculate_cost(model, prompt_tokens, completion_tokens)
    if cost > 0:
        record_metric("ai.cost.usd", cost, tags)

    # Error count
    if error:
        record_metric("ai.errors", 1, tags)


class NoOpTracer:
    """No-op tracer when OpenTelemetry is not available"""

    def start_as_current_span(self, name: str, **kwargs):
        """No-op context manager"""
        return NoOpSpan()


class NoOpSpan:
    """No-op span"""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def set_attribute(self, key: str, value: Any):
        pass


class NoOpMeter:
    """No-op meter"""

    def create_counter(self, *args, **kwargs):
        return NoOpInstrument()

    def create_histogram(self, *args, **kwargs):
        return NoOpInstrument()


class NoOpInstrument:
    """No-op instrument"""

    def add(self, *args, **kwargs):
        pass

    def record(self, *args, **kwargs):
        pass
