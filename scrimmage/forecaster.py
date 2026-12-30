"""PydanticAI adapter; imported only when the model mode is requested."""

import time

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent, UsageLimits


class Forecast(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    probability: float = Field(ge=0, le=1)


def make_agent(model):
    if isinstance(model, str):
        provider, name = model.split(":", 1)
        if provider == "openai":
            from openai import AsyncOpenAI
            from pydantic_ai.models.openai import OpenAIResponsesModel
            from pydantic_ai.providers.openai import OpenAIProvider
            model = OpenAIResponsesModel(
                name, provider=OpenAIProvider(openai_client=AsyncOpenAI(max_retries=0))
            )
        elif provider == "anthropic":
            from anthropic import AsyncAnthropic
            from pydantic_ai.models.anthropic import AnthropicModel
            from pydantic_ai.providers.anthropic import AnthropicProvider
            model = AnthropicModel(
                name, provider=AnthropicProvider(anthropic_client=AsyncAnthropic(max_retries=0))
            )
        else:
            raise ValueError("unsupported provider")
    return Agent(model, output_type=Forecast, retries=0)


def forecast(agent, prompt):
    started = time.monotonic()
    result = agent.run_sync(prompt, usage_limits=UsageLimits(request_limit=1))
    usage = result.usage
    cost = getattr(usage, "cost", None)
    return result.output.probability, {
        "latency_seconds": time.monotonic() - started,
        "committed_model_responses": usage.requests,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cost_usd": float(cost) if cost is not None else None,
    }
