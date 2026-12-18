"""Composition root: the only place that builds vendor clients and wires adapters to ports."""

from dataclasses import dataclass

from openai import OpenAI

from adapters.openai_llm import OpenAILLMClient
from core.config import Settings, get_settings
from core.ports import LLMClient


@dataclass(frozen=True)
class Container:
    settings: Settings
    llm: LLMClient


def build_llm(settings: Settings) -> OpenAILLMClient:
    # SDK retries are off so tenacity (in the adapter) is the only retry layer.
    client = OpenAI(
        api_key=settings.openai_api_key.get_secret_value(),
        timeout=settings.request_timeout_s,
        max_retries=0,
    )
    return OpenAILLMClient(settings, client)


def build_container(settings: Settings | None = None) -> Container:
    settings = settings or get_settings()
    return Container(settings=settings, llm=build_llm(settings))
