"""Provider and model registry (configs/providers.yaml)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from handoffbench.config import load_yaml


class ProviderError(Exception):
    """Unknown model, unknown provider, or a missing API key."""


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    api_key_env: str | None
    rpm: float
    rpd: int | None
    concurrency: int = 1
    verified: bool = False
    source: str | None = None

    def api_key(self) -> str:
        """The key from the environment. Local providers need none, so a placeholder is returned."""
        if self.api_key_env is None:
            return "not-needed"
        key = os.environ.get(self.api_key_env, "")
        if not key:
            raise ProviderError(
                f"{self.name} needs {self.api_key_env} in the environment (free tier, no payment).")
        return key

    def has_key(self) -> bool:
        return self.api_key_env is None or bool(os.environ.get(self.api_key_env))


@dataclass(frozen=True)
class ModelSpec:
    id: str              # our name, e.g. local-qwen8b
    provider: str
    model: str           # the provider's own model id
    verified: bool = False
    #: Per-model override of request.max_tokens. A reasoning model spends part of its budget on
    #: reasoning the API does not return, so the spec's 600 leaves it with an empty answer.
    max_tokens: int | None = None


@dataclass(frozen=True)
class Registry:
    providers: dict[str, Provider]
    models: dict[str, ModelSpec]
    request: dict[str, Any]

    def model(self, model_id: str) -> ModelSpec:
        try:
            return self.models[model_id]
        except KeyError:
            raise ProviderError(
                f"unknown model {model_id!r}; known: {', '.join(sorted(self.models))}") from None

    def provider_for(self, model_id: str) -> Provider:
        spec = self.model(model_id)
        try:
            return self.providers[spec.provider]
        except KeyError:
            raise ProviderError(f"model {model_id!r} names unknown provider {spec.provider!r}") from None

    def unverified(self) -> list[str]:
        """Model ids whose provider-side id has not been confirmed against a live /models list."""
        return sorted(m.id for m in self.models.values()
                      if not m.verified or not self.providers[m.provider].verified)


@lru_cache(maxsize=1)
def registry(path: str = "configs/providers.yaml") -> Registry:
    cfg = load_yaml(path)
    providers = {
        name: Provider(name=name, base_url=str(p["base_url"]), api_key_env=p.get("api_key_env"),
                       rpm=float(p["rpm"]), rpd=(None if p.get("rpd") is None else int(p["rpd"])),
                       concurrency=int(p.get("concurrency", 1)), verified=bool(p.get("verified", False)),
                       source=p.get("source"))
        for name, p in cfg["providers"].items()
    }
    models = {m["id"]: ModelSpec(id=m["id"], provider=m["provider"], model=m["model"],
                                 verified=bool(m.get("verified", False)),
                                 max_tokens=(None if m.get("max_tokens") is None
                                             else int(m["max_tokens"])))
              for m in cfg["models"]}
    for spec in models.values():
        if spec.provider not in providers:
            raise ProviderError(f"model {spec.id!r} names unknown provider {spec.provider!r}")
    return Registry(providers=providers, models=models, request=dict(cfg.get("request", {})))
