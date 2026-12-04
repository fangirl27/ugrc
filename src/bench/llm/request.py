"""One model call and its cache key.

The key covers everything that can change the answer: the full conversation (system prompt and
every message, tool results included), model and version, temperature, prompt version, the hash
of the agent settings, a digest of the exact observation history behind the prompt, and a
replicate index. Replicate 0 is the normal run; repeats that must be answered afresh (run-to-run
variability) use replicate 1, 2, ... so they get their own keys.

Nothing about the scenario, the path index or the step is part of a request: the model, and any
file that carries a request to it, can only learn what is in the prompt.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class LLMRequest:
    system: str
    messages: tuple[tuple[str, str], ...]     # (role, content), roles alternate user / assistant, first is user
    model: str
    model_version: str
    temperature: float
    prompt_version: str
    agent_hash: str
    obs_digest: str
    replicate: int = 0

    def __post_init__(self):
        if not self.messages or self.messages[0][0] != "user":
            raise ValueError("a request starts with a user message")
        for i, (role, _) in enumerate(self.messages):
            if role != ("user" if i % 2 == 0 else "assistant"):
                raise ValueError("message roles must alternate user, assistant, user, ...")
        if self.messages[-1][0] != "user":
            raise ValueError("a request ends with a user message")
        if self.replicate < 0:
            raise ValueError("replicate must be non-negative")

    def to_dict(self) -> dict:
        return {
            "system": self.system,
            "messages": [{"role": r, "content": c} for r, c in self.messages],
            "model": self.model, "model_version": self.model_version, "temperature": self.temperature,
            "prompt_version": self.prompt_version, "agent_hash": self.agent_hash,
            "obs_digest": self.obs_digest, "replicate": self.replicate,
        }

    @property
    def key(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def wire(self) -> dict:
        """What leaves the process towards a model: the conversation and nothing else."""
        return {"system": self.system, "messages": [{"role": r, "content": c} for r, c in self.messages]}
