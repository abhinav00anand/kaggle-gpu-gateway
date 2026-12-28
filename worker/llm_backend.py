"""Pluggable LLM inference backend for the worker /chat endpoint."""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import requests

from .worker_config import WorkerSettings

logger = logging.getLogger("worker.llm")


class LLMBackend:
    """Supports `none`, `ollama`, and `transformers` chat generation."""

    def __init__(self, settings: WorkerSettings) -> None:
        self.settings = settings
        self._pipeline = None

    def is_enabled(self) -> bool:
        return self.settings.llm_backend in {"ollama", "transformers"}

    def load(self) -> None:
        if self.settings.llm_backend != "transformers":
            return
        if not self.settings.llm_model:
            raise ValueError("LLM_MODEL must be set when LLM_BACKEND=transformers")
        logger.info("Loading transformers model: %s", self.settings.llm_model)
        import torch  # type: ignore[import-not-found]
        from transformers import pipeline  # type: ignore[import-not-found]

        device_map = "auto" if torch.cuda.is_available() else None
        self._pipeline = pipeline(
            "text-generation",
            model=self.settings.llm_model,
            device_map=device_map,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )
        logger.info("Transformers model loaded.")

    def chat(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        backend = self.settings.llm_backend
        if backend == "none":
            return {
                "ok": False,
                "error": "No LLM backend configured on worker. Set LLM_BACKEND=ollama or transformers.",
            }

        messages: List[Dict[str, str]] = payload.get("messages") or []
        prompt = payload.get("prompt")
        if not messages and prompt:
            messages = [{"role": "user", "content": str(prompt)}]
        if not messages:
            return {"ok": False, "error": "Provide either 'prompt' or 'messages'."}

        max_tokens = int(payload.get("max_tokens", 512))
        temperature = float(payload.get("temperature", 0.2))

        if backend == "ollama":
            model = payload.get("model") or self.settings.llm_model
            resp = requests.post(
                f"{self.settings.ollama_url}/api/chat",
                json={
                    "model": model,
                    "messages": messages,
                    "stream": False,
                    "options": {"num_predict": max_tokens, "temperature": temperature},
                },
                timeout=240,
            )
            resp.raise_for_status()
            data = resp.json()
            return {
                "ok": True,
                "backend": "ollama",
                "model": model,
                "content": data.get("message", {}).get("content", ""),
                "raw": data,
            }

        if self._pipeline is None:
            self.load()
        outputs = self._pipeline(
            messages,
            max_new_tokens=max_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
        )
        generated = outputs[0].get("generated_text", "")
        if isinstance(generated, list) and generated:
            content = generated[-1].get("content", "")
        else:
            content = str(generated)
        return {
            "ok": True,
            "backend": "transformers",
            "model": self.settings.llm_model,
            "content": content,
        }
