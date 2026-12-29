"""Pluggable LLM inference backend for the worker /chat endpoint."""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, List

import requests

from .worker_config import WorkerSettings

logger = logging.getLogger("worker.llm")


class LLMBackend:
    """Supports `none`, `ollama`, and `transformers` chat generation."""

    def __init__(self, settings: WorkerSettings) -> None:
        self.settings = settings
        self._pipeline = None
        self._lock = threading.Lock()

    def is_enabled(self) -> bool:
        return self.settings.llm_backend in {"ollama", "transformers"}

    def _load_unlocked(self) -> None:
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
            dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )
        logger.info("Transformers model loaded.")

    def load(self) -> None:
        with self._lock:
            if self._pipeline is None:
                self._load_unlocked()

    def chat(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        backend = self.settings.llm_backend
        if backend == "none":
            return {
                "ok": False,
                "error": "No LLM backend configured on worker. Set LLM_BACKEND=ollama or transformers.",
            }

        messages: List[Dict[str, str]] = payload.get("messages") or []
        prompt = payload.get("prompt")
        if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
            return {"ok": False, "error": "'messages' must be a list of message objects."}
        if not messages and prompt:
            messages = [{"role": "user", "content": str(prompt)}]
        if not messages:
            return {"ok": False, "error": "Provide either 'prompt' or 'messages'."}

        try:
            max_tokens = max(1, min(int(payload.get("max_tokens", 512)), 4096))
        except (TypeError, ValueError):
            return {"ok": False, "error": "'max_tokens' must be an integer between 1 and 4096."}
        try:
            temperature = max(0.0, min(float(payload.get("temperature", 0.2)), 2.0))
        except (TypeError, ValueError):
            return {"ok": False, "error": "'temperature' must be a number between 0.0 and 2.0."}

        if backend == "ollama":
            model = payload.get("model") or self.settings.llm_model
            try:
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
            except requests.RequestException as exc:
                logger.error("Ollama request failed: %s", exc)
                return {"ok": False, "error": "Ollama backend request failed."}
            except ValueError:
                return {"ok": False, "error": "Ollama backend returned invalid JSON."}
            return {
                "ok": True,
                "backend": "ollama",
                "model": model,
                "content": data.get("message", {}).get("content", ""),
                "raw": data,
            }

        try:
            with self._lock:
                if self._pipeline is None:
                    self._load_unlocked()
                gen_kwargs: Dict[str, Any] = {
                    "max_new_tokens": max_tokens,
                    "do_sample": temperature > 0,
                }
                if temperature > 0:
                    gen_kwargs["temperature"] = temperature
                outputs = self._pipeline(messages, **gen_kwargs)
        except Exception as exc:
            logger.error("Transformers inference failed: %s", exc)
            return {"ok": False, "error": "Model inference failed."}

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
