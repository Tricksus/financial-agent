"""Единый слой доступа к LLM.

Поддерживаются три провайдера — Claude через Anthropic API, DeepSeek через
OpenAI-совместимый API и локальная Ollama. Выбор задаётся переменной
`LLM_PROVIDER` в `.env` (или значением `auto`: берётся первый провайдер,
для которого задан ключ, иначе — Ollama).

Наружу торчат две операции: `chat_json` для классификации (нужен строгий JSON)
и `chat_stream` для диалога с аналитиком (нужен поток текста).
"""

import json
import re

from .config import (
    ANTHROPIC_API_KEY,
    ANTHROPIC_MODEL,
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
    LLM_PROVIDER,
    OLLAMA_HOST,
    OLLAMA_MODEL,
    PRICES,
    PROVIDERS,
)

# Ответ классификатора: строгая схема, чтобы модель не изобретала формат.
CLASSIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "category": {"type": "string"},
                    "subcategory": {"type": "string"},
                },
                "required": ["id", "category", "subcategory"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["results"],
    "additionalProperties": False,
}

_MAX_TOKENS = 8000


class LLMError(RuntimeError):
    """Провайдер недоступен или вернул ошибку."""


def resolve_provider(name=None):
    """Возвращает имя провайдера, разворачивая `auto` в конкретный."""
    p = (name or LLM_PROVIDER or "auto").strip().lower()
    if p in PROVIDERS:
        return p
    if p not in ("auto", ""):
        raise LLMError(f"неизвестный провайдер «{p}», допустимы: {', '.join(PROVIDERS)}")
    if ANTHROPIC_API_KEY:
        return "anthropic"
    if DEEPSEEK_API_KEY:
        return "deepseek"
    return "ollama"


def default_model(provider=None):
    provider = resolve_provider(provider)
    return {
        "anthropic": ANTHROPIC_MODEL,
        "deepseek": DEEPSEEK_MODEL,
        "ollama": OLLAMA_MODEL,
    }[provider]


def check(provider=None, model=None):
    """Проверяет готовность провайдера. Возвращает None либо текст проблемы."""
    provider = resolve_provider(provider)
    if provider == "anthropic":
        if not ANTHROPIC_API_KEY:
            return "не задан ANTHROPIC_API_KEY в .env"
        try:
            import anthropic  # noqa: F401
        except ImportError:
            return "не установлен пакет anthropic (pip install -r requirements.txt)"
        return None
    if provider == "deepseek":
        if not DEEPSEEK_API_KEY:
            return "не задан DEEPSEEK_API_KEY в .env"
        try:
            import openai  # noqa: F401
        except ImportError:
            return "не установлен пакет openai (pip install -r requirements.txt)"
        return None
    try:
        from ollama import Client
    except ImportError:
        return "не установлен пакет ollama (pip install -r requirements.txt)"
    try:
        names = {m.get("model") or m.get("name") for m in Client(host=OLLAMA_HOST, timeout=10).list()["models"]}
    except Exception:
        return f"сервер Ollama недоступен на {OLLAMA_HOST} (запустите `ollama serve`)"
    model = model or OLLAMA_MODEL
    if model and model not in names and f"{model}:latest" not in names:
        return f"модель «{model}» не скачана (`ollama pull {model}`)"
    return None


def extract_json(text):
    """Достаёт JSON-объект из ответа модели, снимая markdown-обёртку."""
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text).strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise LLMError("в ответе модели нет JSON")
    return json.loads(m.group(0))


# --- клиенты провайдеров -------------------------------------------------

def _anthropic_client():
    try:
        from anthropic import Anthropic
    except ImportError as e:
        raise LLMError("не установлен пакет anthropic") from e
    if not ANTHROPIC_API_KEY:
        raise LLMError("не задан ANTHROPIC_API_KEY")
    return Anthropic(api_key=ANTHROPIC_API_KEY)


def _deepseek_client():
    try:
        from openai import OpenAI
    except ImportError as e:
        raise LLMError("не установлен пакет openai") from e
    if not DEEPSEEK_API_KEY:
        raise LLMError("не задан DEEPSEEK_API_KEY")
    return OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)


def _ollama_client(timeout=300):
    try:
        from ollama import Client
    except ImportError as e:
        raise LLMError("не установлен пакет ollama") from e
    return Client(host=OLLAMA_HOST, timeout=timeout)


# --- операции ------------------------------------------------------------

def cost_usd(model, usage):
    """Оценка стоимости запроса в долларах по таблице цен."""
    price = PRICES.get(model)
    if not price:
        return 0.0
    return (usage.get("input_tokens", 0) * price[0]
            + usage.get("output_tokens", 0) * price[1]) / 1_000_000


def chat_json(system, user, provider=None, model=None, schema=None):
    """Один запрос, ответ — (разобранный JSON, расход токенов).

    Формат ответа фиксируется средствами провайдера: structured outputs у
    Claude, json_object у DeepSeek, format="json" у Ollama.
    """
    provider = resolve_provider(provider)
    model = model or default_model(provider)

    if provider == "anthropic":
        output_config = {"effort": "low"}
        if schema:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        try:
            resp = _anthropic_client().messages.create(
                model=model,
                max_tokens=_MAX_TOKENS,
                system=system,
                output_config=output_config,
                messages=[{"role": "user", "content": user}],
            )
        except Exception as e:
            raise LLMError(f"Anthropic API: {e}") from e
        if resp.stop_reason == "refusal":
            raise LLMError("Claude отклонил запрос (stop_reason=refusal)")
        text = next((b.text for b in resp.content if b.type == "text"), "")
        usage = {
            "input_tokens": resp.usage.input_tokens,
            "output_tokens": resp.usage.output_tokens,
            "cached_tokens": getattr(resp.usage, "cache_read_input_tokens", 0) or 0,
        }
        return extract_json(text), usage

    if provider == "deepseek":
        try:
            resp = _deepseek_client().chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=_MAX_TOKENS,
            )
        except Exception as e:
            raise LLMError(f"DeepSeek API: {e}") from e
        u = resp.usage
        usage = {
            "input_tokens": getattr(u, "prompt_tokens", 0) or 0,
            "output_tokens": getattr(u, "completion_tokens", 0) or 0,
            "cached_tokens": getattr(u, "prompt_cache_hit_tokens", 0) or 0,
        }
        return extract_json(resp.choices[0].message.content), usage

    try:
        resp = _ollama_client().chat(
            model=model,
            messages=[
                {"role": "system", "content": system},
                # /no_think отключает рассуждения у Qwen-подобных локальных моделей
                {"role": "user", "content": "/no_think\n" + user},
            ],
            format="json",
            options={"temperature": 0.1},
        )
    except Exception as e:
        raise LLMError(f"Ollama: {e}") from e
    usage = {
        "input_tokens": resp.get("prompt_eval_count", 0) or 0,
        "output_tokens": resp.get("eval_count", 0) or 0,
        "cached_tokens": 0,
    }
    return extract_json(resp["message"]["content"]), usage


def chat_stream(system, history, provider=None, model=None):
    """Диалог с потоковой отдачей: отдаёт куски текста по мере генерации."""
    provider = resolve_provider(provider)
    model = model or default_model(provider)
    msgs = [{"role": m["role"], "content": m["content"]} for m in history]

    if provider == "anthropic":
        client = _anthropic_client()
        try:
            with client.messages.stream(
                model=model,
                max_tokens=_MAX_TOKENS,
                system=system,
                output_config={"effort": "medium"},
                messages=msgs,
            ) as stream:
                for text in stream.text_stream:
                    yield text
        except Exception as e:
            raise LLMError(f"Anthropic API: {e}") from e
        return

    if provider == "deepseek":
        client = _deepseek_client()
        try:
            stream = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system}] + msgs,
                stream=True,
                temperature=0.4,
                max_tokens=_MAX_TOKENS,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
        except Exception as e:
            raise LLMError(f"DeepSeek API: {e}") from e
        return

    client = _ollama_client(timeout=600)
    messages = [{"role": "system", "content": system}] + msgs
    try:
        try:
            stream = client.chat(model=model, messages=messages, stream=True,
                                 think=False, options={"temperature": 0.4})
        except TypeError:
            stream = client.chat(model=model, messages=messages, stream=True,
                                 options={"temperature": 0.4})
        for chunk in stream:
            msg = chunk["message"]
            delta = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)
            if delta:
                yield delta
    except Exception as e:
        raise LLMError(f"Ollama: {e}") from e
