"""OpenRouter client (Sonnet 5.5 primary, fallback model routing used by the SRE agent)."""
import time
from openai import OpenAI
from . import config


class LLMError(Exception):
    def __init__(self, msg, status=None):
        super().__init__(msg); self.status = status


_client = None


def client():
    global _client
    if _client is None:
        if not config.OPENROUTER_API_KEY:
            raise LLMError("OPENROUTER_API_KEY missing in .env")
        _client = OpenAI(api_key=config.OPENROUTER_API_KEY, base_url=config.OPENROUTER_BASE_URL, timeout=90, max_retries=0)
    return _client


def chat(messages, model=None, temperature=0.0, max_tokens=1500, effort="low"):
    """Returns dict(text, prompt_tokens, completion_tokens, latency_ms, model)."""
    model = model or config.PRIMARY_MODEL
    t0 = time.time()
    try:
        r = client().chat.completions.create(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens,
                                           extra_body={"reasoning": {"effort": effort}})   # reasoning cannot be disabled on Sonnet 5.5
    except Exception as e:  # surface HTTP status so SRE can detect 429s
        raise LLMError(str(e)[:300], getattr(e, "status_code", None))
    u = r.usage
    return {"text": r.choices[0].message.content or "", "prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens,
            "latency_ms": (time.time() - t0) * 1000, "model": model}
