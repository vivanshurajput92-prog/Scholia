# core/llm.py
import os
import socket

from dotenv import dotenv_values, load_dotenv

load_dotenv(override=True)

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"

_IPV4_PATCHED = False
_llm_cache: dict = {}


def _force_ipv4() -> None:
    """Optionally force IPv4 DNS resolution if a network stalls on IPv6."""
    global _IPV4_PATCHED
    if _IPV4_PATCHED:
        return
    orig_getaddrinfo = socket.getaddrinfo

    def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        return orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)

    socket.getaddrinfo = _ipv4_getaddrinfo
    _IPV4_PATCHED = True


def _get_env(key: str, default: str = "") -> str:
    val = dotenv_values(".env").get(key) or os.getenv(key) or default
    return val.strip().strip('"').strip("'")


def get_provider() -> str:
    return _get_env("LLM_PROVIDER", "nvidia").lower()


def get_default_model() -> str:
    provider = get_provider()
    if provider == "nvidia":
        return _get_env("NVIDIA_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")
    if provider == "gemini":
        return _get_env("GEMINI_MODEL", "gemini-3.5-flash")
    raise ValueError(f"Unsupported LLM_PROVIDER={provider!r}; use 'nvidia' or 'gemini'.")


DEFAULT_MODEL = get_default_model()
# Backward-compatible alias so existing query/answer.py imports keep working unchanged
DEFAULT_GEMINI_MODEL = DEFAULT_MODEL


def get_llm(
    model: str | None = None,
    temperature: float = 0.1,
    max_output_tokens: int = 4096,
):
    """
    Cached LangChain chat model controlled by LLM_PROVIDER in .env:
      - 'nvidia' -> ChatOpenAI pointed at https://integrate.api.nvidia.com/v1
      - 'gemini' -> ChatGoogleGenerativeAI
    """
    if _get_env("FORCE_IPV4", "false").lower() == "true":
        _force_ipv4()

    provider = get_provider()
    model_name = model or get_default_model()

    if provider == "nvidia":
        enable_thinking = _get_env("NVIDIA_ENABLE_THINKING", "false").lower() == "true"
        key = (provider, model_name, temperature, max_output_tokens, enable_thinking)
        if key not in _llm_cache:
            from langchain_openai import ChatOpenAI

            api_key = _get_env("NVIDIA_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "Missing NVIDIA_API_KEY in Scholia/.env. "
                    "Add NVIDIA_API_KEY=nvapi-... to your .env file."
                )

            extra_body = (
                None
                if enable_thinking
                else {"chat_template_kwargs": {"enable_thinking": False}}
            )

            _llm_cache[key] = ChatOpenAI(
                model=model_name,
                api_key=api_key,
                base_url=NVIDIA_BASE_URL,
                temperature=temperature,
                max_tokens=max_output_tokens,
                frequency_penalty=0.15,
                timeout=60,
                max_retries=3,
                extra_body=extra_body,
            )
        return _llm_cache[key]

    if provider == "gemini":
        key = (provider, model_name, temperature, max_output_tokens)
        if key not in _llm_cache:
            from langchain_google_genai import ChatGoogleGenerativeAI

            api_key = _get_env("GEMINI_API_KEY") or _get_env("GOOGLE_API_KEY")
            if not api_key:
                raise RuntimeError("Missing GOOGLE_API_KEY or GEMINI_API_KEY in Scholia/.env.")
            _llm_cache[key] = ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=api_key,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                timeout=60,
                max_retries=3,
            )
        return _llm_cache[key]

    raise ValueError(f"Unsupported LLM_PROVIDER={provider!r}; use 'nvidia' or 'gemini'.")