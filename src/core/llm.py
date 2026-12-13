import os
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
PRIMARY_LLM_MODEL = os.getenv("PRIMARY_LLM_MODEL", "phi3:latest")
FAST_LLM_MODEL = os.getenv("FAST_LLM_MODEL", "phi3:latest")
DEFAULT_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "2500"))


def _resolve_groq_key() -> str:
    try:
        import streamlit as st
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        if get_script_run_ctx() is not None:
            return (st.session_state.get("user_groq_api_key") or "").strip()
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY", "").strip()


def invoke_llm(
    prompt: str,
    system_prompt: Optional[str] = None,
    model: str = PRIMARY_LLM_MODEL,
    temperature: float = 0.2,
    base_url: str = DEFAULT_OLLAMA_URL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> str:
    """Invoke Groq or Gemini API if configured (fast, zero local RAM), else fallback to Ollama."""
    messages: list[tuple[str, str]] = []
    if system_prompt:
        messages.append(("system", system_prompt))
    messages.append(("human", prompt))

    groq_key = _resolve_groq_key()
    gemini_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()

    if groq_key:
        import time
        from langchain_groq import ChatGroq

        groq_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        llm = ChatGroq(
            api_key=groq_key,
            model=groq_model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        _last_err = None
        for _attempt in range(3):
            try:
                response = llm.invoke(messages)
                content = response.content
                return content if isinstance(content, str) else str(content)
            except Exception as _exc:
                _last_err = _exc
                _msg = str(_exc).lower()
                if ("429" in _msg or "rate limit" in _msg or "too many requests" in _msg) and _attempt < 2:
                    time.sleep(2 ** _attempt)
                    continue
                if "401" in _msg or "invalid api key" in _msg or "authentication" in _msg:
                    raise RuntimeError("Groq API key appears invalid or expired. Please check your key in the sidebar.") from _exc
                if "429" in _msg or "rate limit" in _msg or "too many requests" in _msg:
                    raise RuntimeError("Groq API rate limit (429) reached after retries. Please wait a moment and try again.") from _exc
                raise RuntimeError(f"Groq LLM request failed: {_exc}") from _exc
        raise RuntimeError(f"Groq LLM request failed: {_last_err}")

    if gemini_key:
        from langchain_google_genai import ChatGoogleGenerativeAI

        gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        llm = ChatGoogleGenerativeAI(
            google_api_key=gemini_key,
            model=gemini_model,
            temperature=temperature,
            max_output_tokens=max_tokens,
        )
        response = llm.invoke(messages)
        content = response.content
        return content if isinstance(content, str) else str(content)

    from langchain_ollama import ChatOllama

    llm = ChatOllama(
        model=model,
        temperature=temperature,
        base_url=base_url,
        num_predict=max_tokens,
        keep_alive="15m",
    )
    response = llm.invoke(messages)
    content = response.content
    return content if isinstance(content, str) else str(content)
