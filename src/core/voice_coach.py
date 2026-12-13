import io
import json
import os
import re
import tempfile
import urllib.request
from pathlib import Path
from typing import Optional, Tuple

_KOKORO_INSTANCE = None
_MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "kokoro"
_ONNX_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
_VOICES_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"

def _resolve_groq_key() -> str:
    try:
        import streamlit as st
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        if get_script_run_ctx() is not None:
            return (st.session_state.get("user_groq_api_key") or "").strip()
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY", "").strip()

def ensure_kokoro_models() -> Tuple[Path, Path]:
    _MODEL_DIR.mkdir(parents=True, exist_ok=True)
    onnx_file = _MODEL_DIR / "kokoro-v1.0.onnx"
    voices_file = _MODEL_DIR / "voices-v1.0.bin"
    if not onnx_file.exists():
        urllib.request.urlretrieve(_ONNX_URL, str(onnx_file))
    if not voices_file.exists():
        urllib.request.urlretrieve(_VOICES_URL, str(voices_file))
    return onnx_file, voices_file

def transcribe_audio_whisper(audio_bytes: bytes, filename: str = "answer.wav") -> Tuple[str, str]:
    if not audio_bytes:
        return "", "No audio captured."
    api_key = _resolve_groq_key()
    err_msg = "GROQ_API_KEY not set."
    if api_key:
        try:
            from groq import Groq
            client = Groq(api_key=api_key)
            resp = client.audio.transcriptions.create(file=(filename, audio_bytes), model="whisper-large-v3-turbo", response_format="text", language="en")
            text = resp.strip() if isinstance(resp, str) else getattr(resp, "text", "").strip()
            if text:
                return text, "Groq Whisper ^(whisper-large-v3-turbo^)"
        except Exception as exc:
            err_msg = f"Groq Whisper error: {exc}"
    try:
        from faster_whisper import WhisperModel
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        try:
            model = WhisperModel("base", device="cpu", compute_type="int8")
            segments, _ = model.transcribe(tmp_path, beam_size=1)
            text = " ".join(s.text.strip() for s in segments).strip()
            if text:
                return text, "Local faster-whisper ^(base^)"
        finally:
            Path(tmp_path).unlink(missing_ok=True)
    except Exception:
        pass
    return "", err_msg

def _get_kokoro():
    global _KOKORO_INSTANCE
    if _KOKORO_INSTANCE is not None:
        return _KOKORO_INSTANCE
    from kokoro_onnx import Kokoro
    onnx_file, voices_file = ensure_kokoro_models()
    _KOKORO_INSTANCE = Kokoro(str(onnx_file), str(voices_file))
    return _KOKORO_INSTANCE

def synthesize_interviewer_voice(text: str, voice: str = 'af_bella', speed: float = 1.02) -> Tuple[Optional[bytes], str, str]:
    clean_text = ' '.join((text or '').split()).strip()
    if not clean_text:
        return None, 'audio/wav', 'Empty text'
    try:
        import soundfile as sf
        kokoro = _get_kokoro()
        samples, sample_rate = kokoro.create(clean_text, voice=voice, speed=speed, lang='en-us')
        buf = io.BytesIO()
        sf.write(buf, samples, sample_rate, format='WAV')
        return buf.getvalue(), 'audio/wav', f'Kokoro-82M ({voice})'
    except Exception:
        pass
    _edge_voices = {'af_bella': 'en-US-JennyNeural', 'af_sarah': 'en-US-AriaNeural', 'am_adam': 'en-US-GuyNeural', 'am_michael': 'en-US-ChristopherNeural', 'bf_emma': 'en-GB-SoniaNeural', 'bm_george': 'en-GB-RyanNeural'}
    try:
        import asyncio, edge_tts
        ev = _edge_voices.get(voice, 'en-US-JennyNeural')
        async def _run_edge():
            comm = edge_tts.Communicate(clean_text, ev)
            out = bytearray()
            async for chunk in comm.stream():
                if chunk['type'] == 'audio':
                    out.extend(chunk['data'])
            return bytes(out)
        try:
            audio_bytes = asyncio.run(_run_edge())
        except RuntimeError:
            loop = asyncio.new_event_loop()
            audio_bytes = loop.run_until_complete(_run_edge())
            loop.close()
        if audio_bytes:
            return audio_bytes, 'audio/mp3', f'Edge Neural TTS ({ev} / {voice})'
    except Exception:
        pass
    try:
        from gtts import gTTS
        buf = io.BytesIO()
        tts = gTTS(text=clean_text, lang='en', slow=False)
        tts.write_to_fp(buf)
        return buf.getvalue(), 'audio/mp3', f'Cloud TTS Fallback (gTTS / {voice})'
    except Exception as fallback_err:
        return None, 'audio/wav', f'TTS unavailable: {fallback_err}'

def _pick_active_groq_chat_model(client) -> str:
    preferred = ("openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3-32b", "llama-3.3-70b-versatile")
    try:
        available = [m.id for m in client.models.list().data if getattr(m, "id", None) and not any(k in m.id.lower() for k in ("whisper", "guard", "safeguard", "tts", "embed"))]
        for pref in preferred:
            if pref in available:
                return pref
        if available:
            return available[0]
    except Exception:
        pass
    return "openai/gpt-oss-120b"

def evaluate_and_advance_interview(job_title: str, company: str, job_description: str, resume_context: str, history: list, candidate_answer: str) -> dict:
    api_key = _resolve_groq_key()
    if not api_key:
        return {"feedback": "Enter your Groq API Key in the sidebar to enable live coaching.", "score": "N/A", "next_question": "Could you walk me through your most relevant leadership achievement for this role?"}
    _last_q = next((t["content"] for t in reversed(history) if t.get("role") == "interviewer"), "Could you walk me through your most relevant leadership achievement for this role?")
    _norm_ans = re.sub(r"[^a-z0-9\s]", "", (candidate_answer or "").lower()).strip()
    _repeat_phrases = ("repeat", "say that again", "come again", "pardon", "didnt catch", "didn t catch", "restate", "what was the question", "once more")
    if len(_norm_ans.split()) <= 12 and any(ph in _norm_ans for ph in _repeat_phrases):
        return {"feedback": "No problem at all - repeating the current question without scoring.", "score": "N/A", "next_question": _last_q}
    from groq import Groq
    client = Groq(api_key=api_key)
    rules = "Strict Grounding Rules: ONLY reference facts in CANDIDATE VERIFIED RESUME CONTEXT or CANDIDATE LATEST ANSWER. Never invent unverified domain experience (such as trading, mark-to-market, valuation, or precious metals). If a scenario was not encountered, acknowledge candor and pivot to transferable governance, QA, or operational risk experience."
    recent_turns = chr(10).join(f"{d['role'].upper()}: {d['content']}" for d in history[-6:])
    prompt = f"Interviewer for {job_title} at {company}.\n\nJD: {job_description[:1800]}\n\nResume: {resume_context[:2200]}\n\nHistory: {recent_turns}\n\nAnswer: {candidate_answer}\n\n{rules}\n\nReturn ONLY JSON with keys feedback, score, next_question."
    _active_model = _pick_active_groq_chat_model(client)
    resp = client.chat.completions.create(model=_active_model, messages=[{"role": "user", "content": prompt}], temperature=0.35, response_format={"type": "json_object"})
    raw = resp.choices[0].message.content or "{}"
    data = json.loads(raw)
    return {"feedback": data.get("feedback", "Solid structure; anchor your impact with a concrete KPI."), "score": str(data.get("score", "8/10")), "next_question": data.get("next_question", "How would you approach your first 90 days in this role?")}
