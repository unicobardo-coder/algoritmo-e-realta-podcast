import datetime
import io
import os
import re
import subprocess
import tempfile
import time
import wave
from pathlib import Path

from google import genai
from google.genai import types

OPENING_LINE = (
    "Benvenuti ad algoritmo e realtà. Questo è un podcast di Luigi Schiavello che si pone l'obiettivo di spiegare con parole di tutti i giorni la rivoluzione che stiamo vivendo riguardante l'intelligenza artificiale."
    "Se ti piace metti mi piace o segui."
)

PODCAST_TITLE = os.environ.get("PODCAST_TITLE", "Algoritmo e Realtà")
TEXT_MODEL = os.environ.get("GEMINI_TEXT_MODEL", "gemini-2.5-flash")
TTS_MODEL = os.environ.get("GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts")

TTS_VOICE = os.environ.get("GEMINI_TTS_VOICE", "Puck")

EPISODES_DIR = Path(os.environ.get("EPISODES_DIR", "episodes"))
MAX_CHUNK_CHARS = int(os.environ.get("TTS_MAX_CHARS", "2200"))
CHUNK_PAUSE_SEC = float(os.environ.get("TTS_CHUNK_PAUSE_SEC", "25"))
MIN_BODY_WORDS = int(os.environ.get("MIN_BODY_WORDS", "350"))


def parse_retry_delay(message: str, default_sec: float) -> float:
    patterns = [
        r"retry in\s+([0-9]+(?:\.[0-9]+)?)s",
        r"retryDelay['\"]?\s*[:=]\s*['\"]?([0-9]+(?:\.[0-9]+)?)s",
    ]
    for pattern in patterns:
        match = re.search(pattern, message, re.IGNORECASE)
        if match:
            return float(match.group(1)) + 3.0
    return default_sec


def retry_call(fn, *args, max_retries: int = 6, base_backoff: float = 10.0, **kwargs):
    for attempt in range(1, max_retries + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            msg = str(exc)
            is_quota_daily = (
                "GenerateRequestsPerDay" in msg
                or "per day limit exceeded" in msg.lower()
            )
            is_429 = "429" in msg or "RESOURCE_EXHAUSTED" in msg
            is_503 = "503" in msg or "UNAVAILABLE" in msg

            if is_quota_daily:
                raise RuntimeError(
                    "Quota giornaliera Gemini esaurita (RPD). Riprova dopo il reset."
                ) from exc

            if not (is_429 or is_503) or attempt == max_retries:
                raise

            if is_429:
                wait_sec = parse_retry_delay(msg, max(25.0, base_backoff * attempt))
            else:
                wait_sec = min(120.0, base_backoff * (2 ** (attempt - 1)))

            print(
                f"[retry {attempt}/{max_retries}] Errore temporaneo "
                f"({'429' if is_429 else '503'}), attendo {wait_sec:.1f}s..."
            )
            time.sleep(wait_sec)


def ensure_opening(script_text: str) -> str:
    cleaned = script_text.strip()
    cleaned = re.sub(
        r"^(Questo è un podcast di Luigi Schiavello\.\s*Se ti piace metti mi piace o segui\.\s*)+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    return f"{OPENING_LINE}\n\n{cleaned}"


def split_chunks(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > max_chars:
            sentences = re.split(r"(?<=[.!?])\s+", para)
            for sent in sentences:
                candidate = f"{current} {sent}".strip() if current else sent
                if len(candidate) <= max_chars:
                    current = candidate
                else:
                    if current:
                        chunks.append(current)
                    current = sent
            continue

        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = para

    if current:
        chunks.append(current)

    return chunks


def generate_script(client: genai.Client, today_str: str) -> tuple[str, str]:
    prompt = (
        f"Scrivi una puntata quotidiana in italiano del podcast '{PODCAST_TITLE}' "
        f"per la data {today_str}. Argomenti: intelligenza artificiale, automazione, "
        "ingegneria, affidabilità dei sistemi e impatto reale. "
        "Stile chiaro, diretto, naturale per l'ascolto (circa 4-5 minuti, almeno "
        f"{MIN_BODY_WORDS} parole). Non usare elenchi puntati, markdown o "
        "istruzioni di regia. Rispondi esattamente con questo formato:\n"
        "TITOLO: <titolo breve>\n"
        "TESTO:\n<copione completo>"
    )

    def _call_text():
        return client.models.generate_content(
            model=TEXT_MODEL,
            contents=prompt,
        )

    response = retry_call(_call_text)
    raw = (response.text or "").strip()

    title = f"{PODCAST_TITLE} ({today_str})"
    body = raw

    title_match = re.search(r"^TITOLO:\s*(.+)$", raw, re.MULTILINE)
    body_match = re.search(r"^TESTO:\s*\n([\s\S]+)$", raw, re.MULTILINE)
    if title_match:
        title = title_match.group(1).strip()
    if body_match:
        body = body_match.group(1).strip()

    full_script = ensure_opening(body)
    return title, full_script


def pcm_or_wav_to_wav_bytes(data: bytes, mime_type: str = "") -> bytes:
    if data[:4] == b"RIFF":
        return data
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(data)
    return buf.getvalue()


def _extract_audio_bytes(response) -> bytes:
    candidates = response.candidates or []
    for cand in candidates:
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            inline = getattr(part, "inline_data", None)
            if inline and getattr(inline, "data", None):
                raw_bytes = inline.data
                if isinstance(raw_bytes, str):
                    import base64
                    raw_bytes = base64.b64decode(raw_bytes)
                mime = getattr(inline, "mime_type", "") or ""
                return pcm_or_wav_to_wav_bytes(raw_bytes, mime)
    raise RuntimeError("Nessun dato audio restituito dal modello TTS.")


def tts_chunk_to_wav(client: genai.Client, text: str) -> bytes:
    def _tts_call_with_voice():
        return client.models.generate_content(
            model=TTS_MODEL,
            contents=text,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                            voice_name=TTS_VOICE
                        )
                    )
                ),
            ),
        )

    try:
        response = retry_call(_tts_call_with_voice)
        return _extract_audio_bytes(response)
    except Exception as exc:
        msg = str(exc)
        if "speechConfig" in msg or "Cannot find field" in msg:
            print(
                "[fallback TTS] Il modello non accetta speech_config; "
                "riprovo con solo response_modalities=['AUDIO']."
            )

            def _tts_call_audio_only():
                return client.models.generate_content(
                    model=TTS_MODEL,
                    contents=text,
                    config=types.GenerateContentConfig(
                        response_modalities=["AUDIO"],
                    ),
                )

            response = retry_call(_tts_call_audio_only)
            return _extract_audio_bytes(response)
        raise


def assemble_mp3(wav_paths: list[Path], output_mp3: Path) -> None:
    output_mp3.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as concat_file:
        for wav in wav_paths:
            concat_file.write(f"file '{wav.resolve().as_posix()}'\n")
        concat_path = Path(concat_file.name)

    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f", "concat",
                "-safe", "0",
                "-i", str(concat_path),
                "-codec:a", "libmp3lame",
                "-b:a", "128k",
                str(output_mp3),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    finally:
        concat_path.unlink(missing_ok=True)


def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Variabile d'ambiente GEMINI_API_KEY mancante.")

    now = datetime.datetime.now(datetime.timezone.utc)
    date_prefix = now.strftime("%Y%m%d")
    today_label = now.strftime("%d/%m/%Y")

 
    client = genai.Client(
        api_key=api_key,
        http_options={"api_version": "v1beta"},
    )

    title, script = generate_script(client, today_label)

    chunks = split_chunks(script, max_chars=MAX_CHUNK_CHARS)
    print(f"Generazione audio in {len(chunks)} blocchi TTS (pausa {CHUNK_PAUSE_SEC}s)...")

    wav_paths: list[Path] = []
    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        for idx, chunk in enumerate(chunks, start=1):
            wav_bytes = tts_chunk_to_wav(client, chunk)
            wav_path = tmp_dir / f"chunk_{idx:03d}.wav"
            wav_path.write_bytes(wav_bytes)
            wav_paths.append(wav_path)
            print(f"Blocco {idx}/{len(chunks)} completato.")

            if idx < len(chunks) and CHUNK_PAUSE_SEC > 0:
                time.sleep(CHUNK_PAUSE_SEC)

        mp3_path = EPISODES_DIR / f"{date_prefix}_algoritmo-e-realta.mp3"
        assemble_mp3(wav_paths, mp3_path)

    txt_path = mp3_path.with_suffix(".txt")
    txt_path.write_text(f"Titolo: {title}\n\n{script}\n", encoding="utf-8")
    print(f"Episodio salvato in {mp3_path} e testo in {txt_path}.")


if __name__ == "__main__":
    main()
