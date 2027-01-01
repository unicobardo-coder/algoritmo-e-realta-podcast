import base64
import datetime
import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
import time
import wave
from difflib import SequenceMatcher
from pathlib import Path

from google import genai
from google.genai import types

OPENING_LINE = (
    "Benvenuti ad Algoritmo e Realtà, un posto dove affrontiamo in maniera semplice "
    "temi riguardanti l'intelligenza artificiale. "
    "Questo è un podcast di Luigi Schiavello. "
    "Se ti piace, per favore, metti mi piace o segui."
)

PODCAST_TITLE = os.environ.get("PODCAST_TITLE", "Algoritmo e Realtà")
TEXT_MODEL = os.environ.get("GEMINI_TEXT_MODEL", "gemini-3.5-flash-lite")
TTS_MODEL = os.environ.get("GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts")
TTS_FALLBACK_MODEL = os.environ.get("GEMINI_TTS_FALLBACK_MODEL", "")
TTS_VOICE = os.environ.get("GEMINI_TTS_VOICE", "Fenrir")
API_VERSION = os.environ.get("GEMINI_API_VERSION", "v1beta")

EPISODES_DIR = Path(os.environ.get("EPISODES_DIR", "episodes"))
NEWS_HISTORY_PATH = Path(
    os.environ.get("NEWS_HISTORY_PATH", str(EPISODES_DIR / "used_news.json"))
)
INTRO_MP3 = Path(os.environ.get("INTRO_MP3", "audio/intro.mp3"))
OUTRO_MP3 = Path(os.environ.get("OUTRO_MP3", "audio/outro.mp3"))

MAX_CHUNK_CHARS = int(os.environ.get("TTS_MAX_CHARS", "2200"))
CHUNK_PAUSE_SEC = float(os.environ.get("TTS_CHUNK_PAUSE_SEC", "25"))

# Nessun limite superiore: accetta episodi ben oltre i 220s, verifica solo il minimo.
MIN_BODY_WORDS = int(os.environ.get("MIN_BODY_WORDS", "650"))
MIN_ESTIMATED_SECONDS = int(os.environ.get("MIN_ESTIMATED_SECONDS", "240"))
WORDS_PER_SECOND = float(os.environ.get("WORDS_PER_SECOND", "2.4"))
MAX_SCRIPT_ATTEMPTS = int(os.environ.get("MAX_SCRIPT_ATTEMPTS", "3"))
SIMILARITY_THRESHOLD = float(os.environ.get("NEWS_SIMILARITY_THRESHOLD", "0.78"))


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def ensure_opening(script_text: str) -> str:
    cleaned = script_text.strip()
    cleaned = re.sub(
        r"^(Benvenuti ad Algoritmo e Realtà[^.]*\.\s*)?"
        r"(Questo è un podcast di Luigi Schiavello\.\s*"
        r"Se ti piace,?\s*(per favore,\s*)?metti mi piace o segui\.\s*)+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    return f"{OPENING_LINE}\n\n{cleaned}"


def verify_opening(script_text: str) -> None:
    expected = _normalize_ws(OPENING_LINE)
    actual = _normalize_ws(script_text)[: len(expected)]
    if actual != expected:
        raise RuntimeError("Apertura obbligatoria mancante o alterata nel copione.")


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


def normalize_text(text: str) -> str:
    lowered = re.sub(r"[^a-z0-9àèéìòù\s]", " ", text.lower())
    return re.sub(r"\s+", " ", lowered).strip()


def news_fingerprint(item: dict) -> str:
    title = normalize_text(str(item.get("title", "")))
    url = normalize_text(str(item.get("url", "")))
    base = url or title
    return hashlib.sha256(base.encode("utf-8")).hexdigest()[:16]


def load_news_history(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and isinstance(data.get("items"), list):
            return data["items"]
    except Exception as exc:
        print(f"[news] Avviso: impossibile leggere {path} ({exc}), riparto da storico vuoto.")
    return []


def save_news_history(path: Path, items: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "count": len(items),
        "items": items,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def filter_unique_news(candidates: list[dict], history: list[dict]) -> list[dict]:
    seen_ids = {str(h.get("id") or news_fingerprint(h)) for h in history}
    seen_titles = [normalize_text(str(h.get("title", ""))) for h in history if h.get("title")]

    unique: list[dict] = []
    for raw in candidates:
        title = str(raw.get("title", "")).strip()
        if not title:
            continue
        norm_title = normalize_text(title)
        item = {
            "id": str(raw.get("id") or news_fingerprint(raw)),
            "title": title,
            "summary": str(raw.get("summary", "")).strip(),
            "source": str(raw.get("source", "")).strip(),
            "url": str(raw.get("url", "")).strip(),
        }
        if item["id"] in seen_ids:
            print(f"[news] Duplicato ignorato (ID già presente): {title}")
            continue

        is_similar = any(
            SequenceMatcher(None, norm_title, prev).ratio() >= SIMILARITY_THRESHOLD
            for prev in seen_titles
            if prev
        )
        if is_similar:
            print(f"[news] Duplicato ignorato (titolo troppo simile): {title}")
            continue

        seen_ids.add(item["id"])
        seen_titles.append(norm_title)
        unique.append(item)

    return unique


def fetch_candidate_news(client: genai.Client, today_str: str, history: list[dict]) -> list[dict]:
    recent_titles = [
        str(h.get("title", "")).strip()
        for h in history[-40:]
        if h.get("title")
    ]
    avoid_block = "\n".join(f"- {t}" for t in recent_titles) if recent_titles else "- nessuna"

    prompt = (
        f"Genera 4 notizie o spunti distinti e concreti per la puntata del {today_str} "
        f"del podcast '{PODCAST_TITLE}' su intelligenza artificiale, automazione, "
        "ingegneria del software e affidabilità dei sistemi.\n"
        "NON ripetere né riformulare questi temi già trattati:\n"
        f"{avoid_block}\n\n"
        "Rispondi SOLO con JSON valido (nessun markdown), formato:\n"
        '{"news":[{"title":"...","summary":"...","source":"...","url":""}]}'
    )

    def _call_news():
        return client.models.generate_content(
            model=TEXT_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )

    response = retry_call(_call_news)
    raw = (response.text or "").strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()

    try:
        parsed = json.loads(raw)
        items = parsed.get("news", []) if isinstance(parsed, dict) else []
    except Exception:
        items = []

    unique_items = filter_unique_news(items, history)
    if not unique_items:
        fallback_title = f"Affidabilità e osservabilità negli agenti AI ({today_str})"
        unique_items = filter_unique_news(
            [
                {
                    "title": fallback_title,
                    "summary": "Come progettare fallback, rate-limit e test di regressione in produzione.",
                    "source": "redazione",
                    "url": "",
                }
            ],
            history,
        )
    return unique_items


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


def estimate_seconds(text: str) -> float:
    words = len(re.findall(r"\b\w+\b", text))
    return words / max(WORDS_PER_SECOND, 0.5)


def generate_script(
    client: genai.Client,
    today_str: str,
    news_items: list[dict],
) -> tuple[str, str]:
    news_summary = "\n".join(
        f"- {n['title']}: {n.get('summary', '')}" for n in news_items
    )

    title = f"{PODCAST_TITLE} ({today_str})"
    best_body = ""
    best_words = 0

    for attempt in range(1, MAX_SCRIPT_ATTEMPTS + 1):
        extra_expansion = ""
        if attempt > 1:
            extra_expansion = (
                f" ATTENZIONE: il tentativo precedente era troppo corto ({best_words} parole). "
                f"Espandi ogni notizia con esempi pratici, casi d'uso, trade-off tecnici e "
                f"conclusioni operative fino a raggiungere ALMENO {MIN_BODY_WORDS} parole."
            )

        prompt = (
            f"Scrivi una puntata quotidiana in italiano del podcast '{PODCAST_TITLE}' "
            f"per la data {today_str} basata ESCLUSIVAMENTE su queste notizie uniche:\n"
            f"{news_summary}\n\n"
            "Stile chiaro, diretto, naturale per l'ascolto. Non usare elenchi puntati, "
            "markdown o istruzioni di regia. "
            f"Lunghezza richiesta: almeno {MIN_BODY_WORDS} parole (circa "
            f"{MIN_ESTIMATED_SECONDS}+ secondi di audio; episodi più lunghi sono accettati)."
            f"{extra_expansion}\n"
            "Rispondi esattamente con questo formato:\n"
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

        body = raw
        title_match = re.search(r"^TITOLO:\s*(.+)$", raw, re.MULTILINE)
        body_match = re.search(r"^TESTO:\s*\n([\s\S]+)$", raw, re.MULTILINE)
        if title_match:
            title = title_match.group(1).strip()
        if body_match:
            body = body_match.group(1).strip()

        words = len(re.findall(r"\b\w+\b", body))
        est_sec = estimate_seconds(body)
        if words > best_words:
            best_words = words
            best_body = body

        print(
            f"[script {attempt}/{MAX_SCRIPT_ATTEMPTS}] parole={words} "
            f"(min {MIN_BODY_WORDS}), stima={est_sec:.0f}s (min {MIN_ESTIMATED_SECONDS}s)"
        )

        if words >= MIN_BODY_WORDS and est_sec >= MIN_ESTIMATED_SECONDS:
            final_script = ensure_opening(body)
            verify_opening(final_script)
            return title, final_script

    raise RuntimeError(
        f"Puntata troppo corta dopo {MAX_SCRIPT_ATTEMPTS} tentativi: "
        f"massimo {best_words} parole (richieste almeno {MIN_BODY_WORDS})."
    )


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
                    raw_bytes = base64.b64decode(raw_bytes)
                mime = getattr(inline, "mime_type", "") or ""
                return pcm_or_wav_to_wav_bytes(raw_bytes, mime)
    raise RuntimeError("Nessun dato audio restituito dal modello TTS.")


def _call_tts_model(client: genai.Client, model_name: str, text: str) -> bytes:
    def _with_voice():
        return client.models.generate_content(
            model=model_name,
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
        response = retry_call(_with_voice)
        return _extract_audio_bytes(response)
    except Exception as exc:
        msg = str(exc)
        if "speechConfig" in msg or "Cannot find field" in msg:
            print(
                f"[fallback TTS] {model_name} non accetta speech_config; "
                "riprovo con solo response_modalities=['AUDIO']."
            )

            def _audio_only():
                return client.models.generate_content(
                    model=model_name,
                    contents=text,
                    config=types.GenerateContentConfig(
                        response_modalities=["AUDIO"],
                    ),
                )

            response = retry_call(_audio_only)
            return _extract_audio_bytes(response)
        raise


def tts_chunk_to_wav(client: genai.Client, text: str) -> bytes:
    try:
        return _call_tts_model(client, TTS_MODEL, text)
    except Exception as exc:
        msg = str(exc)
        if TTS_FALLBACK_MODEL and ("404" in msg or "NOT_FOUND" in msg):
            print(
                f"[fallback TTS] Modello {TTS_MODEL} non trovato (404), "
                f"provo {TTS_FALLBACK_MODEL}."
            )
            return _call_tts_model(client, TTS_FALLBACK_MODEL, text)
        raise


def _probe_duration(media_path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(media_path),
        ],
        text=True,
    )
    return float(json.loads(out)["format"]["duration"])


def _normalize_to_wav(
    input_path: Path,
    output_wav: Path,
    max_sec: float | None = None,
    fade_in_sec: float = 0.0,
    fade_out_sec: float = 0.0,
) -> None:
    effective_dur = _probe_duration(input_path) if max_sec is None else min(_probe_duration(input_path), max_sec)
    filters: list[str] = []

    if fade_in_sec > 0:
        filters.append(f"afade=t=in:st=0:d={min(fade_in_sec, effective_dur / 2):.3f}")
    if fade_out_sec > 0 and max_sec is not None:
        start_fade = max(0.0, effective_dur - fade_out_sec)
        filters.append(f"afade=t=out:st={start_fade:.3f}:d={min(fade_out_sec, effective_dur):.3f}")

    filters.append("loudnorm=I=-16:TP=-1.5:LRA=11")

    cmd = ["ffmpeg", "-y", "-i", str(input_path)]
    if max_sec is not None:
        cmd += ["-t", f"{max_sec:.3f}"]
    cmd += [
        "-af",
        ",".join(filters),
        "-ac",
        "1",
        "-ar",
        "24000",
        "-c:a",
        "pcm_s16le",
        str(output_wav),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def assemble_mp3(
    wav_paths: list[Path],
    output_mp3: Path,
    intro_path: Path = INTRO_MP3,
    outro_path: Path = OUTRO_MP3,
) -> None:
    output_mp3.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as norm_dir_str:
        norm_dir = Path(norm_dir_str)
        ordered_wavs: list[Path] = []

        if intro_path.exists() and intro_path.stat().st_size > 0:
            intro_dur = _probe_duration(intro_path)
            intro_wav = norm_dir / "000_intro.wav"
            capped_intro = min(intro_dur, 30.0)
            _normalize_to_wav(
                intro_path,
                intro_wav,
                max_sec=30.0 if intro_dur > 30.25 else None,
                fade_in_sec=1.0,
                fade_out_sec=2.0 if capped_intro > 3.0 else 0.0,
            )
            ordered_wavs.append(intro_wav)
            print(f"[audio] Intro inclusa: {intro_path} ({capped_intro:.1f}s)")
        else:
            print(f"[audio] Avviso: intro non trovata ({intro_path})")

        for i, wav in enumerate(wav_paths, start=1):
            body_wav = norm_dir / f"body_{i:03d}.wav"
            _normalize_to_wav(wav, body_wav)
            ordered_wavs.append(body_wav)

        if outro_path.exists() and outro_path.stat().st_size > 0:
            outro_dur = _probe_duration(outro_path)
            outro_wav = norm_dir / "999_outro.wav"
            capped_outro = min(outro_dur, 10.0)
            _normalize_to_wav(
                outro_path,
                outro_wav,
                max_sec=10.0 if outro_dur > 10.25 else None,
                fade_in_sec=0.5,
                fade_out_sec=2.0 if capped_outro > 3.0 else 0.0,
            )
            ordered_wavs.append(outro_wav)
            print(f"[audio] Outro inclusa: {outro_path} ({capped_outro:.1f}s)")
        else:
            print(f"[audio] Avviso: outro non trovata ({outro_path})")

        with tempfile.NamedTemporaryFile(
            "w", suffix=".txt", delete=False, encoding="utf-8"
        ) as concat_file:
            for wav in ordered_wavs:
                concat_file.write(f"file '{wav.resolve().as_posix()}'\n")
            concat_path = Path(concat_file.name)

        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_path),
                    "-codec:a",
                    "libmp3lame",
                    "-b:a",
                    "128k",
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

    print(
        f"[config] api_version={API_VERSION} text_model={TEXT_MODEL} "
        f"tts_model={TTS_MODEL} voice={TTS_VOICE}"
    )

    client = genai.Client(
        api_key=api_key,
        http_options={"api_version": API_VERSION},
    )

    history = load_news_history(NEWS_HISTORY_PATH)
    news_items = fetch_candidate_news(client, today_label, history)

    title, script = generate_script(client, today_label, news_items)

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
        assemble_mp3(wav_paths, mp3_path, INTRO_MP3, OUTRO_MP3)

    txt_path = mp3_path.with_suffix(".txt")
    txt_path.write_text(f"Titolo: {title}\n\n{script}\n", encoding="utf-8")

    episode_news_path = EPISODES_DIR / f"{date_prefix}_algoritmo-e-realta.news.json"
    episode_news_path.write_text(
        json.dumps(news_items, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    stamped_items = [
        {**item, "used_at": now.isoformat(), "episode": mp3_path.name}
        for item in news_items
    ]
    save_news_history(NEWS_HISTORY_PATH, history + stamped_items)

    print(
        f"Episodio salvato in {mp3_path}, testo in {txt_path} "
        f"e notizie in {episode_news_path} (storico: {NEWS_HISTORY_PATH})."
    )


if __name__ == "__main__":
    main()
