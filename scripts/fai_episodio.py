import datetime
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

from google import genai
from google.genai import types

OPENING = (
    "Questo è un podcast di Luigi Schiavello. "
    "Se ti piace metti mi piace o segui."
)

PROMPTS_DIR = Path(os.environ.get("PROMPTS_DIR", "prompts"))
OUT_DIR = Path(os.environ.get("OUT_DIR", "episodes"))
AUDIO_DIR = Path(os.environ.get("AUDIO_DIR", "audio"))

TEXT_MODEL = os.environ.get("GEMINI_TEXT_MODEL", "gemini-3.5-flash-lite")
TTS_MODEL = os.environ.get("GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts")

MAX_INTRO_SEC = float(os.environ.get("MAX_INTRO_SEC", "30"))
MAX_OUTRO_SEC = float(os.environ.get("MAX_OUTRO_SEC", "10"))
MIN_TOTAL_SEC = float(os.environ.get("MIN_TOTAL_SEC", "240"))
MIN_BODY_WORDS = int(os.environ.get("MIN_BODY_WORDS", "620"))


def retry_call(func, *args, max_retries=3, backoff=2, **kwargs):
    for attempt in range(max_retries):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            if attempt == max_retries - 1:
                print(f"Tentativi esauriti. Errore finale: {e}")
                raise
            sleep_time = backoff * (2 ** attempt)
            print(f"Errore API (tentativo {attempt+1}/{max_retries}): {e}. Riprovo tra {sleep_time}s...")
            time.sleep(sleep_time)


def run_cmd(args: list[str], input_bytes: bytes | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        args,
        input=input_bytes,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def probe_duration_sec(media_path: Path) -> float:
    res = run_cmd(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json",
            str(media_path),
        ]
    )
    data = json.loads(res.stdout.decode("utf-8"))
    dur = float(data["format"]["duration"])
    if dur <= 0:
        raise RuntimeError(f"Durata non valida per {media_path}")
    return dur


def load_prompt(name: str) -> str:
    path = PROMPTS_DIR / name
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise RuntimeError(f"Prompt vuoto o mancante: {path}")
    return text


def call_text(client: genai.Client, system_instruction: str, user_prompt: str) -> str:
    def _do_call():
        resp = client.models.generate_content(
            model=TEXT_MODEL,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.7,
            ),
        )
        out = (resp.text or "").strip()
        if not out:
            raise RuntimeError("Risposta testuale vuota da Gemini.")
        return out

    return retry_call(_do_call)


def ensure_opening(text: str) -> str:
    cleaned = text.strip()
    if not cleaned.startswith(OPENING):
        cleaned = f"{OPENING} {cleaned}".strip()
    return cleaned


def expand_script_if_too_short(
    client: genai.Client,
    p_scrittura: str,
    p_supervisione: str,
    p_lettura: str,
    script: str,
    today: str,
) -> str:
    words = len(re.findall(r"\b\w+\b", script))
    if words >= MIN_BODY_WORDS:
        return script

    expanded = call_text(
        client,
        p_scrittura,
        (
            f"Data: {today}. Il copione attuale è troppo corto ({words} parole) per durare almeno 4 minuti.\n"
            f"Espandilo mantenendo l'apertura esatta '{OPENING}', aggiungendo esempi concreti, "
            f"confronti tecnici e una sintesi finale, senza ripetizioni vuote.\n\nCopione:\n{script}"
        ),
    )
    supervised = call_text(
        client,
        p_supervisione,
        f"Controlla completezza, coerenza e apertura '{OPENING}':\n\n{expanded}",
    )
    reading = call_text(
        client,
        p_lettura,
        f"Adatta per TTS senza markdown/elenchi, apertura '{OPENING}':\n\n{supervised}",
    )
    return ensure_opening(reading)


def split_chunks(text: str, max_chars: int = 700) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
    chunks: list[str] = []
    buf = ""

    for p in paras:
        if len(p) > max_chars:
            for s in re.split(r"(?<=[.!?])\s+", p):
                if len(buf) + len(s) + 1 <= max_chars:
                    buf = f"{buf} {s}".strip()
                else:
                    if buf:
                        chunks.append(buf)
                    buf = s
        else:
            if len(buf) + len(p) + 2 <= max_chars:
                buf = f"{buf}\n\n{p}".strip()
            else:
                if buf:
                    chunks.append(buf)
                buf = p
    if buf:
        chunks.append(buf)
    return chunks


def extract_pcm(response) -> bytes:
    for cand in getattr(response, "candidates", None) or []:
        content = getattr(cand, "content", None)
        for part in getattr(content, "parts", None) or []:
            inline = getattr(part, "inline_data", None)
            if inline and isinstance(getattr(inline, "data", None), bytes):
                return inline.data
    raise RuntimeError("Audio assente nella risposta TTS.")


def pcm_to_wav(pcm: bytes, wav_path: Path, rate: int = 24000) -> None:
    run_cmd(
        [
            "ffmpeg", "-y",
            "-f", "s16le", "-ar", str(rate), "-ac", "1", "-i", "pipe:0",
            str(wav_path),
        ],
        input_bytes=pcm,
    )


def prepare_stinger(source_path: Path, out_wav: Path, max_sec: float, fallback_freq: float, fallback_sec: float) -> float:
    if source_path.exists() and source_path.stat().st_size > 0:
        run_cmd(
            [
                "ffmpeg", "-y",
                "-i", str(source_path),
                "-t", f"{max_sec:.2f}",
                "-af", f"afade=t=in:st=0:d=0.4,afade=t=out:st={max(0.0, max_sec - 1.2):.2f}:d=1.2,aresample=24000,aformat=sample_fmts=s16:channel_layouts=mono",
                str(out_wav),
            ]
        )
    else:
        dur = min(fallback_sec, max_sec)
        run_cmd(
            [
                "ffmpeg", "-y",
                "-f", "lavfi",
                "-i", f"sine=frequency={fallback_freq}:duration={dur}",
                "-af", f"volume=0.06,afade=t=in:st=0:d=0.5,afade=t=out:st={max(0.0, dur - 1.0):.2f}:d=1.0,aresample=24000,aformat=sample_fmts=s16:channel_layouts=mono",
                str(out_wav),
            ]
        )

    actual = probe_duration_sec(out_wav)
    if actual > max_sec + 0.25:
        raise RuntimeError(f"Stinger {out_wav.name} supera il limite ({actual:.1f}s > {max_sec:.1f}s)")
    return actual


def normalize_wav_for_concat(src_wav: Path, dst_wav: Path) -> None:
    run_cmd(
        [
            "ffmpeg", "-y",
            "-i", str(src_wav),
            "-af", "aresample=24000,aformat=sample_fmts=s16:channel_layouts=mono",
            str(dst_wav),
        ]
    )


def assemble_episode(intro_wav: Path, body_wavs: list[Path], outro_wav: Path, out_mp3: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        normalized_parts: list[Path] = []
        for idx, wav in enumerate([intro_wav, *body_wavs, outro_wav], start=1):
            norm = tmp_path / f"norm_{idx:03d}.wav"
            normalize_wav_for_concat(wav, norm)
            normalized_parts.append(norm)

        list_all = tmp_path / "all_list.txt"
        list_all.write_text(
            "\n".join(f"file '{p.resolve()}'" for p in normalized_parts),
            encoding="utf-8",
        )
        merged_all = tmp_path / "merged_all.wav"
        run_cmd(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(list_all), "-c", "copy", str(merged_all)]
        )

        run_cmd(
            [
                "ffmpeg", "-y",
                "-i", str(merged_all),
                "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
                "-codec:a", "libmp3lame",
                "-b:a", "128k",
                str(out_mp3),
            ]
        )


def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY mancante.")

    today = datetime.date.today().isoformat()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_mp3 = OUT_DIR / f"{today.replace('-', '')}_algoritmo-e-realta.mp3"

    p_ricerca = load_prompt("01_ricerca.md")
    p_scrittura = load_prompt("02_scrittura.md")
    p_supervisione = load_prompt("03_supervisione.md")
    p_lettura = load_prompt("04_lettura.md")

    client = genai.Client(
        api_key=api_key,
        http_options={"api_version": "v1beta"},
    )

    research = call_text(client, p_ricerca, f"Data: {today}. Prepara note di ricerca per la puntata di oggi.")
    draft = call_text(
        client,
        p_scrittura,
        f"Data: {today}\nApertura obbligatoria: {OPENING}\nScrivi una puntata completa da almeno 650-850 parole.\n\nNote:\n{research}",
    )
    supervised = call_text(
        client,
        p_supervisione,
        f"Revisiona la puntata del {today}. Mantieni l'apertura: {OPENING}\n\nBozza:\n{draft}",
    )
    reading = call_text(
        client,
        p_lettura,
        f"Prepara per TTS mantenendo l'apertura: {OPENING}\n\nTesto:\n{supervised}",
    )
    final_script = ensure_opening(reading)
    final_script = expand_script_if_too_short(
        client, p_scrittura, p_supervisione, p_lettura, final_script, today
    )

    script_txt = OUT_DIR / f"{today.replace('-', '')}_algoritmo-e-realta.txt"
    script_txt.write_text(final_script, encoding="utf-8")

    chunks = split_chunks(final_script, max_chars=700)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        intro_wav = tmp_path / "intro.wav"
        outro_wav = tmp_path / "outro.wav"

        intro_sec = prepare_stinger(AUDIO_DIR / "intro.mp3", intro_wav, MAX_INTRO_SEC, 220.0, 6.0)
        outro_sec = prepare_stinger(AUDIO_DIR / "outro.mp3", outro_wav, MAX_OUTRO_SEC, 330.0, 4.0)

        body_wavs: list[Path] = []
        for i, chunk in enumerate(chunks, start=1):
            def _tts_call():
                return client.models.generate_content(
                    model=TTS_MODEL,
                    contents=chunk,
                    config=types.GenerateContentConfig(
                        response_modalities=["AUDIO"],
                    ),
                )

            resp = retry_call(_tts_call)
            wav_path = tmp_path / f"chunk_{i:03d}.wav"
            pcm_to_wav(extract_pcm(resp), wav_path)
            body_wavs.append(wav_path)

        assemble_episode(intro_wav, body_wavs, outro_wav, out_mp3)

    total_sec = probe_duration_sec(out_mp3)
    if total_sec < MIN_TOTAL_SEC:
        raise RuntimeError(
            f"Episodio troppo corto: {total_sec:.1f}s (minimo richiesto {MIN_TOTAL_SEC:.0f}s)."
        )

    print(
        f"OK: {out_mp3} | intro={intro_sec:.1f}s | outro={outro_sec:.1f}s | "
        f"totale={total_sec:.1f}s | blocchi_tts={len(body_wavs)}"
    )


if __name__ == "__main__":
    main()
