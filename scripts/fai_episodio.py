import datetime
import os
import pathlib
import subprocess
import tempfile
import wave
from google import genai
from google.genai import types
from google.genai.errors import ClientError

OPENING = "Questo è un podcast di Luigi Schiavello. Se ti piace metti mi piace o segui. "

SCRIPT_BODY = """
Bentornati su Algoritmo e Realtà. Oggi parliamo dell'ultimo miglio dell'automazione:
quando il modello ha già scritto tutto, il vero lavoro è trasformare quel testo in un file
pronto da pubblicare senza intoppi.
"""

OUT_DIR = pathlib.Path(os.environ.get("OUT_DIR", "mp3_out"))
PREFERRED_MODELS = [
    os.environ.get("GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts"),
    "gemini-2.5-flash-native-audio-preview-12-2025",
    "gemini-2.0-flash-exp",
]
VOICE = os.environ.get("GEMINI_TTS_VOICE", "Charon")


def _discover_audio_models(client: genai.Client) -> list[str]:
    found = []
    try:
        for m in client.models.list():
            name = (getattr(m, "name", "") or "").replace("models/", "")
            if any(k in name.lower() for k in ("tts", "audio", "flash")):
                if name not in found:
                    found.append(name)
    except Exception:
        pass
    return found


def _try_generate(client: genai.Client, model: str, full_text: str):
    config_with_voice = types.GenerateContentConfig(
        response_modalities=["AUDIO"],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=VOICE)
            )
        ),
    )
    try:
        return client.models.generate_content(
            model=model,
            contents=full_text,
            config=config_with_voice,
        )
    except ClientError as exc:
        msg = str(exc)
        if "speechConfig" in msg or "INVALID_ARGUMENT" in msg:
            return client.models.generate_content(
                model=model,
                contents=full_text,
                config=types.GenerateContentConfig(response_modalities=["AUDIO"]),
            )
        raise


def _synthesize_with_fallback(api_key: str, full_text: str):
    candidates = [m for m in PREFERRED_MODELS if m]
    last_err = None

    for api_ver in ("v1beta", "v1alpha"):
        client = genai.Client(api_key=api_key, http_options={"api_version": api_ver})
        discovered = _discover_audio_models(client)
        ordered = []
        for m in candidates + discovered:
            if m not in ordered:
                ordered.append(m)

        for model in ordered:
            try:
                resp = _try_generate(client, model, full_text)
                parts = resp.candidates[0].content.parts if resp.candidates else []
                inline = next((p.inline_data for p in parts if getattr(p, "inline_data", None)), None)
                if inline and inline.data:
                    print(f"Uso modello TTS: {model} (api_version={api_ver})")
                    return inline
            except Exception as exc:
                last_err = exc
                continue

    raise RuntimeError(f"Nessun modello TTS/AUDIO disponibile per la chiave. Ultimo errore: {last_err}")


def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Manca GEMINI_API_KEY nell'ambiente.")

    full_text = OPENING + " ".join(SCRIPT_BODY.split())
    if OPENING.strip() not in full_text:
        raise RuntimeError("Apertura obbligatoria mancante.")

    inline = _synthesize_with_fallback(api_key, full_text)
    audio_bytes = inline.data
    mime = (inline.mime_type or "").lower()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    today = datetime.date.today().strftime("%Y%m%d")
    mp3_path = OUT_DIR / f"{today}_algoritmo-e-realta.mp3"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = pathlib.Path(tmp)
        if "mpeg" in mime or "mp3" in mime:
            mp3_path.write_bytes(audio_bytes)
            print("Salvato MP3 diretto:", mp3_path)
            return

        wav_path = tmp_path / "raw.wav"
        if "wav" in mime:
            wav_path.write_bytes(audio_bytes)
        else:
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(24000)
                wf.writeframes(audio_bytes)

        try:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", str(wav_path),
                    "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
                    "-b:a", "192k", str(mp3_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            print("Salvato MP3 normalizzato:", mp3_path)
        except FileNotFoundError:
            fallback_wav = OUT_DIR / f"{today}_algoritmo-e-realta.wav"
            fallback_wav.write_bytes(wav_path.read_bytes())
            print("ffmpeg non trovato: salvato WAV di riserva in", fallback_wav)


if __name__ == "__main__":
    main()
