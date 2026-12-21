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
MODEL_TTS = os.environ.get("GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts")
VOICE = os.environ.get("GEMINI_TTS_VOICE", "Charon")


def _synthesize(client: genai.Client, full_text: str):
    try:
        return client.models.generate_content(
            model=MODEL_TTS,
            contents=full_text,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=VOICE)
                    )
                ),
            ),
        )
    except ClientError as exc:
        if "speechConfig" not in str(exc):
            raise
        # Fallback per modelli/endpoint che non accettano speechConfig in generation_config
        return client.models.generate_content(
            model=MODEL_TTS,
            contents=full_text,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
            ),
        )


def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Manca GEMINI_API_KEY nell'ambiente.")

    full_text = OPENING + " ".join(SCRIPT_BODY.split())
    client = genai.Client(api_key=api_key)
    resp = _synthesize(client, full_text)

    part = resp.candidates[0].content.parts[0].inline_data
    audio_bytes = part.data
    mime = (part.mime_type or "").lower()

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
