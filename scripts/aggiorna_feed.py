import datetime
import email.utils
import json
import os
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

BASE_URL = os.environ.get(
    "PODCAST_BASE_URL",
    "https://unicobardo-coder.github.io/algoritmo-e-realta-podcast/",
).rstrip("/") + "/"

EPISODES_DIR = Path(os.environ.get("EPISODES_DIR", "episodes"))
FEED_PATH = Path(os.environ.get("FEED_PATH", "feed.xml"))

PODCAST_TITLE = os.environ.get("PODCAST_TITLE", "Algoritmo e Realtà")
PODCAST_AUTHOR = os.environ.get("PODCAST_AUTHOR", "Luigi Schiavello")
PODCAST_EMAIL = os.environ.get("PODCAST_EMAIL", "TUO_EMAIL@ESEMPIO.COM")
PODCAST_DESCRIPTION = os.environ.get(
    "PODCAST_DESCRIPTION",
    "Podcast quotidiano su intelligenza artificiale, automazione, ingegneria e realtà.",
)
PODCAST_LANGUAGE = os.environ.get("PODCAST_LANGUAGE", "it")
PODCAST_CATEGORY = os.environ.get("PODCAST_CATEGORY", "Technology")
PODCAST_IMAGE = os.environ.get("PODCAST_IMAGE", f"{BASE_URL}audio/cover.jpg")
INCLUDE_IMAGE = os.environ.get("PODCAST_INCLUDE_IMAGE", "1") == "1"

ITUNES_NS = "http://www.itunes.com/dtds/podcast-1.0.dtd"
ATOM_NS = "http://www.w3.org/2005/Atom"

ET.register_namespace("itunes", ITUNES_NS)
ET.register_namespace("atom", ATOM_NS)


def probe_duration_seconds(mp3_path: Path) -> int | None:
    try:
        res = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-show_entries", "format=duration",
                "-of", "json",
                str(mp3_path),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        data = json.loads(res.stdout.decode("utf-8"))
        dur = float(data["format"]["duration"])
        return max(1, round(dur))
    except Exception:
        return None


def parse_episode_meta(mp3_path: Path) -> tuple[datetime.datetime, str, str]:
    stem = mp3_path.stem  # es. 20261228_algoritmo-e-realta
    m = re.match(r"^(\d{4})(\d{2})(\d{2})", stem)
    if m:
        year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
        dt = datetime.datetime(year, month, day, 7, 0, 0, tzinfo=datetime.timezone.utc)
        date_label = f"{day:02d}/{month:02d}/{year}"
    else:
        dt = datetime.datetime.fromtimestamp(mp3_path.stat().st_mtime, tz=datetime.timezone.utc)
        date_label = dt.strftime("%d/%m/%Y")

    txt_path = mp3_path.with_suffix(".txt")
    description = f"Puntata del {date_label} di {PODCAST_TITLE}."
    title = f"{PODCAST_TITLE} ({date_label})"

    if txt_path.exists() and txt_path.stat().st_size > 0:
        raw = txt_path.read_text(encoding="utf-8").strip()
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        if lines:
            first = lines[0]
            if first.lower().startswith("titolo:"):
                title = first.split(":", 1)[1].strip()
                body = " ".join(lines[1:])
            else:
                title = f"{PODCAST_TITLE} ({date_label})"
                body = " ".join(lines)
            if body:
                description = body[:400] + ("..." if len(body) > 400 else "")

    return dt, title, description


def indent_xml(elem: ET.Element, level: int = 0) -> None:
    pad = "\n" + "  " * level
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = pad + "  "
        for child in elem:
            indent_xml(child, level + 1)
        if not elem[-1].tail or not elem[-1].tail.strip():
            elem[-1].tail = pad
    if level and (not elem.tail or not elem.tail.strip()):
        elem.tail = "\n" + "  " * (level - 1)


def main() -> None:
    EPISODES_DIR.mkdir(parents=True, exist_ok=True)
    mp3_files = sorted(EPISODES_DIR.glob("*.mp3"), reverse=True)

    rss = ET.Element(
        "rss",
        {
            "version": "2.0",
            f"xmlns:itunes": ITUNES_NS,
            f"xmlns:atom": ATOM_NS,
        },
    )
    channel = ET.SubElement(rss, "channel")

    ET.SubElement(channel, "title").text = PODCAST_TITLE
    ET.SubElement(channel, "link").text = BASE_URL
    ET.SubElement(channel, "language").text = PODCAST_LANGUAGE
    ET.SubElement(channel, "description").text = PODCAST_DESCRIPTION

    atom_link = ET.SubElement(channel, f"{{{ATOM_NS}}}link")
    atom_link.set("href", f"{BASE_URL}feed.xml")
    atom_link.set("rel", "self")
    atom_link.set("type", "application/rss+xml")

    ET.SubElement(channel, f"{{{ITUNES_NS}}}author").text = PODCAST_AUTHOR
    owner = ET.SubElement(channel, f"{{{ITUNES_NS}}}owner")
    ET.SubElement(owner, f"{{{ITUNES_NS}}}name").text = PODCAST_AUTHOR
    ET.SubElement(owner, f"{{{ITUNES_NS}}}email").text = PODCAST_EMAIL
    ET.SubElement(channel, f"{{{ITUNES_NS}}}explicit").text = "false"

    category = ET.SubElement(channel, f"{{{ITUNES_NS}}}category")
    category.set("text", PODCAST_CATEGORY)

    if INCLUDE_IMAGE and PODCAST_IMAGE:
        image = ET.SubElement(channel, f"{{{ITUNES_NS}}}image")
        image.set("href", PODCAST_IMAGE)

    for mp3_path in mp3_files:
        size_bytes = mp3_path.stat().st_size
        if size_bytes <= 0:
            continue

        dt, title, description = parse_episode_meta(mp3_path)
        enclosure_url = f"{BASE_URL}{EPISODES_DIR.as_posix().strip('/')}/{mp3_path.name}"

        item = ET.SubElement(channel, "item")
        ET.SubElement(item, "title").text = title
        ET.SubElement(item, "description").text = description
        ET.SubElement(item, "pubDate").text = email.utils.format_datetime(dt)

        guid = ET.SubElement(item, "guid")
        guid.set("isPermaLink", "false")
        guid.text = mp3_path.stem

        enclosure = ET.SubElement(item, "enclosure")
        enclosure.set("url", enclosure_url)
        enclosure.set("length", str(size_bytes))
        enclosure.set("type", "audio/mpeg")

        ET.SubElement(item, f"{{{ITUNES_NS}}}episodeType").text = "full"
        ET.SubElement(item, f"{{{ITUNES_NS}}}explicit").text = "false"

        duration_sec = probe_duration_seconds(mp3_path)
        if duration_sec is not None:
            ET.SubElement(item, f"{{{ITUNES_NS}}}duration").text = str(duration_sec)

    indent_xml(rss)
    tree = ET.ElementTree(rss)
    tree.write(FEED_PATH, encoding="utf-8", xml_declaration=True)
    print(f"Aggiornato {FEED_PATH} con {len(mp3_files)} episodi.")


if __name__ == "__main__":
    main()
