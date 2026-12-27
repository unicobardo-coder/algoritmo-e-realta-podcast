import datetime
import email.utils
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

BASE_URL = os.environ.get("PODCAST_BASE_URL", "").rstrip("/")
EMAIL = os.environ.get("PODCAST_EMAIL", "luigi@example.com")
EPISODES_DIR = Path(os.environ.get("OUT_DIR", "episodes"))
FEED_PATH = Path("feed.xml")


def parse_date_from_name(filename: str) -> datetime.datetime:
    m = re.match(r"^(\d{4})(\d{2})(\d{2})_", filename)
    if m:
        y, mo, d = map(int, m.groups())
        return datetime.datetime(y, mo, d, 6, 0, 0, tzinfo=datetime.timezone.utc)
    return datetime.datetime.now(datetime.timezone.utc)


def main() -> None:
    if not BASE_URL:
        raise RuntimeError("PODCAST_BASE_URL non impostato.")

    mp3_files = sorted(EPISODES_DIR.glob("*.mp3"), reverse=True)
    if not mp3_files:
        raise RuntimeError("Nessun MP3 trovato per aggiornare feed.xml")

    ET.register_namespace("itunes", "http://www.itunes.com/dtds/podcast-1.0.dtd")
    rss = ET.Element(
        "rss",
        {
            "version": "2.0",
            "xmlns:itunes": "http://www.itunes.com/dtds/podcast-1.0.dtd",
        },
    )
    channel = ET.SubElement(rss, "channel")
    ET.SubElement(channel, "title").text = "Algoritmo e Realtà"
    ET.SubElement(channel, "link").text = f"{BASE_URL}/"
    ET.SubElement(channel, "language").text = "it"
    ET.SubElement(channel, "description").text = (
        "Questo è un podcast di Luigi Schiavello. Se ti piace metti mi piace o segui."
    )
    ET.SubElement(channel, "{http://www.itunes.com/dtds/podcast-1.0.dtd}author").text = "Luigi Schiavello"
    owner = ET.SubElement(channel, "{http://www.itunes.com/dtds/podcast-1.0.dtd}owner")
    ET.SubElement(owner, "{http://www.itunes.com/dtds/podcast-1.0.dtd}email").text = EMAIL

    for mp3 in mp3_files:
        dt = parse_date_from_name(mp3.name)
        item = ET.SubElement(channel, "item")
        ET.SubElement(item, "title").text = f"Algoritmo e Realtà — {dt.strftime('%d/%m/%Y')}"
        ET.SubElement(item, "pubDate").text = email.utils.format_datetime(dt)
        ET.SubElement(item, "guid", {"isPermaLink": "false"}).text = mp3.name
        ET.SubElement(
            item,
            "enclosure",
            {
                "url": f"{BASE_URL}/episodes/{mp3.name}",
                "length": str(mp3.stat().st_size),
                "type": "audio/mpeg",
            },
        )

    tree = ET.ElementTree(rss)
    ET.indent(tree, space="  ")
    tree.write(FEED_PATH, encoding="utf-8", xml_declaration=True)
    print(f"Aggiornato {FEED_PATH} con {len(mp3_files)} episodi.")


if __name__ == "__main__":
    main()
