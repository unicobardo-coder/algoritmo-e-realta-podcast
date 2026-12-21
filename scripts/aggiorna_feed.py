import datetime
import email.utils
import os
import pathlib
import xml.etree.ElementTree as ET

# SOSTITUISCI con il tuo URL di GitHub Pages (con la barra finale /)
BASE_URL = "https://TUO-USERNAME.github.io/NOME-REPO/"

PODCAST_TITLE = "Algoritmo e Realtà"
PODCAST_DESC = "Pillole quotidiane su intelligenza artificiale, tecnologia e automazione."
PODCAST_AUTHOR = "Luigi Schiavello"
PODCAST_LANG = "it"
EPISODES_DIR = pathlib.Path("episodes")
FEED_PATH = pathlib.Path("feed.xml")


def build_feed() -> None:
    EPISODES_DIR.mkdir(parents=True, exist_ok=True)
    mp3_files = sorted(EPISODES_DIR.glob("*.mp3"), reverse=True)

    rss = ET.Element(
        "rss",
        attrib={
            "version": "2.0",
            "xmlns:itunes": "http://www.itunes.com/dtds/podcast-1.0.dtd",
            "xmlns:atom": "http://www.w3.org/2005/Atom",
        },
    )
    channel = ET.SubElement(rss, "channel")
    ET.SubElement(channel, "title").text = PODCAST_TITLE
    ET.SubElement(channel, "link").text = BASE_URL
    ET.SubElement(channel, "description").text = PODCAST_DESC
    ET.SubElement(channel, "language").text = PODCAST_LANG
    ET.SubElement(channel, "itunes:author").text = PODCAST_AUTHOR
    ET.SubElement(
        channel,
        "atom:link",
        attrib={"href": f"{BASE_URL}feed.xml", "rel": "self", "type": "application/rss+xml"},
    )

    for mp3 in mp3_files:
        filename = mp3.name
        size_bytes = mp3.stat().st_size
        date_str = filename[:8] if filename[:8].isdigit() else None
        if date_str:
            dt = datetime.datetime.strptime(date_str, "%Y%m%d").replace(
                hour=6, minute=0, tzinfo=datetime.timezone.utc
            )
            title = f"Algoritmo e Realtà - {dt.strftime('%d/%m/%Y')}"
        else:
            dt = datetime.datetime.fromtimestamp(mp3.stat().st_mtime, tz=datetime.timezone.utc)
            title = f"Algoritmo e Realtà - {mp3.stem}"

        item = ET.SubElement(channel, "item")
        ET.SubElement(item, "title").text = title
        ET.SubElement(item, "description").text = (
            "Questo è un podcast di Luigi Schiavello. Se ti piace metti mi piace o segui."
        )
        ET.SubElement(item, "pubDate").text = email.utils.format_datetime(dt)
        ET.SubElement(item, "guid", attrib={"isPermaLink": "false"}).text = filename
        ET.SubElement(
            item,
            "enclosure",
            attrib={
                "url": f"{BASE_URL}episodes/{filename}",
                "length": str(size_bytes),
                "type": "audio/mpeg",
            },
        )

    tree = ET.ElementTree(rss)
    ET.indent(tree, space="  ")
    tree.write(FEED_PATH, encoding="utf-8", xml_declaration=True)
    print(f"Feed RSS aggiornato con {len(mp3_files)} episodi: {FEED_PATH}")


if __name__ == "__main__":
    build_feed()
