import requests
from bs4 import BeautifulSoup
import time
import re
from pathlib import Path

BASE_PATH = Path.home() / "Documents" / "ancient-glow-pages" / "public" / "content" / "writings"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; research bot)"}

WRITINGS = {
    "first-clement":            "https://www.newadvent.org/fathers/1010.htm",
    "second-clement":           "https://www.newadvent.org/fathers/1011.htm",
    "ignatius-ephesians":       "https://www.newadvent.org/fathers/0104.htm",
    "ignatius-magnesians":      "https://www.newadvent.org/fathers/0105.htm",
    "ignatius-trallians":       "https://www.newadvent.org/fathers/0106.htm",
    "ignatius-romans":          "https://www.newadvent.org/fathers/0107.htm",
    "ignatius-philadelphians":  "https://www.newadvent.org/fathers/0108.htm",
    "ignatius-smyrnaeans":      "https://www.newadvent.org/fathers/0109.htm",
    "ignatius-polycarp":        "https://www.newadvent.org/fathers/0110.htm",
    "polycarp-philippians":     "https://www.newadvent.org/fathers/0136.htm",
    "martyrdom-polycarp":       "https://www.newadvent.org/fathers/0102.htm",
    "didache":                  "https://www.newadvent.org/fathers/0714.htm",
    "epistle-barnabas":         "https://www.newadvent.org/fathers/0124.htm",
    "epistle-diognetus":        "https://www.newadvent.org/fathers/0101.htm",
    "shepherd-of-hermas":       "https://www.newadvent.org/fathers/0201.htm",
}

def fetch_page(url: str) -> BeautifulSoup:
    r = requests.get(url, headers=HEADERS, timeout=15)
    r.raise_for_status()
    return BeautifulSoup(r.text, "html.parser")

def clean_text(text: str) -> str:
    # Fix curly/smart quotes → straight quotes
    text = text.replace('\u201c', '"').replace('\u201d', '"')
    text = text.replace('\u2018', "'").replace('\u2019', "'")
    text = text.replace('\u2014', ' — ').replace('\u2013', '–')
    # Fix missing spaces between words
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    # Fix double spaces
    text = re.sub(r' {2,}', ' ', text)
    # Fix space before punctuation
    text = re.sub(r'\s+([.,;:!?])', r'\1', text)
    # Fix missing space after punctuation
    text = re.sub(r'([.,;:!?])([A-Za-z])', r'\1 \2', text)
    return text.strip()

def extract_chapters(soup: BeautifulSoup) -> dict[int, tuple[str, str]]:
    chapters = {}
    h2_tags = soup.find_all("h2")

    for h2 in h2_tags:
        heading_text = h2.get_text(strip=True)

        # Match "Chapter N. Title" or "Chapter N"
        match = re.match(r"Chapter\s+(\d+)[.\s]*(.*)", heading_text, re.IGNORECASE)
        if not match:
            continue

        chapter_num = int(match.group(1))
        chapter_title = match.group(2).strip().rstrip('.')

        # Collect all <p> tags after this h2 until next h2 or div
        paragraphs = []
        for sibling in h2.find_next_siblings():
            if sibling.name in ["h2", "h1"]:
                break
            if sibling.name == "p":
                # Remove footnote links cleanly
                for sup in sibling.find_all("sup"):
                    sup.decompose()
                text = sibling.get_text(separator=" ", strip=True)
                text = clean_text(text)
                if text and len(text) > 20:
                    paragraphs.append(text)

        if paragraphs:
            chapters[chapter_num] = (chapter_title, "\n\n".join(paragraphs))

    return chapters

def write_chapter(writing: str, chapter_num: int, title: str, text: str):
    folder = BASE_PATH / writing
    filename = folder / f"chapter-{chapter_num:02d}.md"

    if not filename.exists():
        print(f"  ⚠️  chapter-{chapter_num:02d}.md not found — skipping")
        return

    heading = f"Chapter {chapter_num}" + (f" — {title}" if title else "")
    content = f"## {heading}\n\n{text}\n"
    filename.write_text(content, encoding="utf-8")
    print(f"  ✅ chapter-{chapter_num:02d}.md ({len(text)} chars)")

def scrape_writing(writing: str, url: str):
    print(f"\n{'='*50}")
    print(f"Scraping: {writing}")
    print(f"{'='*50}")

    try:
        soup = fetch_page(url)
        chapters = extract_chapters(soup)

        if not chapters:
            print(f"  ❌ No chapters found")
            return

        print(f"  Found {len(chapters)} chapters")
        for num, (title, text) in sorted(chapters.items()):
            write_chapter(writing, num, title, text)

        time.sleep(2)

    except Exception as e:
        print(f"  ❌ Error: {e}")

def main():
    print("Apostolic Fathers Chapter Scraper")
    print("Source: New Advent (newadvent.org)")
    print(f"Target: {BASE_PATH}")

    for writing, url in WRITINGS.items():
        scrape_writing(writing, url)

    print("\n✅ Done!")

if __name__ == "__main__":
    main()
