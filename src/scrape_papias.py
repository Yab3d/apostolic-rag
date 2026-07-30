import requests
from bs4 import BeautifulSoup
import re
from pathlib import Path

BASE_PATH = Path.home() / "Documents" / "ancient-glow-pages" / "public" / "content" / "writings" / "papias-oracles"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; research bot)"}
URL = "https://www.newadvent.org/fathers/0125.htm"

ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5,
         "VI": 6, "VII": 7, "VIII": 8, "IX": 9, "X": 10}

def clean_text(text: str) -> str:
    text = text.replace('\u201c', '"').replace('\u201d', '"')
    text = text.replace('\u2018', "'").replace('\u2019', "'")
    text = text.replace('\u2014', ' — ').replace('\u2013', '–')
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    text = re.sub(r' {2,}', ' ', text)
    text = re.sub(r'\s+([.,;:!?])', r'\1', text)
    text = re.sub(r'([.,;:!?])([A-Za-z])', r'\1 \2', text)
    return text.strip()

def get_paragraphs(h2):
    paragraphs = []
    for sibling in h2.find_next_siblings():
        if sibling.name in ["h1", "h2"]:
            break
        if sibling.name == "p":
            for sup in sibling.find_all("sup"):
                sup.decompose()
            for a in sibling.find_all("a"):
                a.replace_with(a.get_text())
            text = sibling.get_text(separator=" ", strip=True)
            text = clean_text(text)
            if text and len(text) > 10:
                paragraphs.append(text)
    return paragraphs

r = requests.get(URL, headers=HEADERS, timeout=15)
soup = BeautifulSoup(r.text, "html.parser")

print(f"Target folder: {BASE_PATH}")
print(f"Files found: {[f.name for f in sorted(BASE_PATH.iterdir())]}\n")

for h2 in soup.find_all("h2"):
    heading = h2.get_text(strip=True).upper()

    frag_num = ROMAN.get(heading)
    if not frag_num:
        continue

    paragraphs = get_paragraphs(h2)
    if not paragraphs:
        continue

    content = "\n\n".join(paragraphs) + "\n"

    # Fragment I → introduction.md, rest → chapter-XX.md
    if frag_num == 1:
        target = BASE_PATH / "introduction.md"
        md_content = f"## Introduction\n\n{content}"
    else:
        chapter_num = frag_num - 1  # Fragment II → chapter-01, III → chapter-02, etc.
        target = BASE_PATH / f"chapter-{chapter_num:02d}.md"
        md_content = f"## Fragment {frag_num}\n\n{content}"

    if target.exists():
        target.write_text(md_content, encoding="utf-8")
        print(f"  ✅ {target.name} ({len(md_content)} chars)")
    else:
        print(f"  ⚠️  {target.name} — FILE NOT FOUND, skipping")

print("\nDone!")
