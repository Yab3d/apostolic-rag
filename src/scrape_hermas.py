"""
scrape_hermas.py — fills all Shepherd of Hermas md files from New Advent
"""
import requests, re, time
from bs4 import BeautifulSoup
from pathlib import Path

BASE = Path.home() / "Documents" / "ancient-glow-pages" / "public" / "content" / "writings" / "shepherd-of-hermas"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; research bot)"}

URLS = {
    "visions":      "https://www.newadvent.org/fathers/02011.htm",
    "commandments": "https://www.newadvent.org/fathers/02012.htm",
    "similitudes":  "https://www.newadvent.org/fathers/02013.htm",
}

def fetch(url):
    r = requests.get(url, headers=HEADERS, timeout=15)
    return BeautifulSoup(r.text, "html.parser")

def clean(text):
    text = text.replace('\u201c','"').replace('\u201d','"')
    text = text.replace('\u2018',"'").replace('\u2019',"'")
    text = text.replace('\u2014',' — ').replace('\u2013','–')
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    text = re.sub(r' {2,}', ' ', text)
    text = re.sub(r'\s+([.,;:!?])', r'\1', text)
    text = re.sub(r'([.,;:!?])([A-Za-z])', r'\1 \2', text)
    return text.strip()

def get_paragraphs(tag):
    paras = []
    for sib in tag.find_next_siblings():
        if sib.name in ["h1","h2","h3","h4"]:
            break
        if sib.name == "p":
            for sup in sib.find_all("sup"): sup.decompose()
            for a in sib.find_all("a"): a.replace_with(a.get_text())
            text = clean(sib.get_text(separator=" ", strip=True))
            if text and len(text) > 10:
                paras.append(text)
    return paras

def write(path, heading, paras):
    if not path.exists():
        print(f"    ⚠️  SKIP (not found): {path.relative_to(BASE)}")
        return
    if not paras:
        print(f"    ⚠️  SKIP (no content): {path.relative_to(BASE)}")
        return
    content = "\n\n".join(paras)
    path.write_text(f"## {heading}\n\n{content}\n", encoding="utf-8")
    print(f"    ✅ {path.relative_to(BASE)} ({len(content)} chars)")

def scrape_section(soup, section_name, folder_prefix, label_singular, grouped_folder=None, grouped_label=None, grouped_pattern=None):
    """
    Generic scraper for visions / commandments / similitudes.
    h2 = "Vision 1" / "Commandment 1" / "Similitude 1"
    h3 = "Chapter 1" etc
    """
    print(f"\n=== {section_name.upper()} ===")
    current_num = None
    current_folder = None
    current_label = None

    for tag in soup.find_all(["h2","h3"]):
        text = tag.get_text(strip=True)

        if tag.name == "h2":
            # Check for grouped pattern e.g. "Commandments 1, 2, 3"
            if grouped_pattern and re.search(grouped_pattern, text, re.IGNORECASE):
                current_num = "grouped"
                current_folder = BASE / folder_prefix / grouped_folder
                current_label = grouped_label
                print(f"\n  {current_label}")
                paras = get_paragraphs(tag)
                if paras:
                    write(current_folder / "introduction.md",
                          f"{current_label} — Introduction", paras)
                continue

            # Match "Vision 1", "Commandment 4", "Similitude 9" etc
            m = re.match(rf'{label_singular}\s+(\d+)', text, re.IGNORECASE)
            if not m:
                continue

            current_num = int(m.group(1))
            current_folder = BASE / folder_prefix / f"{label_singular.lower()}-{current_num}"
            current_label = f"{label_singular} {current_num}"
            print(f"\n  {current_label}")

            # Paragraphs directly under h2 → introduction.md
            paras = get_paragraphs(tag)
            if paras:
                write(current_folder / "introduction.md",
                      f"{current_label} — Introduction", paras)

        elif tag.name == "h3" and current_num is not None:
            m = re.match(r'Chapter\s+(\d+)', text, re.IGNORECASE)
            if not m:
                continue
            chap_num = int(m.group(1))
            paras = get_paragraphs(tag)
            write(current_folder / f"chapter-{chap_num:02d}.md",
                  f"{current_label}, Chapter {chap_num}", paras)

# ── Visions ────────────────────────────────────────────────────────────────────
print("Fetching Visions...")
soup = fetch(URLS["visions"])
scrape_section(soup,
    section_name="Visions",
    folder_prefix="visions",
    label_singular="Vision")

time.sleep(1)

# ── Commandments ───────────────────────────────────────────────────────────────
print("\nFetching Commandments...")
soup = fetch(URLS["commandments"])

# First check actual headings
print("Headings found:")
for t in soup.find_all(["h2","h3"]):
    print(f"  <{t.name}>: {t.get_text(strip=True)[:60]}")

scrape_section(soup,
    section_name="Commandments",
    folder_prefix="commandments",
    label_singular="Commandment",
    grouped_folder="commandments-1-3",
    grouped_label="Commandments 1–3",
    grouped_pattern=r'commandments?\s+1')

time.sleep(1)

# ── Similitudes ────────────────────────────────────────────────────────────────
print("\nFetching Similitudes...")
soup = fetch(URLS["similitudes"])

print("Headings found:")
for t in soup.find_all(["h2","h3"]):
    print(f"  <{t.name}>: {t.get_text(strip=True)[:60]}")

scrape_section(soup,
    section_name="Similitudes",
    folder_prefix="similitudes",
    label_singular="Similitude",
    grouped_folder="similitudes-2-4",
    grouped_label="Similitudes 2–4",
    grouped_pattern=r'similitudes?\s+2')

print("\n\n🎉 Done!")
