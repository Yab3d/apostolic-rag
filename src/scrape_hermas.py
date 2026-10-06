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


# ── VISIONS ────────────────────────────────────────────────────────────────────
def scrape_visions(soup):
    print("\n=== VISIONS ===")
    current_num = None
    current_folder = None

    for tag in soup.find_all(["h2","h3"]):
        text = tag.get_text(strip=True)

        if tag.name == "h2":
            m = re.match(r'Vision\s+(\d+)', text, re.IGNORECASE)
            if not m:
                continue
            current_num = int(m.group(1))
            current_folder = BASE / "visions" / f"vision-{current_num}"
            print(f"\n  Vision {current_num}")
            paras = get_paragraphs(tag)
            if paras:
                write(current_folder / "introduction.md",
                      f"Vision {current_num} — Introduction", paras)

        elif tag.name == "h3" and current_num is not None:
            m = re.match(r'Chapter\s+(\d+)', text, re.IGNORECASE)
            if not m:
                continue
            chap_num = int(m.group(1))
            paras = get_paragraphs(tag)
            write(current_folder / f"chapter-{chap_num:02d}.md",
                  f"Vision {current_num}, Chapter {chap_num}", paras)


# ── COMMANDMENTS ───────────────────────────────────────────────────────────────
def scrape_commandments(soup):
    print("\n=== COMMANDMENTS ===")
    current_num = None
    current_folder = None

    for tag in soup.find_all(["h2","h3"]):
        text = tag.get_text(strip=True)

        if tag.name == "h2":
            # Must be exact "Commandment N" — use word boundary so
            # "Commandment 1" does NOT match "Commandment 10/11/12"
            m = re.match(r'Commandment\s+(\d+)$', text, re.IGNORECASE)
            if not m:
                continue

            current_num = int(m.group(1))

            # Commandments 1, 2, 3 are grouped in one folder
            if current_num in (1, 2, 3):
                current_folder = BASE / "commandments" / "commandments-1-3"
                label = f"Commandments 1–3"
            else:
                current_folder = BASE / "commandments" / f"commandment-{current_num}"
                label = f"Commandment {current_num}"

            print(f"\n  {label} (from heading: Commandment {current_num})")
            paras = get_paragraphs(tag)
            if paras:
                # For grouped 1-3, only write introduction once (from Commandment 1)
                if current_num in (2, 3):
                    # Append to introduction rather than overwrite
                    intro_path = current_folder / "introduction.md"
                    if intro_path.exists():
                        existing = intro_path.read_text(encoding="utf-8")
                        addition = "\n\n" + "\n\n".join(paras)
                        intro_path.write_text(existing + addition, encoding="utf-8")
                        print(f"    ✅ appended to introduction.md ({len(addition)} chars)")
                    else:
                        write(intro_path, label, paras)
                else:
                    write(current_folder / "introduction.md", label, paras)

        elif tag.name == "h3" and current_num is not None:
            m = re.match(r'Chapter\s+(\d+)', text, re.IGNORECASE)
            if not m:
                continue
            chap_num = int(m.group(1))
            paras = get_paragraphs(tag)
            write(current_folder / f"chapter-{chap_num:02d}.md",
                  f"Commandment {current_num}, Chapter {chap_num}", paras)


# ── SIMILITUDES ────────────────────────────────────────────────────────────────
def scrape_similitudes(soup):
    print("\n=== SIMILITUDES ===")
    current_num = None
    current_folder = None

    for tag in soup.find_all(["h2","h3"]):
        text = tag.get_text(strip=True)

        if tag.name == "h2":
            m = re.match(r'Similitude\s+(\d+)$', text, re.IGNORECASE)
            if not m:
                continue

            current_num = int(m.group(1))

            # Similitudes 2, 3, 4 are grouped in one folder
            if current_num in (2, 3, 4):
                current_folder = BASE / "similitudes" / "similitudes-2-4"
                label = f"Similitudes 2–4"
            else:
                current_folder = BASE / "similitudes" / f"similitude-{current_num}"
                label = f"Similitude {current_num}"

            print(f"\n  {label} (from heading: Similitude {current_num})")
            paras = get_paragraphs(tag)
            if paras:
                if current_num in (3, 4):
                    intro_path = current_folder / "introduction.md"
                    if intro_path.exists():
                        existing = intro_path.read_text(encoding="utf-8")
                        addition = "\n\n" + "\n\n".join(paras)
                        intro_path.write_text(existing + addition, encoding="utf-8")
                        print(f"    ✅ appended to introduction.md ({len(addition)} chars)")
                    else:
                        write(intro_path, label, paras)
                else:
                    write(current_folder / "introduction.md", label, paras)

        elif tag.name == "h3" and current_num is not None:
            m = re.match(r'Chapter\s+(\d+)', text, re.IGNORECASE)
            if not m:
                continue
            chap_num = int(m.group(1))
            paras = get_paragraphs(tag)
            write(current_folder / f"chapter-{chap_num:02d}.md",
                  f"Similitude {current_num}, Chapter {chap_num}", paras)


# ── MAIN ───────────────────────────────────────────────────────────────────────
print("Fetching Visions...")
soup = fetch(URLS["visions"])
scrape_visions(soup)
time.sleep(1)

print("\nFetching Commandments...")
soup = fetch(URLS["commandments"])
scrape_commandments(soup)
time.sleep(1)

print("\nFetching Similitudes...")
soup = fetch(URLS["similitudes"])
scrape_similitudes(soup)

print("\n\n🎉 Done!")