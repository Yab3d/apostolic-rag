import json
import re
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

WRITINGS_PATH = Path.home() / "Documents" / "ancient-glow-pages" / "public" / "content" / "writings"
STORE_PATH    = Path.home() / "Documents" / "llm" / "store"
STORE_PATH.mkdir(exist_ok=True)
CHUNKS_FILE  = STORE_PATH / "chunks.json"
VECTORS_FILE = STORE_PATH / "vectors.npy"

def clean(text: str) -> str:
    text = re.sub(r'#{1,6}\s*', '', text)
    text = re.sub(r'\*{1,2}(.*?)\*{1,2}', r'\1', text)
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def writing_display_name(folder_name: str) -> str:
    mapping = {
        "first-clement":           "First Clement",
        "second-clement":          "Second Clement",
        "ignatius-ephesians":      "Ignatius to the Ephesians",
        "ignatius-magnesians":     "Ignatius to the Magnesians",
        "ignatius-trallians":      "Ignatius to the Trallians",
        "ignatius-romans":         "Ignatius to the Romans",
        "ignatius-philadelphians": "Ignatius to the Philadelphians",
        "ignatius-polycarp":       "Ignatius to Polycarp",
        "ignatius-smyrnaeans":     "Ignatius to the Smyrnaeans",
        "polycarp-philippians":    "Polycarp to the Philippians",
        "martyrdom-polycarp":      "Martyrdom of Polycarp",
        "didache":                 "The Didache",
        "epistle-barnabas":        "Epistle of Barnabas",
        "epistle-diognetus":       "Epistle to Diognetus",
        "shepherd-of-hermas":      "Shepherd of Hermas",
        "papias-oracles":          "Fragments of Papias",
    }
    return mapping.get(folder_name, folder_name.replace("-", " ").title())

def chapter_display(filename: str, writing_name: str = "") -> str:
    stem = Path(filename).stem
    if stem == "introduction":
        return "Introduction"
    if writing_name == "papias-oracles":
        match = re.match(r'chapter-(\d+)', stem)
        if match:
            return f"Fragment {int(match.group(1)) + 1}"
        return stem.replace("-", " ").title()
    match = re.match(r'chapter-(\d+)', stem)
    if match:
        return f"Chapter {int(match.group(1))}"
    match = re.match(r'fragment-(\d+)', stem)
    if match:
        return f"Fragment {int(match.group(1))}"
    return stem.replace("-", " ").title()

def hermas_label(md_file: Path, writing_dir: Path) -> str:
    """Build citation label from nested Hermas path."""
    parts = md_file.relative_to(writing_dir).parts
    # top-level: introduction.md
    if len(parts) == 1:
        return "Introduction"
    # section only: visions/vision-1/introduction.md or chapter-01.md
    if len(parts) == 3:
        book  = parts[0]   # "visions" | "commandments" | "similitudes"
        sub   = parts[1]   # "vision-1" | "commandment-4" | "similitudes-2-4"
        fname = parts[2]   # "chapter-01.md" | "introduction.md"

        # Book label
        book_map = {"visions": "Vision", "commandments": "Commandment", "similitudes": "Similitude"}
        book_label = book_map.get(book, book.title())

        # Sub-section label e.g. "vision-1" → "1", "commandments-1-3" → "1–3"
        num_match = re.search(r'(\d+(?:-\d+)*)', sub)
        if num_match:
            nums = num_match.group(1).replace("-", "–")
            sub_label = f"{book_label}s {nums}" if "–" in nums else f"{book_label} {nums}"
        else:
            sub_label = sub.replace("-", " ").title()

        # File label
        file_label = chapter_display(fname)
        if file_label == "Introduction":
            return f"{sub_label} — Introduction"
        return f"{sub_label}, {file_label}"

    return md_file.stem.replace("-", " ").title()

def ingest():
    print("🔍 Scanning writings folder...")
    chunks = []

    writing_dirs = sorted([d for d in WRITINGS_PATH.iterdir() if d.is_dir()])
    print(f"   Found {len(writing_dirs)} writing folders\n")

    for writing_dir in writing_dirs:
        writing_name = writing_dir.name
        display_name = writing_display_name(writing_name)

        # Hermas: nested folders → use rglob
        if writing_name == "shepherd-of-hermas":
            md_files = sorted(writing_dir.rglob("*.md"))
        else:
            md_files = sorted(writing_dir.glob("*.md"))

        if not md_files:
            print(f"  ⚠️  {writing_name} — no .md files, skipping")
            continue

        print(f"  📖 {display_name} ({len(md_files)} files)")

        for md_file in md_files:
            raw = md_file.read_text(encoding="utf-8").strip()
            if not raw:
                continue
            text = clean(raw)
            if len(text) < 30:
                continue

            if writing_name == "shepherd-of-hermas":
                chapter_label = hermas_label(md_file, writing_dir)
            else:
                chapter_label = chapter_display(md_file.name, writing_name)

            chunks.append({
                "id":            len(chunks),
                "writing":       writing_name,
                "writing_name":  display_name,
                "chapter":       md_file.stem,
                "chapter_label": chapter_label,
                "filename":      md_file.name,
                "text":          text,
                "source":        f"{display_name} — {chapter_label}",
            })

    print(f"\n✅ Total chunks: {len(chunks)}")
    print("\n🔢 Loading embedding model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [c["text"] for c in chunks]
    print(f"   Embedding {len(texts)} chunks...")
    vectors = model.encode(texts, show_progress_bar=True, batch_size=32)

    CHUNKS_FILE.write_text(json.dumps(chunks, ensure_ascii=False, indent=2))
    np.save(VECTORS_FILE, vectors)

    print(f"\n💾 Saved:")
    print(f"   {CHUNKS_FILE}  ({len(chunks)} chunks)")
    print(f"   {VECTORS_FILE}  (shape: {vectors.shape})")
    print("\n🎉 Ingestion complete!")

if __name__ == "__main__":
    ingest()
