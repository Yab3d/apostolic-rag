import json
import re
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv(Path.home() / "Documents" / "llm" / ".env")

WRITINGS_PATH = Path.home() / "Documents" / "ancient-glow-pages" / "public" / "content" / "writings"
STORE_PATH    = Path.home() / "Documents" / "apostolic-rag" / "store"
STORE_PATH.mkdir(exist_ok=True)
CHUNKS_FILE  = STORE_PATH / "chunks.json"
VECTORS_FILE = STORE_PATH / "vectors.npy"

# ── Chunking config ────────────────────────────────────────────────────────────
MAX_TOKENS   = 200   # max tokens per chunk (well under 256 limit)
OVERLAP_TOKENS = 50  # how many tokens to repeat between chunks
CHARS_PER_TOKEN = 4  # rough estimate

MAX_CHARS     = MAX_TOKENS * CHARS_PER_TOKEN      # 800 chars
OVERLAP_CHARS = OVERLAP_TOKENS * CHARS_PER_TOKEN  # 200 chars

def clean(text: str) -> str:
    text = re.sub(r'#{1,6}\s*', '', text)
    text = re.sub(r'\*{1,2}(.*?)\*{1,2}', r'\1', text)
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def split_into_chunks(text: str) -> list[str]:
    """
    Split text into overlapping chunks under MAX_CHARS.
    
    Strategy:
    1. First split by sentence boundaries (. ! ?)
    2. Group sentences until we hit MAX_CHARS
    3. Start next chunk OVERLAP_CHARS back so context is preserved
    """
    # If short enough, return as-is
    if len(text) <= MAX_CHARS:
        return [text]

    # Split into sentences
    sentences = re.split(r'(?<=[.!?])\s+', text)
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks = []
    current_chunk = []
    current_len = 0

    for sentence in sentences:
        sentence_len = len(sentence)

        # If a single sentence is already too long, split by words
        if sentence_len > MAX_CHARS:
            words = sentence.split()
            for word in words:
                if current_len + len(word) + 1 > MAX_CHARS:
                    if current_chunk:
                        chunks.append(" ".join(current_chunk))
                    # Start next chunk with overlap
                    overlap_text = " ".join(current_chunk)
                    overlap_words = overlap_text[-OVERLAP_CHARS:].split()
                    current_chunk = overlap_words + [word]
                    current_len = sum(len(w) + 1 for w in current_chunk)
                else:
                    current_chunk.append(word)
                    current_len += len(word) + 1
            continue

        # Normal sentence: add to current chunk
        if current_len + sentence_len + 1 > MAX_CHARS:
            if current_chunk:
                chunks.append(" ".join(current_chunk))

            # Build overlap: take last OVERLAP_CHARS worth of text
            full_text = " ".join(current_chunk)
            overlap_start = max(0, len(full_text) - OVERLAP_CHARS)
            overlap_text = full_text[overlap_start:]
            # Start new chunk with overlap + current sentence
            current_chunk = overlap_text.split() + [sentence]
            current_len = sum(len(w) + 1 for w in current_chunk)
        else:
            current_chunk.append(sentence)
            current_len += sentence_len + 1

    # Don't forget the last chunk
    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks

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
    parts = md_file.relative_to(writing_dir).parts
    if len(parts) == 1:
        return "Introduction"
    if len(parts) == 3:
        book  = parts[0]
        sub   = parts[1]
        fname = parts[2]
        book_map = {"visions": "Vision", "commandments": "Commandment", "similitudes": "Similitude"}
        book_label = book_map.get(book, book.title())
        num_match = re.search(r'(\d+(?:-\d+)*)', sub)
        if num_match:
            nums = num_match.group(1).replace("-", "–")
            sub_label = f"{book_label}s {nums}" if "–" in nums else f"{book_label} {nums}"
        else:
            sub_label = sub.replace("-", " ").title()
        file_label = chapter_display(fname)
        if file_label == "Introduction":
            return f"{sub_label} — Introduction"
        return f"{sub_label}, {file_label}"
    return md_file.stem.replace("-", " ").title()

def ingest():
    print("🔍 Scanning writings folder...")
    chunks = []
    skipped_short = 0

    writing_dirs = sorted([d for d in WRITINGS_PATH.iterdir() if d.is_dir()])
    print(f"   Found {len(writing_dirs)} writing folders\n")

    for writing_dir in writing_dirs:
        writing_name = writing_dir.name
        display_name = writing_display_name(writing_name)

        if writing_name == "shepherd-of-hermas":
            md_files = sorted(writing_dir.rglob("*.md"))
        else:
            md_files = sorted(writing_dir.glob("*.md"))

        if not md_files:
            print(f"  ⚠️  {writing_name} — no .md files, skipping")
            continue

        file_chunk_count = 0
        for md_file in md_files:
            raw = md_file.read_text(encoding="utf-8").strip()
            if not raw:
                continue
            text = clean(raw)
            if len(text) < 30:
                skipped_short += 1
                continue
            if "placeholder" in text.lower():
                print(f"    ⏭️  skipping placeholder: {md_file.relative_to(WRITINGS_PATH)}")
                continue

            if writing_name == "shepherd-of-hermas":
                chapter_label = hermas_label(md_file, writing_dir)
            else:
                chapter_label = chapter_display(md_file.name, writing_name)

            source = f"{display_name} — {chapter_label}"

            # Split into overlapping chunks
            text_chunks = split_into_chunks(text)

            for i, chunk_text in enumerate(text_chunks):
                chunks.append({
                    "id":            len(chunks),
                    "writing":       writing_name,
                    "writing_name":  display_name,
                    "chapter":       md_file.stem,
                    "chapter_label": chapter_label,
                    "filename":      md_file.name,
                    "chunk_index":   i,          # which sub-chunk within the file
                    "total_chunks":  len(text_chunks),
                    "text":          chunk_text,
                    "source":        source,
                })
                file_chunk_count += 1

        print(f"  📖 {display_name} → {file_chunk_count} chunks from {len(md_files)} files")

    print(f"\n  (skipped {skipped_short} files with < 30 chars)")
    print(f"\n✅ Total chunks: {len(chunks)}")

    # Verify no chunk exceeds limit
    over_limit = [c for c in chunks if len(c['text']) // 4 > 256]
    print(f"⚠️  Chunks still over 256 tokens: {len(over_limit)}")
    if over_limit:
        for c in over_limit[:3]:
            print(f"   {len(c['text'])//4} tokens | {c['source']}")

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
