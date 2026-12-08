"""
Document Ingestion and Parsing Pipeline

This script processes PDF documents from Rhine-Waal University:
1. ISE_MH.pdf (Module Handbook) → Extract module metadata
2. ISE_CS.pdf (Class Schedule) → Parse structured schedule data
3. ISE_ER_*.pdf (Examination Regulations) → General text chunking

Key Challenges Solved:
- Multi-line module names in PDFs (e.g., "Physics: Mechanics, Electricity and\nMagnetism")
- Split professor names (e.g., "Prof. Dr. Große-\nKampmann" on two lines)
- Distinguishing table headers from actual module entries
- Block course dates and building codes mixed with schedule data

Output:
- module_map.json: Mapping of module codes to names (e.g., CI_3.02 → "Signals and systems")
- class_schedule.json: Structured schedule with day, time, professor, room
- chroma_db/: Vector database with embedded document chunks

Usage:
    python ingest.py
    
This should be run whenever PDFs are updated.
"""

import os
import shutil
import json
import re

import pdfplumber
from langchain_community.document_loaders import PDFPlumberLoader
from langchain_chroma import Chroma
from langchain_core.documents import Document

from utils import HttpOllamaEmbeddings
from config import (
    DATA_FOLDER,
    DB_PATH,
    MODULE_MAP_PATH,
    CLASS_SCHEDULE_PATH,
    EMBEDDING_MODEL,
    MODULE_PATTERN,
)


# Compile the regex pattern for efficiency
MODULE_PATTERN_RE = re.compile(MODULE_PATTERN)

def is_valid_header(line, name):
    """
    A set of heuristic rules to determine if a line is a valid module title.
    This is highly specific to the format of the HSRW module handbook PDF.
    """
    name = name.strip()
    
    # 1. Reject Table of Contents lines (End with dots and a number)
    # Example: "Fundamentals of CS ....... 4"
    if re.search(r"\.+\s*\d+$", line.strip()):
        return False

    # 2. Reject metadata keywords (Workload, CP, etc.)
    bad_keywords = ["150 h", "300 h", "CP", "semester", "Workload", "Duration", "Code"]
    for word in bad_keywords:
        if word in name:
            return False
            
    # 3. Reject raw table stats (e.g., "4 C 5")
    if re.search(r'^\d\s+[A-Z]\s+\d', name):
        return False
        
    # 4. Reject description starts (lowercase or quotes)
    if name[0].islower() or name.startswith('"') or name.startswith('“') or name.startswith('’'):
        return False
        
    # 5. Reject too short names
    if len(name) < 5:
        return False

    # 6. Reject names ending with digits (common in tables, e.g. "Data Science 5")
    if re.search(r'\d+$', name):
        return False

    # 7. Reject names with table-like keywords
    if any(x in name for x in ["ECTS", "SWS", "Exam", "graded", "written"]):
        return False
        
    return True

def parse_module_handbook(file_path, filename):
    """
    Parses a PDF module handbook to extract modules and their content.
    This is not a "semantic" chunker, but a layout-aware parser tailored
    to the specific format of the HSRW PDF.
    """
    loader = PDFPlumberLoader(file_path)
    raw_docs = loader.load()
    
    # Pre-cleaning: Remove header/footer noise if possible, but raw read is safer
    full_text = "\n".join([doc.page_content for doc in raw_docs])
    lines = full_text.split('\n')
    
    chunks = []
    module_map = {}
    
    current_code = None
    current_title = None
    current_buffer = []
    
    print(f"   - Parsing {filename}...")

    for line in lines:
        line = line.strip()
        if not line:
            continue

        match = MODULE_PATTERN_RE.match(line)
        
        if match:
            code = match.group(1)
            raw_name = match.group(2).strip()
            
            # CRITICAL CHECK: Use the full line to detect TOC dots
            if is_valid_header(line, raw_name):
                
                # Save previous module
                if current_code:
                    chunks.append(Document(
                        page_content="\n".join(current_buffer),
                        metadata={"source": filename, "code": current_code, "title": current_title}
                    ))
                
                # Start new module
                current_code = code
                current_title = raw_name
                current_buffer = [line]
                
                # Only add to map if not already there (prioritizes the main definition over TOC)
                if current_code not in module_map:
                    module_map[current_code] = current_title
                    print(f"     ✅ Found: {current_code} - {current_title}")
            else:
                # It matched regex but was a TOC line or table row -> treat as content
                if current_code:
                    current_buffer.append(line)
        else:
            # Regular text
            if current_code:
                current_buffer.append(line)

    # Save the very last module
    if current_code:
        chunks.append(Document(
            page_content="\n".join(current_buffer),
            metadata={"source": filename, "code": current_code, "title": current_title}
        ))

    return chunks, module_map

# Left edge (in PDF points) of each column in the class schedule table. The layout is the
# same on every page, so each word is assigned to a column by its x position. Reading the
# plain text instead cannot tell a wrapped module name from a wrapped lecturer name.
SCHEDULE_COLUMNS = [
    ("start_time", 0), ("end_time", 65), ("module_code", 105), ("module_name", 130), ("type", 300),
    ("professor", 325), ("room", 420), ("building", 518), ("floor", 530), ("room_number", 543),
]
SEMESTER_RE = re.compile(r"(\d)\.\s*Semester")
TIME_RE = re.compile(r"^\d{1,2}:\d{2}$")
DATE_RE = re.compile(r"^\d{2}\.\d{2}\.\d{2},?$")
DAY_NAMES_EN = {
    "Monday": "Monday", "Tuesday": "Tuesday", "Wednesday": "Wednesday", "Thursday": "Thursday", "Friday": "Friday",
    "Montag": "Monday", "Dienstag": "Tuesday", "Mittwoch": "Wednesday", "Donnerstag": "Thursday", "Freitag": "Friday",
}


def _column_of(x0):
    name = SCHEDULE_COLUMNS[0][0]
    for col, left in SCHEDULE_COLUMNS:
        if x0 >= left:
            name = col
    return name


def _schedule_lines(file_path):
    """Yields each visual line of the schedule PDF as a list of (x0, text) words."""
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            lines = []
            for w in sorted(page.extract_words(), key=lambda w: (w["top"], w["x0"])):
                # a row's time and room-code cells sometimes sit 1-2 points above the rest
                if lines and abs(w["top"] - lines[-1][0]) <= 3:
                    lines[-1][1].append((w["x0"], w["text"]))
                else:
                    lines.append((w["top"], [(w["x0"], w["text"])]))
            for _, words in lines:
                yield sorted(words)


def _padded_time(t):
    hours, minutes = t.split(":")
    return f"{int(hours):02d}:{minutes}"


def _room_text(tokens):
    # "d i g i t a l / o n l i n e" is letter-spaced in the PDF
    if tokens and all(len(t) == 1 for t in tokens):
        return "".join(tokens)
    return " ".join(tokens)


def _code(tokens):
    return tokens[0] if tokens and tokens[0].isdigit() else None


def schedule_from_lines(lines):
    """
    Turns schedule lines (lists of (x0, text) words) into class entries.

    A line with a start time opens a new class. Lines without one continue the current class:
    module name and lecturer cells can wrap onto the next line independently, and "Block course:"
    notes list the dates of block sessions.
    """
    schedule = []
    semester = day = entry = None
    in_block_dates = False

    for words in lines:
        text = " ".join(t for _, t in words)
        if "SEITE" in text:
            continue
        semester_match = SEMESTER_RE.search(text)
        if semester_match:
            semester, day, entry = int(semester_match.group(1)), None, None
            continue
        if text in DAY_NAMES_EN:
            day, entry = DAY_NAMES_EN[text], None
            continue

        cells = {}
        for x0, token in words:
            cells.setdefault(_column_of(x0), []).append(token)

        starts = cells.get("start_time", [])
        ends = cells.get("end_time", [])
        if starts and ends and TIME_RE.match(starts[0]) and TIME_RE.match(ends[0]):
            entry = {
                "semester": semester,
                "day": day,
                "start_time": _padded_time(starts[0]),
                "end_time": _padded_time(ends[0]),
                "module_code": _code(cells.get("module_code")),
                "module_name": " ".join(cells.get("module_name", [])),
                "type": " ".join(cells.get("type", [])),
                "professor": " ".join(cells.get("professor", [])),
                "room": _room_text(cells.get("room", [])) or "tba",
                "building": _code(cells.get("building")),
                "floor": _code(cells.get("floor")),
                "room_number": _code(cells.get("room_number")),
            }
            schedule.append(entry)
            in_block_dates = False
            continue

        if entry is None:
            continue

        name_part = cells.get("module_name", [])
        if name_part and name_part[0] == "Block" and name_part[1:2] == ["course:"]:
            dates = [d.rstrip(",") for d in name_part[2:]]
            entry["block_dates"] = ", ".join(filter(None, [entry.get("block_dates"), *dates]))
            in_block_dates = True
        elif name_part and in_block_dates and all(DATE_RE.match(t) for t in name_part):
            entry["block_dates"] += ", " + ", ".join(d.rstrip(",") for d in name_part)
        elif name_part and name_part[0] in ("Start:", "biweekly"):
            pass
        elif name_part:
            entry["module_name"] += " " + " ".join(name_part)

        lecturer_part = cells.get("professor", [])
        if lecturer_part:
            joiner = "" if entry["professor"].endswith("-") else " "
            entry["professor"] += joiner + " ".join(lecturer_part)

    return schedule


def parse_class_schedule(file_path, filename):
    """Parses the class schedule PDF into one entry per class session."""
    print(f"   - Parsing schedule from {filename}...")
    return schedule_from_lines(_schedule_lines(file_path))


def validate_schedule_data(schedule_data, module_map):
    """
    validate extracted schedule data for completeness and quality.
    logs warnings for potential issues.
    
    returns: dict with validation statistics
    """
    stats = {
        'total_entries': len(schedule_data),
        'incomplete_entries': 0,
        'missing_building_codes': 0,
        'modules_with_schedule': set(),
        'modules_without_schedule': []
    }
    
    print("\\n🔍 validating extracted data...")
    
    # check each schedule entry for completeness
    for entry in schedule_data:
        
        # check for missing building codes
        if not entry.get('building') or not entry.get('room_number'):
            stats['missing_building_codes'] += 1
        
        # check for incomplete data
        required_fields = ['semester', 'day', 'start_time', 'end_time', 'module_code', 'module_name', 'professor']
        missing_fields = [f for f in required_fields if not entry.get(f)]
        if missing_fields:
            stats['incomplete_entries'] += 1
            print(f"  ⚠️  incomplete entry for {entry.get('module_name', 'unknown')}: missing {', '.join(missing_fields)}")
        
        # track which modules have schedules
        if entry.get('module_code'):
            stats['modules_with_schedule'].add(entry['module_code'])
    
    # check for modules in map without schedule entries (electives are expected to have no schedule)
    for code in module_map.keys():
        # extract semester identifier (CI_3.02 → 3, CI_W.01 → W)
        parts = code.split('_')
        if len(parts) >= 2:
            sem_id = parts[1].split('.')[0]
            # skip electives (W) and key competences (K) - they don't appear in schedule
            if sem_id.isdigit():
                # this is a regular semester module, should have schedule
                # but we don't have numeric schedule codes in our current data
                # so we'll just track what we have
                pass
    
    # print summary
    print("\\n📊 validation summary:")
    print(f"  ✅ total schedule entries: {stats['total_entries']}")
    print(f"  ⚠️  entries missing building codes: {stats['missing_building_codes']}")
    print(f"  ⚠️  incomplete entries: {stats['incomplete_entries']}")
    print(f"  📚 unique module codes in schedule: {len(stats['modules_with_schedule'])}")
    
    if stats['incomplete_entries'] == 0 and stats['missing_building_codes'] == 0:
        print("  🎉 all data looks good!")
    
    return stats


def ingest_documents():
    if os.path.exists(DB_PATH):
        shutil.rmtree(DB_PATH)
        print("🧹 Cleared database.")

    all_chunks = []
    master_module_map = {}
    schedule_data = []

    if not os.path.exists(DATA_FOLDER):
        print(f"❌ Error: Folder '{DATA_FOLDER}' not found.")
        return

    for filename in os.listdir(DATA_FOLDER):
        file_path = os.path.join(DATA_FOLDER, filename)
        
        if filename.endswith(".pdf") and "MH" in filename:
            chunks, mod_map = parse_module_handbook(file_path, filename)
            all_chunks.extend(chunks)
            master_module_map.update(mod_map)
        elif filename.endswith(".pdf") and "CS" in filename:
            schedule_data = parse_class_schedule(file_path, filename)
        elif filename.endswith(".pdf"):
            print(f"   - Standard parsing {filename}...")
            loader = PDFPlumberLoader(file_path)
            docs = loader.load()
            from langchain_text_splitters import RecursiveCharacterTextSplitter
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            split_docs = splitter.split_documents(docs)
            for doc in split_docs:
                doc.metadata["source"] = filename
            all_chunks.extend(split_docs)

    with open(MODULE_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(master_module_map, f, indent=4)
    print(f"✅ Saved {len(master_module_map)} clean modules to map.")

    with open(CLASS_SCHEDULE_PATH, "w", encoding="utf-8") as f:
        json.dump(schedule_data, f, indent=4)
    print(f"✅ Saved {len(schedule_data)} schedule entries.")
    
    # validate the extracted data
    if schedule_data and master_module_map:
        validate_schedule_data(schedule_data, master_module_map)

    if all_chunks:
        print(f"🧠 Embedding {len(all_chunks)} chunks...")
        embedding_model = HttpOllamaEmbeddings(model=EMBEDDING_MODEL)
        Chroma.from_documents(
            documents=all_chunks,
            embedding=embedding_model,
            persist_directory=DB_PATH
        )
        print("✅ Database created.")

if __name__ == "__main__":
    ingest_documents()