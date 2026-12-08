"""
Logic Engine - Query Understanding and Data Filtering

This module contains all the "intelligence" for understanding user queries:
- Intent detection: What is the user asking for?
- Semester extraction: Which semester is relevant?
- Module matching: Find modules by fuzzy name search
- Data filtering: Get the right subset of data

Think of this as the "brain" that interprets natural language queries
and translates them into structured data requests.

Example Flow:
1. User asks: "when is my physics lecture?"
2. detect_query_intent() → 'schedule'
3. find_code_by_name() → 'CI_1.07'
4. get_schedule_for_module() → returns schedule data
5. Chat.py passes this to LLM for natural language response
"""

import math
import re
from config import WINTER_SEMS, SUMMER_SEMS, ELECTIVE_SEMS, is_semester_active
from typing import Dict, Any, Optional

def extract_semester_criteria(query: str) -> Dict[str, Optional[Any]]:
    query = query.lower()
    filters: Dict[str, Optional[Any]] = {
        "semester_num": None,
        "season": None,
    }

    # Word mapping
    word_map = {
        "first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3,
        "fourth": 4, "4th": 4, "fifth": 5, "5th": 5, "sixth": 6, "6th": 6,
        "seventh": 7, "7th": 7, "final": 7, "last": 7
    }

    for word, num in word_map.items():
        if word in query:
            filters["semester_num"] = num
            break
            
    if not filters["semester_num"]:
        match = re.search(r'semester\s+(\d+)', query)
        if match:
            filters["semester_num"] = int(match.group(1))

    if "winter" in query:
        filters["season"] = "winter"
    if "summer" in query:
        filters["season"] = "summer"
    
    return filters

def get_modules_from_map(module_map, filters):
    results = []
    
    # New Logic: A student can take any module from the current or previous semesters
    # as long as the season (winter/summer) matches.
    
    target_semesters = []
    
    # Determine the target season based on the requested semester number or season name.
    season = None
    if filters["semester_num"]:
        if filters["semester_num"] in WINTER_SEMS:
            season = "winter"
        elif filters["semester_num"] in SUMMER_SEMS:
            season = "summer"
    elif filters["season"]:
        season = filters["season"]
        
    # Collect all valid semesters up to the requested one.
    if season == "winter":
        max_sem = filters["semester_num"] or max(WINTER_SEMS)
        target_semesters = [s for s in WINTER_SEMS if s <= max_sem]
    elif season == "summer":
        max_sem = filters["semester_num"] or max(SUMMER_SEMS)
        target_semesters = [s for s in SUMMER_SEMS if s <= max_sem]
    else: # If no season is specified, just use the semester number if available.
        if filters["semester_num"]:
            target_semesters = [filters["semester_num"]]

    for code, name in module_map.items():
        try:
            parts = code.split('_')
            if len(parts) < 2:
                continue
            
            identifier = parts[1].split('.')[0] # '1', '3', 'W', 'K'
            
            # 1. Standard Semesters (CI_1, CI_2...)
            if identifier.isdigit():
                if int(identifier) in target_semesters:
                    results.append(f"{code}: {name}")
            
            # 2. Electives (CI_W) and Key Competences (CI_K)
            # These are typically in semesters 4 and 5.
            elif identifier in ['W', 'K']:
                # Suggest electives if the student is in or past the elective semesters.
                if any(s in ELECTIVE_SEMS for s in target_semesters):
                    results.append(f"{code}: {name} (Elective/Key Competence)")
                    
        except Exception:
            continue
            
    return sorted(results)

# Words that say nothing about which module is meant
QUERY_STOP_WORDS = {
    "a", "about", "an", "and", "any", "are", "at", "be", "can", "class", "classes", "course", "courses", "day",
    "do", "does", "for", "go", "have", "how", "i", "in", "is", "it", "lecture", "lectures", "many", "me", "module",
    "modules", "my", "of", "on", "or", "schedule", "subject", "subjects", "tell", "the", "there", "this", "time",
    "timing", "to", "what", "when", "where", "which", "who", "will", "with",
}
NAME_STOP_WORDS = {"a", "an", "and", "of", "the", "in", "for"}
# a word shared by this many module names (e.g. "programming", "systems") cannot pick a module on its own
GENERIC_WORD_MIN_MODULES = 3


def _tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def _normalise(text):
    return " ".join(_tokens(text))


def find_code_by_name(query, module_map):
    """
    Find the module a question refers to, e.g. 'when is my physics lecture?' -> 'CI_1.07'.
    Returns the module code or None.

    Each module name is scored by the words it shares with the question. Words that appear in
    many module names (like 'systems') count less, a query word may be a prefix of a name word
    ('lab' -> 'laboratory'), and a full module name inside the question wins outright. A module
    only matches on a distinctive word or when every word of its name is in the question.
    """
    query_norm = _normalise(query)
    query_words = [w for w in query_norm.split() if w not in QUERY_STOP_WORDS and len(w) > 2]
    if not query_words:
        return None

    name_words = {code: set(_tokens(name)) - NAME_STOP_WORDS for code, name in module_map.items()}
    doc_freq = {}
    for words in name_words.values():
        for w in words:
            doc_freq[w] = doc_freq.get(w, 0) + 1
    n_modules = len(module_map)

    best_code, best_score = None, None
    for code, words in name_words.items():
        if not words:
            continue
        matched = {w for w in words if any(w == q or w.startswith(q) for q in query_words)}
        if not matched:
            continue
        distinctive = any(doc_freq[w] < GENERIC_WORD_MIN_MODULES for w in matched)
        if not distinctive and matched != words:
            continue

        full_name_in_query = f" {_normalise(module_map[code])} " in f" {query_norm} "
        weight = sum(math.log(n_modules / doc_freq[w]) for w in matched)
        score = (full_name_in_query, weight, len(matched) / len(words))
        if best_score is None or score > best_score:
            best_code, best_score = code, score

    return best_code


SCHEDULE_INDICATORS = [
    'schedule', 'class', 'classes', 'when', 'time', 'timing', 'timetable', 'today', 'tomorrow', 'day',
    'monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'room', 'where', 'professor', 'instructor',
    'teacher', 'block', 'block dates',
]
# plural nouns: asking about modules in general rather than one module
LIST_INDICATORS = [
    'modules', 'subjects', 'courses', 'electives', 'list of', 'what do i study', 'curriculum',
]
INFO_INDICATORS = [
    'tell me about', 'what is', 'who teaches', 'credits', 'ects', 'prerequisites', 'entry requirements',
    'description', 'workload', 'content', 'objectives',
]


def _mentions(query_norm, phrases):
    # whole words only (an optional plural s), so 'ects' does not fire inside 'subjects'
    return any(re.search(rf"\b{re.escape(p)}s?\b", query_norm) for p in phrases)


def detect_query_intent(query, module_map=None):
    """
    Analyzes the user's query to determine what type of information they're asking for.

    Returns a dictionary with:
    - intent: 'schedule' | 'modules_list' | 'module_info' | 'general'
    - details: Additional context about the query

    If module_map is given, a question that matches no keyword but names a module
    ('what will I learn in parallel programming?') is treated as a module_info question.
    """
    query_lower = query.lower()
    query_norm = _normalise(query)

    if _mentions(query_norm, SCHEDULE_INDICATORS):
        return {
            'intent': 'schedule',
            'needs_semester': 'semester' in query_lower or any(d in query_lower for d in ['1st', '2nd', '3rd', '4th', '5th', '6th', '7th']),
            'needs_day': 'today' in query_lower or any(d in query_lower for d in ['monday', 'tuesday', 'wednesday', 'thursday', 'friday']),
            'specific_module': None  # Will be filled by find_code_by_name
        }

    if _mentions(query_norm, LIST_INDICATORS):
        return {
            'intent': 'modules_list',
            'needs_semester': True
        }

    if _mentions(query_norm, INFO_INDICATORS) or (module_map and find_code_by_name(query, module_map)):
        return {
            'intent': 'module_info',
            'specific_module': None  # Will be filled by find_code_by_name
        }

    return {
        'intent': 'general'
    }


def _schedule_name(name):
    # timetable rows add "Group 1" etc. to the module name
    return re.sub(r"\s+group\s+\d+$", "", _normalise(name))


def get_schedule_for_module(module_name, schedule_data, module_code=None):
    """
    Retrieves the schedule for a specific module.

    Timetable names don't always equal the handbook names: the PDF parser cuts some long names
    short ('Physics: Mechanics, Electricity and') and adds group numbers. A row matches when
    either name contains the other, or when the row name is a cut-off start of the module name
    of at least three words.

    Args:
        module_name: The name of the module to search for
        schedule_data: The list of all schedule entries
        module_code: Optional module code (e.g., 'CI_3.02'), currently unused

    Returns:
        List of schedule entries matching the module
    """
    target = _normalise(module_name)
    if not target:
        return []

    results = []
    for entry in schedule_data:
        entry_name = _schedule_name(entry["module_name"])
        if not entry_name:
            continue
        if (
            target in entry_name
            or entry_name in target and len(entry_name.split()) >= 3
            or entry_name == target
        ):
            results.append(entry)

    return results


def get_schedule_for_day(semester, day, schedule_data):
    """
    Retrieves the schedule for a given semester and day.
    
    Also checks if the semester is active in the current season.
    
    Args:
        semester: The semester number (1-7)
        day: The day of the week (e.g., 'Monday', 'Tuesday', etc.)
        schedule_data: The list of all schedule entries
    
    Returns:
        tuple: (results, is_active, current_season)
            - results: List of schedule entries for that semester and day, sorted by start time
            - is_active: Boolean indicating if semester has classes in current season
            - current_season: String ('Winter' or 'Summer')
    """
    results = []
    
    # check if semester is active in current season
    is_active, current_season = is_semester_active(semester)
    
    # if semester is not active, return empty results with the metadata
    if not is_active:
        return [], is_active, current_season
    
    # Normalize day name (handle case variations)
    day_normalized = day.strip().capitalize()
    
    for entry in schedule_data:
        if entry["semester"] == semester and entry["day"] == day_normalized:
            results.append(entry)
    
    # Sort by start time for better readability
    results.sort(key=lambda x: x["start_time"])
    
    return results, is_active, current_season


def get_all_schedule_for_semester(semester, schedule_data):
    """
    Retrieves all schedule entries for a given semester.
    
    Args:
        semester: The semester number (1-7)
        schedule_data: The list of all schedule entries
    
    Returns:
        Dictionary mapping day names to lists of schedule entries
    """
    schedule_by_day = {
        'Monday': [],
        'Tuesday': [],
        'Wednesday': [],
        'Thursday': [],
        'Friday': []
    }
    
    for entry in schedule_data:
        if entry["semester"] == semester and entry["day"] in schedule_by_day:
            schedule_by_day[entry["day"]].append(entry)
    
    # Sort each day's schedule by start time
    for day in schedule_by_day:
        schedule_by_day[day].sort(key=lambda x: x["start_time"])
    
    return schedule_by_day