"""
Offline evaluation of the structured part of the pipeline (no Ollama needed).

For a fixed set of student questions it measures:
- intent accuracy: detect_query_intent() picks the expected route
- module match accuracy: find_code_by_name() finds the expected module code
- timetable hit rate: for timetable questions about one module, the same lookup chain
  as app.py (code -> module name -> get_schedule_for_module) returns at least one class

Run: python eval/routing_eval.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import CLASS_SCHEDULE_PATH, MODULE_MAP_PATH  # noqa: E402
from logic_engine import detect_query_intent, find_code_by_name, get_schedule_for_module  # noqa: E402

# (question, expected intent, expected module code or None)
CASES = [
    ("When is my Signals and Systems lecture?", "schedule", "CI_3.02"),
    ("what time is physics on monday", "schedule", "CI_1.07"),
    ("Where is the Data Science class?", "schedule", "CI_3.09"),
    ("Which room is Higher Mathematics in?", "schedule", "CI_3.06"),
    ("Who is the professor for Software Engineering?", "schedule", "CI_3.07"),
    ("Are there block dates for Fundamentals of Computer Science and Networks?", "schedule", "CI_1.02"),
    ("When does Embedded Systems start?", "schedule", "CI_5.01"),
    ("Is the microprocessor lab on Thursday?", "schedule", "CI_3.08"),
    ("When is Scientific Programming?", "schedule", "CI_1.09"),
    ("What classes do I have today?", "schedule", None),
    ("Show me my Tuesday schedule for 3rd semester", "schedule", None),
    ("Do I have lectures on Friday?", "schedule", None),
    ("what's on tomorrow", "schedule", None),
    ("What modules do I have in 2nd semester?", "modules_list", None),
    ("What subjects do I have in the 5th semester?", "modules_list", None),
    ("List of courses for semester 4", "modules_list", None),
    ("What do I study in the first semester?", "modules_list", None),
    ("Which modules are in semester 3?", "modules_list", None),
    ("my courses this winter", "modules_list", None),
    ("Which electives can I take?", "modules_list", None),
    ("Tell me about Machine Learning", "module_info", "CI_W.10"),
    ("How many ECTS is Physics?", "module_info", "CI_1.07"),
    ("What are the prerequisites for Embedded Systems?", "module_info", "CI_5.01"),
    ("What is the workload of Data Management?", "module_info", "CI_3.03"),
    ("Who teaches Computer Networks?", "module_info", "CI_2.04"),
    ("What is Drone technology about?", "module_info", "CI_W.11"),
    ("Describe the Interdisciplinary project", "module_info", "CI_5.03"),
    ("What will I learn in Parallel Programming?", "module_info", "CI_W.07"),
    ("Hello", "general", None),
    ("Thanks!", "general", None),
    ("How do I register for exams?", "general", None),
]


def main():
    module_map = json.loads(Path(MODULE_MAP_PATH).read_text(encoding="utf-8"))
    schedule = json.loads(Path(CLASS_SCHEDULE_PATH).read_text(encoding="utf-8"))

    intent_ok = code_total = code_ok = tt_total = tt_ok = 0
    failures = []

    for question, want_intent, want_code in CASES:
        got_intent = detect_query_intent(question)["intent"]
        intent_ok += got_intent == want_intent
        if got_intent != want_intent:
            failures.append(f"intent  | {question!r}: expected {want_intent}, got {got_intent}")

        if want_code is None:
            continue
        code_total += 1
        got_code = find_code_by_name(question, module_map)
        code_ok += got_code == want_code
        if got_code != want_code:
            failures.append(f"module  | {question!r}: expected {want_code}, got {got_code}")

        if want_intent == "schedule":
            tt_total += 1
            hits = get_schedule_for_module(module_map.get(got_code, ""), schedule, got_code) if got_code else []
            tt_ok += bool(hits)
            if not hits:
                failures.append(f"timetable | {question!r}: no classes found for {got_code}")

    def pct(ok, total):
        return f"{ok}/{total} = {ok / total:.0%}"

    print(f"Questions: {len(CASES)}")
    print(f"Intent accuracy:       {pct(intent_ok, len(CASES))}")
    print(f"Module match accuracy: {pct(code_ok, code_total)}")
    print(f"Timetable hit rate:    {pct(tt_ok, tt_total)}")
    if failures:
        print("\nMisses:")
        print("\n".join(f"  {f}" for f in failures))


if __name__ == "__main__":
    main()
