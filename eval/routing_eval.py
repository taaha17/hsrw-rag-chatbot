"""
Offline evaluation of the structured part of the pipeline (no Ollama needed).

For three fixed sets of student questions it measures:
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
# DEV_CASES were used while improving the matching code. HOLDOUT_CASES were written before
# those changes and never used to tune them, so they show how well the rules generalise.
DEV_CASES = [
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

HOLDOUT_CASES = [
    ("what time does machine learning start on tuesday", "schedule", "CI_W.10"),
    ("where do I go for the control engineering lecture", "schedule", "CI_W.09"),
    ("who teaches the communication security class", "schedule", "CI_W.03"),
    ("when is analysis and discrete maths", "schedule", "CI_1.05"),
    ("which day is the embedded systems exercise", "schedule", "CI_5.01"),
    ("room for data management lecture?", "schedule", "CI_3.03"),
    ("What time is the interdisciplinary project meeting?", "schedule", "CI_5.03"),
    ("Where is the scientific programming exercise held?", "schedule", "CI_1.09"),
    ("communication systems timetable", "schedule", "CI_5.02"),
    ("When do I have Software Engineering on Thursday?", "schedule", "CI_3.07"),
    ("Which professor teaches Fundamentals of business administration?", "schedule", "CI_W.06"),
    ("what's my schedule on wednesday", "schedule", None),
    ("Do I have anything on Friday morning in semester 5?", "schedule", None),
    ("What courses are in the 7th semester?", "modules_list", None),
    ("Which subjects will I have next semester?", "modules_list", None),
    ("Show all modules for semester 6", "modules_list", None),
    ("What are my modules in the summer semester?", "modules_list", None),
    ("list the electives", "modules_list", None),
    ("How many credits is Computer Architecture?", "module_info", "CI_2.08"),
    ("What are the entry requirements for Distributed systems?", "module_info", "CI_4.03"),
    ("Tell me about the Bachelor thesis", "module_info", "CI_7.04"),
    ("What topics does Linear algebra and graph theory cover?", "module_info", "CI_2.05"),
    ("Explain the Innovative technologies module", "module_info", "CI_W.08"),
    ("What is the workload of the Internship?", "module_info", "CI_6.01"),
    ("What's the content of Advanced modelling and simulation?", "module_info", "CI_W.05"),
    ("Is there an exam in Project management?", "module_info", "CI_K.01"),
    ("What do I learn in Analog and digital signal processing?", "module_info", "CI_4.01"),
    ("Tell me about OOP", "module_info", "CI_2.03"),
    ("Good morning!", "general", None),
    ("How long is the bachelor program?", "general", None),
    ("Who can help me with enrolment?", "general", None),
]


# Written by a different language model that was given only the intent definitions and
# data/module_map.json, never the code. Added after the matching changes and used unedited.
BLIND_CASES = [
    ("when is the signals and systems lecture", "schedule", "CI_3.02"),
    ("what time does the microprocessor lab start", "schedule", "CI_3.08"),
    ("which room is data management in", "schedule", "CI_3.03"),
    ("who teaches embedded systems this semester", "schedule", "CI_5.01"),
    ("do i have machine learning on thursday", "schedule", "CI_W.10"),
    ("what do i have on monday", "schedule", None),
    ("when does the scientific programming class meet", "schedule", "CI_1.09"),
    ("is there a software engineering lecture on friday", "schedule", "CI_3.07"),
    ("where is control engineering held", "schedule", "CI_W.09"),
    ("when is the interdisciplinary project meeting this week", "schedule", "CI_5.03"),
    ("what day is the bachelor workshop", "schedule", "CI_7.01"),
    ("show me my timetable for this week", "schedule", None),
    ("at what time is the higher mathematics lecture", "schedule", "CI_3.06"),
    ("which professor teaches communication systems", "schedule", "CI_5.02"),
    ("which modules do i have in the third semester", "modules_list", None),
    ("what elective courses can i take in the winter semester", "modules_list", None),
    ("list all courses in semester 5", "modules_list", None),
    ("which subjects are part of the first semester", "modules_list", None),
    ("what modules are offered in the summer semester", "modules_list", None),
    ("which electives are available for infotronic students", "modules_list", None),
    ("what courses do i take in semester 7", "modules_list", None),
    ("show me all modules of the second semester", "modules_list", None),
    ("what is signals and systems about", "module_info", "CI_3.02"),
    ("how many credits does machine learning give", "module_info", "CI_W.10"),
    ("what are the prerequisites for control engineering", "module_info", "CI_W.09"),
    ("what do i learn in data science", "module_info", "CI_3.09"),
    ("how is the exam for fundamentals of business administration", "module_info", "CI_W.06"),
    ("what is the workload of embedded systems", "module_info", "CI_5.01"),
    ("what topics does computer architecture cover", "module_info", "CI_2.08"),
    ("what is the content of the microprocessor laboratory", "module_info", "CI_3.08"),
    ("how many ects is scientific programming worth", "module_info", "CI_1.09"),
    ("what does the bachelor thesis module include", "module_info", "CI_7.04"),
    ("tell me about communication security", "module_info", "CI_W.03"),
    ("what is taught in physics mechanics electricity and magnetism", "module_info", "CI_1.07"),
    ("hello, what can you help me with", "general", None),
    ("how do i enrol in a module", "general", None),
    ("where is the campus cafeteria", "general", None),
    ("when is the deadline to register for exams", "general", None),
    ("thanks for the help", "general", None),
    ("who do i contact about my internship", "general", None),
]


def evaluate(cases, module_map, schedule):
    intent_ok = code_total = code_ok = tt_total = tt_ok = 0
    misses = []

    for question, want_intent, want_code in cases:
        got_intent = detect_query_intent(question, module_map)["intent"]
        intent_ok += got_intent == want_intent
        if got_intent != want_intent:
            misses.append(f"intent    | {question!r}: expected {want_intent}, got {got_intent}")

        if want_code is None:
            continue
        code_total += 1
        got_code = find_code_by_name(question, module_map)
        code_ok += got_code == want_code
        if got_code != want_code:
            misses.append(f"module    | {question!r}: expected {want_code}, got {got_code}")

        if want_intent == "schedule":
            tt_total += 1
            hits = get_schedule_for_module(module_map.get(got_code, ""), schedule, got_code) if got_code else []
            tt_ok += bool(hits)
            if not hits:
                misses.append(f"timetable | {question!r}: no classes found for {got_code}")

    return {
        "intent": (intent_ok, len(cases)),
        "module": (code_ok, code_total),
        "timetable": (tt_ok, tt_total),
        "misses": misses,
    }


def main():
    module_map = json.loads(Path(MODULE_MAP_PATH).read_text(encoding="utf-8"))
    schedule = json.loads(Path(CLASS_SCHEDULE_PATH).read_text(encoding="utf-8"))

    def pct(ok, total):
        return f"{ok}/{total} = {ok / total:.0%}"

    for name, cases in [("Dev set", DEV_CASES), ("Held-out set", HOLDOUT_CASES), ("Blind set", BLIND_CASES)]:
        r = evaluate(cases, module_map, schedule)
        print(f"{name} ({len(cases)} questions)")
        print(f"  Intent accuracy:       {pct(*r['intent'])}")
        print(f"  Module match accuracy: {pct(*r['module'])}")
        print(f"  Timetable hit rate:    {pct(*r['timetable'])}")
        if r["misses"]:
            print("  Misses:")
            for miss in r["misses"]:
                print(f"    {miss}")
        print()


if __name__ == "__main__":
    main()
