import pytest

from logic_engine import detect_query_intent, extract_semester_criteria, find_code_by_name, get_modules_from_map


@pytest.mark.parametrize(
    ("query", "intent"),
    [
        ("When is my Signals and Systems class?", "schedule"),
        ("What classes do I have today?", "schedule"),
        ("Which room is Physics in?", "schedule"),
        ("Are there any block dates?", "schedule"),
        ("What modules do I have in 2nd semester?", "modules_list"),
        ("Show me my curriculum", "modules_list"),
        ("Tell me about the Data Science module", "module_info"),
        ("How many ECTS is Machine learning?", "module_info"),
        ("What are the prerequisites for Embedded systems?", "module_info"),
        ("Hello Zero", "general"),
        ("Thanks, that helps", "general"),
    ],
)
def test_detect_query_intent(query, intent):
    assert detect_query_intent(query)["intent"] == intent


def test_schedule_keywords_win_over_module_list():
    # Schedule is checked first, so a day name routes a module question to the timetable.
    assert detect_query_intent("What modules do I have on Monday?")["intent"] == "schedule"


def test_schedule_intent_flags_day_and_semester():
    result = detect_query_intent("What classes do I have on Tuesday in the 3rd semester?")
    assert result["needs_day"] is True
    assert result["needs_semester"] is True

    result = detect_query_intent("When is Data science?")
    assert result["needs_day"] is False
    assert result["needs_semester"] is False


@pytest.mark.parametrize(
    ("query", "semester", "season"),
    [
        ("modules in the first semester", 1, None),
        ("I am in my 3rd semester", 3, None),
        ("what do I have in semester 5", 5, None),
        ("third semester in winter", 3, "winter"),
        ("summer modules", None, "summer"),
        ("what is my final semester like", 7, None),
        ("hello", None, None),
    ],
)
def test_extract_semester_criteria(query, semester, season):
    assert extract_semester_criteria(query) == {"semester_num": semester, "season": season}


@pytest.mark.parametrize(
    ("query", "code"),
    [
        ("Signals and Systems", "CI_3.02"),
        ("When is my Signals and Systems class?", "CI_3.02"),
        ("when is my physics lecture", "CI_1.07"),
        ("data science", "CI_3.09"),
        ("data management", "CI_3.03"),
        ("Tell me about machine learning", "CI_W.10"),
        ("object oriented programming", "CI_2.03"),
    ],
)
def test_find_code_by_name(module_map, query, code):
    assert find_code_by_name(query, module_map) == code


@pytest.mark.parametrize("query", ["what is the schedule", "quantum chemistry", ""])
def test_find_code_by_name_returns_none_without_a_match(module_map, query):
    assert find_code_by_name(query, module_map) is None


def _codes(results):
    return {line.split(":")[0] for line in results}


def test_modules_for_winter_semester_include_earlier_winter_semesters(module_map):
    codes = _codes(get_modules_from_map(module_map, {"semester_num": 3, "season": None}))
    assert "CI_1.02" in codes
    assert "CI_3.02" in codes
    assert not any(c.startswith(("CI_2", "CI_4", "CI_W", "CI_K")) for c in codes)


def test_electives_are_offered_from_semester_four(module_map):
    results = get_modules_from_map(module_map, {"semester_num": 4, "season": None})
    codes = _codes(results)
    assert {"CI_2.03", "CI_4.01", "CI_W.10", "CI_K.01"} <= codes
    assert "CI_W.10: Machine learning (Elective/Key Competence)" in results
    assert not any(c.startswith(("CI_1", "CI_3")) for c in codes)


def test_season_only_query_returns_whole_season(module_map):
    codes = _codes(get_modules_from_map(module_map, {"semester_num": None, "season": "summer"}))
    assert {"CI_2.03", "CI_4.01", "CI_6.01"} <= codes
    assert not any(c.startswith(("CI_1", "CI_3", "CI_5", "CI_7")) for c in codes)


def test_no_semester_or_season_returns_nothing(module_map):
    assert get_modules_from_map(module_map, {"semester_num": None, "season": None}) == []


def test_keywords_match_whole_words_only():
    # 'ects' used to fire inside 'subjects' and send list questions to module details
    assert detect_query_intent("Which subjects will I have next semester?")["intent"] == "modules_list"


@pytest.mark.parametrize("query", ["Show all modules for semester 6", "list the electives"])
def test_plural_module_words_route_to_module_list(query):
    assert detect_query_intent(query)["intent"] == "modules_list"


def test_question_naming_a_module_falls_back_to_module_info(module_map):
    query = "What will I learn in Parallel Programming?"
    assert detect_query_intent(query)["intent"] == "general"
    assert detect_query_intent(query, module_map)["intent"] == "module_info"
    assert detect_query_intent("How do I register for exams?", module_map)["intent"] == "general"


@pytest.mark.parametrize(
    ("query", "code"),
    [
        ("How many ECTS is Physics?", "CI_1.07"),
        ("Who teaches Computer Networks?", "CI_2.04"),
        ("Is the microprocessor lab on Thursday?", "CI_3.08"),
        ("Are there block dates for Fundamentals of Computer Science and Networks?", "CI_1.02"),
    ],
)
def test_find_code_by_name_ignores_filler_and_prefers_full_names(module_map, query, code):
    assert find_code_by_name(query, module_map) == code


@pytest.mark.parametrize("query", ["How long is the bachelor program?", "what programming do we do"])
def test_generic_words_alone_do_not_pick_a_module(module_map, query):
    assert find_code_by_name(query, module_map) is None
