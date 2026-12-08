import pytest

from config import DAY_NAMES, decode_class_type, format_room_info
from logic_engine import get_all_schedule_for_semester, get_schedule_for_day, get_schedule_for_module

ENTRIES = [
    {"semester": 3, "day": "Monday", "start_time": "16:00", "module_name": "Signals and Systems"},
    {"semester": 3, "day": "Monday", "start_time": "08:15", "module_name": "Higher Mathematics"},
    {"semester": 3, "day": "Tuesday", "start_time": "10:00", "module_name": "Data Science"},
    {"semester": 1, "day": "Monday", "start_time": "12:15", "module_name": "Physics"},
]


def test_schedule_for_module_matches_case_insensitive_substring():
    names = [e["module_name"] for e in get_schedule_for_module("signals and systems", ENTRIES)]
    assert names == ["Signals and Systems"]
    assert get_schedule_for_module("Robotics", ENTRIES) == []


def test_schedule_for_module_on_real_timetable(schedule_data):
    results = get_schedule_for_module("Signals and Systems", schedule_data)
    assert results, "Signals and Systems should be in the committed timetable"
    assert {e["semester"] for e in results} == {3}
    assert {e["type"] for e in results} >= {"L", "E"}


def test_schedule_for_day_filters_sorts_and_normalises_day(season):
    season(active=True)
    results, is_active, current = get_schedule_for_day(3, "  monday ", ENTRIES)
    assert is_active is True
    assert current == "Winter"
    assert [e["start_time"] for e in results] == ["08:15", "16:00"]


def test_schedule_for_day_returns_nothing_when_semester_is_off_season(season):
    season(active=False, season_name="Summer")
    assert get_schedule_for_day(3, "Monday", ENTRIES) == ([], False, "Summer")


def test_all_schedule_for_semester_groups_by_weekday():
    by_day = get_all_schedule_for_semester(3, ENTRIES)
    assert list(by_day) == ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    assert [e["start_time"] for e in by_day["Monday"]] == ["08:15", "16:00"]
    assert [e["module_name"] for e in by_day["Tuesday"]] == ["Data Science"]
    assert by_day["Friday"] == []


@pytest.mark.parametrize(("semester", "season_name"), [(1, "Winter"), (3, "Winter"), (2, "Summer"), (4, "Summer")])
def test_semester_activity_follows_season(monkeypatch, semester, season_name):
    import config

    monkeypatch.setattr(config, "get_current_season", lambda: season_name)
    assert config.is_semester_active(semester) == (True, season_name)
    other = "Summer" if season_name == "Winter" else "Winter"
    monkeypatch.setattr(config, "get_current_season", lambda: other)
    assert config.is_semester_active(semester) == (False, other)


def test_class_type_and_room_formatting():
    assert decode_class_type("L&E") == "Lecture & Exercise"
    assert decode_class_type("XYZ") == "XYZ"
    assert format_room_info("Hörsaal 1", "01", "00", "215") == "Hörsaal 1, Building 1, Ground Floor, Room 215"
    assert format_room_info("Seminarraum 7", "04", "02", "130") == "Seminarraum 7, Building 4, Floor 2, Room 130"
    assert format_room_info("Online") == "Online"


def test_committed_timetable_is_well_formed(schedule_data):
    required = {"semester", "day", "start_time", "end_time", "module_name", "type", "professor"}
    for entry in schedule_data:
        assert required <= entry.keys(), entry
        assert entry["day"] in DAY_NAMES, entry
        assert 1 <= entry["semester"] <= 7, entry
        assert entry["start_time"] < entry["end_time"], entry


def test_schedule_lookup_handles_cut_off_names_and_group_suffixes():
    rows = [
        {"module_name": "Physics: Mechanics, Electricity and"},
        {"module_name": "Fundamentals of Computer Science and Networks Group 2"},
        {"module_name": "Data Science"},
    ]
    assert get_schedule_for_module("Physics: Mechanics, electricity and magnetism", rows) == [rows[0]]
    assert get_schedule_for_module("Fundamentals of computer science and networks", rows) == [rows[1]]
    # a short row name must not match every longer module name that starts with it
    assert get_schedule_for_module("Data science and machine learning", rows) == []
