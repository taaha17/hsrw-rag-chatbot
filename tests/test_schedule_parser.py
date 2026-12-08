import json
import os

import pytest

from config import CLASS_SCHEDULE_PATH, DATA_FOLDER
from ingest import parse_class_schedule, schedule_from_lines

SCHEDULE_PDF = os.path.join(DATA_FOLDER, "ISE_CS.pdf")


def line(*cells):
    """Builds one PDF line from (column x position, text) pairs, splitting text into words."""
    words = []
    for x0, text in cells:
        for i, token in enumerate(text.split()):
            words.append((x0 + i, token))
    return words


def test_wrapped_module_and_lecturer_names_are_joined_per_column():
    lines = [
        line((25, "Infotronic Systems Engineering WS2025/26 1. Semester")),
        line((30, "Tuesday")),
        line((39, "8:15"), (71, "13:45"), (111, "8314"), (135, "Laboratory Analog and Digital"), (304, "PT"),
             (329, "Prof. Dr. Große-"), (423, "E-Technik Labor"), (521, "02"), (533, "01"), (546, "505")),
        # the next line continues both the module name and the lecturer
        line((135, "Engineering"), (329, "Kampmann")),
    ]
    [entry] = schedule_from_lines(lines)
    assert entry["module_name"] == "Laboratory Analog and Digital Engineering"
    assert entry["professor"] == "Prof. Dr. Große-Kampmann"
    assert entry["room"] == "E-Technik Labor"
    assert (entry["semester"], entry["day"], entry["start_time"]) == (1, "Tuesday", "08:15")
    assert (entry["building"], entry["floor"], entry["room_number"]) == ("02", "01", "505")


def test_block_course_dates_spanning_lines_are_collected():
    lines = [
        line((25, "1. Semester")),
        line((30, "Monday")),
        line((34, "16:00"), (71, "19:15"), (111, "8311"), (135, "Fundamentals"), (304, "L"), (329, "Prof. Dr. X")),
        line((135, "Block course: 29.09.25, 03.11.25,")),
        line((135, "24.11.25, 08.12.25")),
        line((135, "Start: 07.10.25")),
    ]
    [entry] = schedule_from_lines(lines)
    assert entry["block_dates"] == "29.09.25, 03.11.25, 24.11.25, 08.12.25"
    assert entry["module_name"] == "Fundamentals"


@pytest.fixture(scope="module")
def parsed():
    return parse_class_schedule(SCHEDULE_PDF, "ISE_CS.pdf")


def _find(rows, **fields):
    return [r for r in rows if all(r.get(k) == v for k, v in fields.items())]


def test_real_timetable_has_every_row(parsed):
    # 14 + 13 + 14 + 7 class rows on the four pages of the PDF
    assert len(parsed) == 48
    assert len(_find(parsed, module_code="8372")) == 5  # Bachelor Workshop II, Monday to Friday


def test_real_timetable_keeps_rows_starting_before_ten(parsed):
    [lecture] = _find(parsed, module_code="8333", type="L")
    assert (lecture["day"], lecture["start_time"], lecture["end_time"]) == ("Tuesday", "08:15", "09:45")


def test_real_timetable_names_rooms_and_lecturers(parsed):
    assert _find(parsed, module_name="Physics: Mechanics, Electricity and Magnetism")
    assert _find(parsed, module_name="Fundamentals of Business Administration")
    [lab] = _find(parsed, module_name="Laboratory: Digital Technologies and Computer Science")
    assert lab["module_code"] is None  # the PDF lists no code for this lab
    assert lab["professor"] == "Prof. Dr. Ressel / Ms. Yacizi"
    assert _find(parsed, professor="Mr. Sarmiento Castrillon")
    assert {r["room"] for r in _find(parsed, module_code="8371")} == {"digital/online"}


def test_committed_json_matches_the_parser(parsed):
    with open(CLASS_SCHEDULE_PATH, encoding="utf-8") as f:
        assert json.load(f) == parsed
