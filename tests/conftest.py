import json

import pytest

from config import CLASS_SCHEDULE_PATH, MODULE_MAP_PATH


@pytest.fixture(scope="session")
def module_map():
    with open(MODULE_MAP_PATH, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def schedule_data():
    with open(CLASS_SCHEDULE_PATH, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def season(monkeypatch):
    """Pin the semester season so schedule tests don't depend on today's date."""
    import logic_engine

    def _set(active, season_name="Winter"):
        monkeypatch.setattr(logic_engine, "is_semester_active", lambda semester: (active, season_name))

    return _set
