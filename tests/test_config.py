import json

import pytest

from src.config import CONFIG, load_config


def test_the_project_config_loads():
    assert load_config() == CONFIG


@pytest.mark.parametrize("change", ["missing", "misspelled"])
def test_wrong_settings_are_named(tmp_path, change):
    config = json.loads(json.dumps(CONFIG))
    value = config["alert"].pop("cost_miss")
    if change == "misspelled":
        config["alert"]["cost_mis"] = value
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="alert.cost_miss"):
        load_config(path)
