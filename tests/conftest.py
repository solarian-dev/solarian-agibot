import pytest


@pytest.fixture(autouse=True)
def bundled_skill_config(tmp_path, monkeypatch):
    """Skills read their bundled yaml, not whatever project the shell is in."""
    conf = tmp_path / "conf"
    (conf / "skills").mkdir(parents=True)
    monkeypatch.setenv("SOLARIAN_CONF_PATH", str(conf))
    return conf / "skills"
