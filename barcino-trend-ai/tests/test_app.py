"""Streamlit UI smoke tests. No network calls or live model answers."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from streamlit.testing.v1 import AppTest

APP=Path(__file__).resolve().parents[1]/'app.py'

def test_app_starts_without_api_and_does_not_fake_results():
    app=AppTest.from_file(str(APP),default_timeout=30).run()
    assert not app.exception
    assert len(app.session_state.sources)==15
    assert app.session_state.history==[]
    assert app.session_state.test_runs=={}
    assert app.session_state.ratings=={}
    assert app.session_state.store is None
    assert any('API key' in str(m.value) for m in app.info)
    assert any(b.label=='Build / rebuild knowledge index' and b.disabled for b in app.button)


def test_source_selection_and_restore_work_without_api():
    app=AppTest.from_file(str(APP),default_timeout=30).run()
    next(m for m in app.multiselect if m.label=='Select sources for the next index build').set_value(['S01','S02'])
    next(b for b in app.button if b.label=='Keep selected sources only').click().run()
    assert not app.exception
    assert len(app.session_state.sources)==2
    next(b for b in app.button if b.label=='Restore the starter collection').click().run()
    assert not app.exception
    assert len(app.session_state.sources)==15
