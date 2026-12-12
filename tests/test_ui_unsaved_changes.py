from pathlib import Path


def test_editor_js_has_unsaved_changes_check():
    # static/editor.js is a minified bundle: function names live only in the sources.
    content = "\n".join(path.read_text(encoding="utf-8") for path in sorted(Path("frontend/editor/src").glob("*.mjs")))
    
    assert "function isCurrentEditorDirty()" in content
    assert "confirm(" in content
    assert "originalRulesContent" in content
    assert "originalProvidersContent" in content
