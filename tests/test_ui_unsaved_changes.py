def test_editor_js_has_unsaved_changes_check():
    with open('static/editor.js') as f:
        content = f.read()
    
    assert "function isCurrentEditorDirty()" in content
    assert "confirm(" in content
    assert "originalRulesContent" in content
    assert "originalProvidersContent" in content
