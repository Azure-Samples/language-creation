def test_scaffolding_imports():
    # Ensure placeholder modules import without raising runtime errors.
    modules = [
        "pipelines.indexer.runner",
        "pipelines.dialogues.runner",
        "pipelines.translate.runner",
        "pipelines.evaluate.runner",
        "domain.prompts",
        "config.settings",
    ]
    for m in modules:
        __import__(m)
