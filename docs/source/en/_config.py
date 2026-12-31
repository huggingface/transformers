# docstyle-ignore
INSTALL_CONTENT = """
# Transformers installation
! pip install transformers datasets evaluate accelerate
# To install from source instead of the last release, comment the command above and uncomment the following one.
# ! pip install git+https://github.com/huggingface/transformers.git
"""

notebook_first_cells = [{"type": "code", "content": INSTALL_CONTENT}]
black_avoid_patterns = {
    "{processor_class}": "FakeProcessorClass",
    "{model_class}": "FakeModelClass",
    "{object_class}": "FakeObjectClass",
}

# Docstring coverage report (doc-builder `--coverage_report`): model classes document their usage example on
# `forward`, so `*PreTrainedModel` base classes don't need one of their own.
docstring_coverage = {"base_class_suffixes": ["PreTrainedModel"]}
