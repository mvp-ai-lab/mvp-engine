"""Structure assertions for OpenBee model-compile engine wiring."""

import ast
import inspect
import textwrap

from mvp_engine.kit.mllm import MLLMModelKit
from mvp_engine.testing.structure import structure_assertion


@structure_assertion(
    id="model_compile.engine",
    checks="Engine prepares model compile through the shared model kit.",
    failure_means="The recipe may expose compile config but never apply it during model setup.",
    repair="Route config.model.compile fields into self.model_kit.apply_model_compile(...).",
)
def test_engine_structure(engine_class: object):
    """Test that the engine prepares model compile through the model kit."""
    prepare_source = textwrap.dedent(inspect.getsource(engine_class.prepare_model))
    assert "self.config.model.compile.enabled" in prepare_source
    assert "self.config.model.compile.backend" in prepare_source
    assert "self.config.model.compile.mode" in prepare_source
    assert "self.model_kit.apply_model_compile" in prepare_source

    source = textwrap.dedent(inspect.getsource(MLLMModelKit.apply_model_compile))
    tree = ast.parse(source)

    compile_call = None
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "compile"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "model"
        ):
            compile_call = node
            break

    assert compile_call is not None, "MLLMModelKit.apply_model_compile must call model.compile(...)."

    keyword_values = {keyword.arg: ast.unparse(keyword.value) for keyword in compile_call.keywords}
    assert keyword_values.get("backend") == "backend", "model.compile must pass the backend argument."
    assert keyword_values.get("mode") == "mode", "model.compile must pass the mode argument."
