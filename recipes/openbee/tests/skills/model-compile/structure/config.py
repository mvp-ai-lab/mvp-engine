"""Structure assertions for OpenBee model-compile config wiring."""

from omegaconf import OmegaConf

from mvp_engine.testing.structure import structure_assertion


@structure_assertion(
    id="model_compile.config",
    checks="Recipe config exposes supported torch.compile options.",
    failure_means="The recipe cannot configure model compilation through schema/config files.",
    repair="Add model.compile.enabled/backend/mode fields with supported values.",
)
def test_config_structure(config: OmegaConf):
    """Test that the recipe config exposes supported torch.compile options."""
    assert config.model.compile is not None, "Config must have a 'model.compile' section."
    assert config.model.compile.enabled in [True, False], "model.compile.enabled must be a bool."
    assert config.model.compile.backend in ["inductor", "aot_eager", "eager"], (
        "Compile backend must be 'inductor', 'aot_eager', or 'eager'."
    )
    assert config.model.compile.mode in [
        "default",
        "reduce-overhead",
        "max-autotune",
        "max-autotune-no-cudagraphs",
    ], "Compile mode must be a supported torch.compile mode."
