"""Context-parallel mesh/backend config contract assertions."""

from common import apply_recipe_config

from mvp_engine.testing.contract import ContractContext, contract_assertion


@contract_assertion(
    id="cp.config.mesh_backend",
    checks="Recipe configs can activate the shared context-parallel runtime safely.",
    failure_means="The recipe may parse correctly but launch an unsupported or internally inconsistent CP setup.",
    repair=(
        "Set parallel.mesh.context/shard/tensor and parallel.context_parallel so active CP uses "
        "implementation='ulysses', a supported attention backend, and FSDP shard > 1."
    ),
)
def assert_cp_config_contract(ctx: ContractContext) -> None:
    """Assert CP mesh/backend config can activate the shared runtime safely."""
    for config in ctx.configs():
        mesh = config.parallel.mesh
        context_parallel = config.parallel.context_parallel

        assert isinstance(mesh.context, int), "parallel.mesh.context must be an int."
        assert mesh.context >= 1 or mesh.context == -1, "parallel.mesh.context must be >= 1 or -1."
        assert context_parallel.implementation == "ulysses", "Only cp.implementation='ulysses' is currently supported."
        assert context_parallel.attn_implementation in {"sdca", "flash_attention_2"}, (
            "cp.attn_implementation must be sdca or flash_attention_2."
        )

        if mesh.context > 1 or mesh.context == -1:
            assert mesh.shard != 1, "This repo requires FSDP2 shard > 1 when context mesh is active."


apply_recipe_config(globals())
