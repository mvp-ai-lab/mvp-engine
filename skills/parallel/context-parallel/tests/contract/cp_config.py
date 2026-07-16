"""Context-parallel mesh/backend config contract assertions."""

from common import apply_recipe_config

from mvp_engine.testing.contract import ContractContext, contract_assertion


@contract_assertion(
    id="cp.config.mesh_backend",
    checks="Recipe configs can activate the shared context-parallel runtime safely.",
    failure_means="The recipe may parse correctly but launch an unsupported or internally inconsistent CP setup.",
    repair=(
        "Set parallel.mesh.context/shard/tensor and parallel.backend_kwargs.cp so active CP uses "
        "implementation='ulysses', a supported attention backend, FSDP shard > 1, and no TP built-in sequence parallel."
    ),
)
def assert_cp_config_contract(ctx: ContractContext) -> None:
    """Assert CP mesh/backend config can activate the shared runtime safely."""
    for config in ctx.configs():
        mesh = config.parallel.mesh
        backend_kwargs = config.parallel.backend_kwargs
        cp_config = backend_kwargs.cp

        assert isinstance(mesh.context, int), "parallel.mesh.context must be an int."
        assert mesh.context >= 1 or mesh.context == -1, "parallel.mesh.context must be >= 1 or -1."
        assert isinstance(backend_kwargs.tp.builtin_sequence_parallel, bool), (
            "tp.builtin_sequence_parallel must be a bool."
        )
        assert cp_config.implementation == "ulysses", "Only cp.implementation='ulysses' is currently supported."
        assert cp_config.attn_implementation in {"sdpa", "flash_attention_2"}, (
            "cp.attn_implementation must be sdpa or flash_attention_2."
        )
        assert isinstance(cp_config.grad_sync, bool), "cp.grad_sync must be a bool."
        assert cp_config.grad_reduce_dtype in {"same", "float32"}, "cp.grad_reduce_dtype must be same or float32."

        if mesh.context > 1 or mesh.context == -1:
            assert mesh.shard != 1, "This repo requires FSDP2 shard > 1 when context mesh is active."
            assert not backend_kwargs.tp.builtin_sequence_parallel, (
                "TP built-in sequence parallel is not compatible with active context parallel."
            )


apply_recipe_config(globals())
