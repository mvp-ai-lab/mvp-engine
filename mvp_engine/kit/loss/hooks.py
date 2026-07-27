"""Loss-kit engine hooks."""

from mvp_engine.engine.hooks import Hook, HookContext, on


class TokenLossPlanHook(Hook):
    """Validate token-loss and parallel-plan reduction semantics."""

    @on("prepare_model.exit")
    def check(self, ctx: HookContext) -> None:
        """Require the bound model plan to match the token-loss kit."""
        _, plan = ctx.result
        kit = ctx.engine.token_loss_kit
        if plan.mesh is not kit.parallel_mesh:
            raise ValueError("token_loss_kit mesh must match parallel_plan.mesh.")
        if plan.dp.gradient_reduction != "sum":
            raise ValueError("token-normed loss requires data_parallel.gradient_reduction='sum'.")


__all__ = ["TokenLossPlanHook"]
