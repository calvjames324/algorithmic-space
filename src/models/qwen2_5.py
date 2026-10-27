from src.models.base import CausalLm
from src.models.spec import DecoderPaths, ModelProfile


PROFILE = ModelProfile(
    model_id="WeiboAI/VibeThinker-3B",
    family="qwen2.5",
    local_paths=DecoderPaths(
        root="model",
        embedding="model.embedding_hook",
        blocks="model.layers.{i}",
        block_output="model.layers.{i}.residual_post_hook",
        final_norm="model.final_norm_hook",
    ),
    hf_paths=DecoderPaths(
        root="model",
        embedding="model.embed_tokens",
        blocks="model.layers.{i}",
        block_output="model.layers.{i}",
        final_norm="model.norm",
    ),
    notes="Qwen-based decoder. Local residual hooks are already available in src.core.layers.",
)


class VibeThinkerCausalLm(CausalLm):
    """Compatibility alias for the Qwen-style local architecture."""


__all__ = ["PROFILE", "VibeThinkerCausalLm"]
