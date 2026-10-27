"""Architecture metadata for the Qwen 3.5 hybrid text decoder."""
from src.models.spec import DecoderPaths, ModelProfile

LAYER_TYPES = tuple("full_attention" if (index + 1) % 4 == 0 else "linear_attention" for index in range(32))

PROFILE = ModelProfile(
    model_id="Qwen/Qwen3.5-9B",
    family="qwen3_5",
    local_paths=DecoderPaths(root="model.language_model", embedding="model.language_model.embed_tokens",
                             blocks="model.language_model.layers.{i}", block_output="model.language_model.layers.{i}",
                             final_norm="model.language_model.norm"),
    hf_paths=DecoderPaths(root="model.language_model", embedding="model.language_model.embed_tokens",
                          blocks="model.language_model.layers.{i}", block_output="model.language_model.layers.{i}",
                          final_norm="model.language_model.norm"),
    notes="Hybrid dense decoder: three Gated DeltaNet layers followed by one full-attention layer.",
)

