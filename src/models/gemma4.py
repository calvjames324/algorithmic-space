from src.models.spec import DecoderPaths, ModelProfile


PROFILE = ModelProfile(
    model_id="google/gemma-4-12B",
    family="gemma4",
    local_paths=DecoderPaths(
        root="language_model",
        embedding="language_model.embed_tokens",
        blocks="language_model.layers.{i}",
        block_output="language_model.layers.{i}",
        final_norm="language_model.norm",
    ),
    hf_paths=DecoderPaths(
        root="language_model",
        embedding="language_model.embed_tokens",
        blocks="language_model.layers.{i}",
        block_output="language_model.layers.{i}",
        final_norm="language_model.norm",
    ),
    notes="Text-only decoder path. Use the language_model subtree and ignore multimodal components for residual capture.",
)


__all__ = ["PROFILE"]
