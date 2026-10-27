from src.models.spec import DecoderPaths, ModelProfile


PROFILE = ModelProfile(
    model_id="ibm-granite/granite-4.1-8b",
    family="granite4.1",
    local_paths=DecoderPaths(
        root="model",
        embedding="model.embed_tokens",
        blocks="model.layers.{i}",
        block_output="model.layers.{i}",
        final_norm="model.norm",
    ),
    hf_paths=DecoderPaths(
        root="model",
        embedding="model.embed_tokens",
        blocks="model.layers.{i}",
        block_output="model.layers.{i}",
        final_norm="model.norm",
    ),
    notes="Dense decoder-only Granite 4.1 architecture; block outputs are post-residual decoder states.",
)


__all__ = ["PROFILE"]
