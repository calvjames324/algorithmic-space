"""Architecture metadata for the Ministral 3 text decoder."""
from src.models.spec import DecoderPaths, ModelProfile

PROFILE = ModelProfile(
    model_id="mistralai/Ministral-3-8B-Instruct-2512-BF16",
    family="ministral3",
    local_paths=DecoderPaths(root="model.language_model", embedding="model.language_model.embed_tokens",
                             blocks="model.language_model.layers.{i}", block_output="model.language_model.layers.{i}",
                             final_norm="model.language_model.norm"),
    hf_paths=DecoderPaths(root="model.language_model", embedding="model.language_model.embed_tokens",
                          blocks="model.language_model.layers.{i}", block_output="model.language_model.layers.{i}",
                          final_norm="model.language_model.norm"),
    notes="Load Mistral3ForConditionalGeneration, but forward only through model.language_model.",
)

