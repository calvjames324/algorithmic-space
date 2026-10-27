from dataclasses import dataclass


@dataclass(frozen=True)
class DecoderPaths:
    root: str
    embedding: str
    blocks: str
    block_output: str
    final_norm: str

    def block_path(self, index: int) -> str:
        return self.blocks.format(i=index)

    def block_output_path(self, index: int) -> str:
        return self.block_output.format(i=index)


@dataclass(frozen=True)
class ModelProfile:
    model_id: str
    family: str
    local_paths: DecoderPaths
    hf_paths: DecoderPaths
    notes: str = ""
