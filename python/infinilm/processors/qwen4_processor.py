from .qwen3_5_processor import Qwen35Processor


class Qwen4Processor(Qwen35Processor):
    _model_name = "Qwen4"

    def __init__(self, model_dir_path: str):
        super().__init__(model_dir_path)
        if self.processor is None:
            # Older AutoProcessor versions may not recognize Qwen4.
            try:
                from transformers.models.qwen3_vl.processing_qwen3_vl import (
                    Qwen3VLProcessor,
                )

                self.processor = Qwen3VLProcessor.from_pretrained(
                    model_dir_path, trust_remote_code=True
                )
            except (ImportError, OSError, ValueError, TypeError):
                # Text-only checkpoints can still use the tokenizer.
                return
            if self.processor.tokenizer is None:
                self.processor.tokenizer = self.tokenizer

        image_processor = getattr(self.processor, "image_processor", None)
        size = getattr(image_processor, "size", None) or {}
        self.image_min_pixels = int(size.get("shortest_edge", self.image_min_pixels))
        if not 0 < self.image_min_pixels <= 2000000:
            raise ValueError("Qwen4 image `shortest_edge` must be in [1, 2000000].")
