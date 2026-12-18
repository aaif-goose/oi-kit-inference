"""Run publisher processors on raw media and return their actual model inputs for comparison."""

from contextlib import nullcontext
import json

import numpy as np
import publisher_sources
import torch


class Media:
    """One processor invocation. Native prepared tensors never enter the reference."""

    def __init__(self, source):
        self.source = source
        self.tensors = {}
        self.implementation = None

    def observe(self, processor, **tensors):
        name = type(processor).__name__
        if self.implementation is not None and self.implementation != name:
            raise ValueError("inconsistent processor invocation")
        self.implementation = name
        for key, tensor in tensors.items():
            value = torch.as_tensor(tensor)
            if value.device.type != "cpu" or not value.numel() or not value.isfinite().all():
                raise ValueError(f"{name}: invalid {key}")
            if key in self.tensors:
                raise ValueError(f"{name}: duplicate {key}")
            self.tensors[key] = {"shape": list(value.shape), "values": value.flatten().tolist()}

    def waveform(self):
        samples = np.asarray(self.source["samples"], dtype=np.float32)
        if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
            raise ValueError("expected finite mono PCM")
        return samples, {"sampling_rate": self.source["sampling_rate"], "return_tensors": "pt"}

    def audio(self, family, config):
        samples, kwargs = self.waveform()
        if family == "inkling":
            from tokenizers import Tokenizer, models
            from transformers import (
                InklingFeatureExtractor,
                InklingImageProcessor,
                InklingProcessor,
                PreTrainedTokenizerFast,
            )

            # The processor binds four special tokens at construction. The
            # generated prompt supplies IDs directly, so no text is tokenized.
            tokens = ["<|unused_200054|>", "<|unused_200053|>", "<|content_image|>", "<|content_audio_input|>"]
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=Tokenizer(models.WordLevel({t: i for i, t in enumerate(tokens)}))
            )
            spectral = nullcontext()
            if publisher_sources.LINUX_X86_64:
                import pytorch_spectral

                spectral = pytorch_spectral.analysis(1600)
            with spectral:
                processor = InklingProcessor(
                    InklingFeatureExtractor(),
                    InklingImageProcessor(),
                    tokenizer,
                    num_dmel_bins=config.audio_config.mel_vocab_size,
                )
                data, _ = processor._process_audio([samples], **kwargs)
            ids, mask = data["audio_input_ids"], data["audio_input_ids_mask"]
            self.observe(processor, codes=ids, mask=mask.int())
            return {"audio_input_ids": ids.long(), "audio_input_ids_mask": mask}

        if family == "muse_spark":
            from transformers import MuseSparkFeatureExtractor

            processor = MuseSparkFeatureExtractor()
            data = processor([samples], **kwargs)
            wave, mask = data["input_values"], data["input_values_mask"]
            self.observe(processor, waveform=wave, mask=mask.int())
            return {"input_values": wave, "input_values_mask": mask.bool()}

        if family != "gemma4":
            raise publisher_sources.MissingReference(f"audio processor for {family}")
        if config.model_type == "gemma4_unified":
            from transformers import Gemma4UnifiedAudioFeatureExtractor

            processor = Gemma4UnifiedAudioFeatureExtractor()
        else:
            from transformers import Gemma4AudioFeatureExtractor

            processor = Gemma4AudioFeatureExtractor()
        data = processor([samples], **kwargs)
        values, mask = data["input_features"].float(), data["input_features_mask"]
        self.observe(processor, features=values, mask=mask.int())
        return {"input_features": values, "input_features_mask": mask.bool()}

    def speech(self):
        module = publisher_sources.module("feature_extraction_lfm3_audio.py")
        processor = module.Lfm3AudioFeatureExtractor.from_dict(
            json.loads(publisher_sources.verified("preprocessor_config.json"))
        )
        samples, kwargs = self.waveform()
        features = processor(samples, **kwargs)["input_features"].float()
        self.observe(processor, features=features.mT.contiguous())
        return features
