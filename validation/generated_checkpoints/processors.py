"""Run publisher processors on raw media and return their actual model inputs for comparison."""

import json
import re
from contextlib import nullcontext

import numpy as np
import publisher_sources
import torch


def spectral_analysis(width):
    """Keep PyTorch's FP32 window and transform choice consistent across CPU wheels."""
    if not publisher_sources.LINUX_X86_64:
        return nullcontext()
    import pytorch_spectral

    return pytorch_spectral.analysis(width)


def marker_tokenizer():
    """Give the publisher named markers for expansion. No prompt text is tokenized."""
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    named = {
        name + "_token": "<|" + name + "|>"
        for name in ("image", "video", "audio", "boi", "eoi", "boa", "eoa", "vision_start", "vision_end")
    }
    tokens = [*named.values(), "<|content_image|>", "<|content_audio_input|>", "<|patch|>"]
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({token: i for i, token in enumerate(tokens)})),
        extra_special_tokens=named,
    )


def prompt_processor(family, config, **components):
    """Bind the component under test and the defaults required by the publisher constructor."""
    import transformers as tr

    def bind(cls, **defaults):
        return cls(
            tokenizer=marker_tokenizer(),
            **{name: components[name] if name in components else factory() for name, factory in defaults.items()},
        )

    if family == "gemma4":
        name = "Gemma4Unified" if config.model_type == "gemma4_unified" else "Gemma4"
        return bind(
            getattr(tr, name + "Processor"),
            image_processor=getattr(tr, name + "ImageProcessor"),
            video_processor=getattr(tr, name + "VideoProcessor"),
            feature_extractor=getattr(tr, name + "AudioFeatureExtractor"),
        )
    if family == "inkling":
        return bind(
            tr.InklingProcessor, image_processor=tr.InklingImageProcessor, feature_extractor=tr.InklingFeatureExtractor
        )
    if family == "inkling2_loop":
        return bind(tr.Inkling2Processor, image_processor=tr.Inkling2ImageProcessor)
    if family in {"muse_glimmer", "muse_spark"}:
        vision = dict(image_processor=tr.MuseGlimmerImageProcessor, video_processor=tr.MuseGlimmerVideoProcessor)
        if family == "muse_spark":
            return bind(tr.MuseSparkProcessor, **vision, feature_extractor=tr.MuseSparkFeatureExtractor)
        if getattr(config.vision_config, "video_compression_ratio", 1) > 1:
            return bind(publisher_sources.glimmer15("processing").MuseGlimmerProcessor, **vision)
        return bind(tr.MuseGlimmerProcessor, **vision)
    if family.startswith("qwen") or family == "lfm3_vl":
        cls = tr.Lfm3VlProcessor if family == "lfm3_vl" else tr.Qwen3VLProcessor
        return bind(cls, image_processor=tr.Qwen2VLImageProcessor, video_processor=tr.Qwen3VLVideoProcessor)
    raise publisher_sources.MissingReference(f"placeholder processor for {family}")


class PreparedFeatures:
    """Isolate a learned audio tower with an already prepared feature batch."""

    def __init__(self, tensors, family):
        names = {"features", "mask"} if family == "gemma4" else {"features"}
        if set(tensors) != names:
            raise ValueError(f"{family}: expected {names} for prepared replay")
        self.features = self.tensor(tensors["features"])
        if self.features.ndim != 3 or self.features.shape[0] != 1:
            raise ValueError("expected one prepared feature sequence")
        if "mask" in names:
            mask = self.tensor(tensors["mask"])
            if mask.shape != self.features.shape[:2] or not torch.equal(mask, mask.bool()):
                raise ValueError("invalid prepared feature mask")
            self.mask = mask.bool()

    @staticmethod
    def tensor(item):
        x = torch.tensor(item["values"], dtype=torch.float32).reshape(item["shape"])
        if not x.numel() or not x.isfinite().all():
            raise ValueError("invalid prepared input")
        return x

    def audio(self, family, config):
        return {"input_features": self.features, "input_features_mask": self.mask}

    def speech(self):
        return self.features.mT.contiguous()


class Media:
    """One processor invocation. Native prepared tensors never enter the reference."""

    def __init__(self, source, *, capture_video_text=False):
        self.capture_video_text = capture_video_text
        self.source = source
        self.tensors = {}
        self.implementation = None
        self.expansion = None

    def expand(self, processor, kind, data):
        # Measure contiguous placeholder spans in the publisher's expansion.
        # Video groups may be punctuated with timestamps or separator tokens.
        text = getattr(processor, f"replace_{kind}_token")(data, 0)
        marker = getattr(processor, kind + "_token")
        runs = re.findall(f"(?:{re.escape(marker)})+", text)
        self.expansion = [len(run) // len(marker) for run in runs]
        if kind == "video" and self.capture_video_text:
            # Remove markers inserted as explicit token IDs. All remaining
            # text, including timestamps and Muse separators, is tokenized.
            text = text.replace(marker, "")
            for name in ("boi_token", "eoi_token", "vision_start_token", "vision_end_token"):
                if token := getattr(processor, name, None):
                    text = text.replace(token, "")
            self.observe(processor.video_processor, video_text=list(text.encode("utf-8")))
        if not self.expansion:
            raise ValueError(f"{kind}: publisher produced no placeholders")

    def check_prompt(self, family, config, kind, ids):
        token = getattr(config, kind + "_token_id")
        # Locate both edges of each run, including runs at a prompt boundary.
        boundaries = np.diff(np.asarray(ids) == token, prepend=False, append=False)
        spans = np.flatnonzero(boundaries).reshape(-1, 2)
        lengths = (spans[:, 1] - spans[:, 0]).tolist()
        if lengths != self.expansion:
            raise ValueError(f"{kind}: prompt has {lengths} positions, publisher requires {self.expansion}")
        if family == "gemma4":
            edges = (
                (config.boa_token_id, config.eoa_token_id)
                if kind == "audio"
                else (config.boi_token_id, config.eoi_token_id)
            )
        elif family == "inkling":
            opening = getattr(config, kind + "_bos_token_id")
            if opening == token or any(start == 0 or ids[start - 1] != opening for start, _ in spans):
                raise ValueError(f"{kind}: expected a distinct Inkling opening marker {opening}")
            return
        elif family.startswith("qwen") or family == "lfm3_vl":
            edges = config.vision_start_token_id, config.vision_end_token_id
        else:
            return
        if any(start == 0 or end == len(ids) or (ids[start - 1], ids[end]) != edges for start, end in spans):
            raise ValueError(f"{kind}: expected framing IDs {edges}")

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
            from transformers import InklingFeatureExtractor, InklingImageProcessor, InklingProcessor

            with spectral_analysis(1600):
                processor = InklingProcessor(
                    InklingFeatureExtractor(),
                    InklingImageProcessor(),
                    marker_tokenizer(),
                    num_dmel_bins=config.audio_config.mel_vocab_size,
                )
                data, _ = processor._process_audio([samples], **kwargs)
            self.expand(processor, "audio", data)
            ids, mask = data["audio_input_ids"], data["audio_input_ids_mask"]
            self.observe(processor, codes=ids, mask=mask.int())
            return {"audio_input_ids": ids.long(), "audio_input_ids_mask": mask}

        if family == "muse_spark":
            from transformers import MuseSparkFeatureExtractor

            processor = MuseSparkFeatureExtractor()
            data = processor([samples], **kwargs)
            self.expand(prompt_processor(family, config, feature_extractor=processor), "audio", data)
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
        self.expand(prompt_processor(family, config, feature_extractor=processor), "audio", data)
        values, mask = data["input_features"].float(), data["input_features_mask"]
        self.observe(processor, features=values, mask=mask.int())
        return {"input_features": values, "input_features_mask": mask.bool()}

    def speech(self):
        module = publisher_sources.module("feature_extraction_lfm3_audio.py")
        processor = module.Lfm3AudioFeatureExtractor.from_dict(
            json.loads(publisher_sources.verified("preprocessor_config.json"))
        )
        samples, kwargs = self.waveform()
        with spectral_analysis(processor.n_fft):
            features = processor(samples, **kwargs)["input_features"].float()
        self.observe(processor, features=features.mT.contiguous())
        return features

    @property
    def is_video(self):
        return self.source["sampling"] is not None

    def visual(self, family, config, path, projector=None):
        """Decode raw RGB8, then run the image or video processor registered for this tower."""
        video = self.is_video
        height, width = self.source["height"], self.source["width"]
        frames = np.asarray(self.source["frames"], dtype=np.uint8).reshape(-1, height, width, 3)
        if family == "mistral3":
            from transformers import PixtralImageProcessor

            patch = config.vision_config.patch_size
            edge = config.vision_config.image_size
            processor = PixtralImageProcessor(
                size={"longest_edge": edge}, patch_size={"height": patch * config.spatial_merge_size, "width": patch * config.spatial_merge_size}
            )
            data = processor(frames[0], return_tensors="pt")
            pixels = data["pixel_values"]
            h, w = (int(x) // patch for x in data["image_sizes"][0])
            patches = pixels[0].unfold(1, patch, patch).unfold(2, patch, patch)
            grid = [[1, h, w]]
            self.observe(processor, pixels=patches.permute(1, 2, 0, 3, 4).reshape(h*w, -1),
                         grid=grid, extent=grid)
            merge = config.spatial_merge_size
            self.expansion = [w // merge] * (h // merge)
            return dict(data)
        processor = self._processor(family, config, path, projector)
        if video:
            sampling = self.source["sampling"]
            data = processor(
                frames,
                video_metadata={"total_num_frames": len(frames), "fps": sampling["fps"]},
                return_metadata=True,
                return_tensors="pt",
            )
            indices = list(data["video_metadata"][0].frames_indices)
            if (
                len(indices) != sampling["count"]
                or sorted(set(indices)) != indices
                or not 0 <= indices[0] <= indices[-1] < len(frames)
            ):
                raise ValueError(f"publisher selected invalid frames {indices} for {sampling}")
        else:
            if len(frames) != 1:
                raise ValueError("expected a single RGB image")
            data = processor(frames[0], return_tensors="pt")

        kind = "video" if video else "image"
        if family != "lfm3_audio":  # Omni's direct vision tower has no language prompt.
            expander = prompt_processor(family, config, **{kind + "_processor": processor})
            self.expand(expander, kind, data)
        key = "pixel_values_videos" if video else "pixel_values"
        pixels = data[key]
        if family == "gemma4":
            positions = data[kind + "_position_ids"].long()
            # Publisher coordinates are (x, y), with (-1, -1) on pad slots.
            xy = positions.amax(dim=1) + 1
            grid = torch.stack([torch.ones_like(xy[:, 0]), xy[:, 1], xy[:, 0]], dim=-1)
            if not torch.equal((positions >= 0).all(-1).sum(-1), grid.prod(-1)):
                raise ValueError("publisher patch grid is not rectangular")
            if projector is not None and not video:
                # The GGUF image input uses variable-length rows. The
                # publisher pads to its configured budget even without resize.
                n = int(grid.prod())
                if (positions[:, n:] != -1).any() or pixels[:, n:].count_nonzero():
                    raise ValueError("cannot remove populated image patches")
                positions, pixels = positions[:, :n], pixels[:, :n]
            observed = pixels
            if projector is not None and config.model_type == "gemma4_unified":
                # Only the native observation uses planar patches. The
                # publisher runs on RGB and the inverse-permuted weights.
                observed = pixels.unflatten(-1, (-1, 3)).transpose(-2, -1).flatten(-2)
            self.observe(processor, pixels=observed, grid=grid, extent=grid, positions=positions)
            result = {key: pixels, kind + "_position_ids": positions}
            if video:
                result["num_frames_per_video"] = data["num_frames_per_video"]
            return result
        if family == "inkling":
            self.observe(processor, pixels=pixels)
            return {key: pixels}
        grid_key = kind + "_grid_thw"
        grid = data[grid_key].long()
        observed_grid = grid
        if video:
            # Native prompts interleave timestamps and individual temporal
            # groups. Keep the whole-video grid for the publisher forward.
            if grid.shape != (1, 3) or (grid <= 0).any():
                raise ValueError(f"invalid single-video patch grid {grid}")
            observed_grid = grid.repeat(int(grid[0, 0]), 1)
            observed_grid[:, 0] = 1
        self.observe(processor, pixels=pixels, grid=observed_grid)
        return {key: pixels, grid_key: grid}

    def _processor(self, family, config, path, projector):
        import transformers as tr

        vc = config.vision_config
        video = self.is_video
        sampling = {"num_frames": self.source["sampling"]["count"]} if video else {}
        directory = path.parent if path.is_file() else path
        member = directory / ("video_preprocessor_config.json" if video else "preprocessor_config.json")
        combined = directory / "processor_config.json"
        options = {}
        if combined.is_file():
            options = json.loads(combined.read_text()).get("video_processor" if video else "image_processor", {})
        if not options and member.is_file():
            options = json.loads(member.read_text())

        if family == "gemma4":
            if config.model_type == "gemma4_unified":
                cls = tr.Gemma4UnifiedVideoProcessor if video else tr.Gemma4UnifiedImageProcessor
            else:
                cls = tr.Gemma4VideoProcessor if video else tr.Gemma4ImageProcessor
            budget = config.vision_soft_tokens_per_image
            settings = dict(
                patch_size=vc.patch_size,
                pooling_kernel_size=vc.pooling_kernel_size,
                max_soft_tokens=budget,
            )
            if projector is not None and not video:
                # Aligned images within the published GGUF variable-resolution
                # budget retain their original resolution.
                unit = vc.patch_size * vc.pooling_kernel_size
                h, w = self.source["height"], self.source["width"]
                if h % unit or w % unit or not 40 <= (h // unit) * (w // unit) <= budget:
                    raise ValueError("GGUF image requires an independent aligned resize")
                settings["do_resize"] = False
            return cls(**(settings | options | sampling))
        if family == "inkling":
            return tr.InklingImageProcessor(size={"height": vc.patch_size, "width": vc.patch_size})
        if family == "inkling2_loop":
            side = vc.native_patch_size * vc.adapter_merge_size
            return tr.Inkling2ImageProcessor(size={"height": side, "width": side})
        if family in {"muse_glimmer", "muse_spark"}:
            cls = tr.MuseGlimmerVideoProcessor if video else tr.MuseGlimmerImageProcessor
            settings = dict(
                patch_size=vc.patch_size,
                temporal_patch_size=vc.patch_temporal,
                merge_size=vc.merge_size,
            )
            if video and getattr(vc, "video_compression_ratio", 1) > 1:
                cls = publisher_sources.glimmer15("video_processing").MuseGlimmerVideoProcessor
                settings["video_compression_ratio"] = vc.video_compression_ratio
            if projector is not None:
                settings.update(image_mean=projector["image_mean"], image_std=projector["image_std"])
            return cls(**(settings | options | sampling))
        if family.startswith("qwen") or family in {"lfm3_vl", "lfm3_audio"}:
            cls = tr.Qwen3VLVideoProcessor if video else tr.Qwen2VLImageProcessor
            if family.startswith("qwen") and projector is not None:
                options = dict(
                    image_mean=projector["image_mean"],
                    image_std=projector["image_std"],
                    size={
                        "shortest_edge": projector["image_min_pixels"],
                        "longest_edge": projector["image_max_pixels"],
                    },
                    patch_size=vc.patch_size,
                    merge_size=vc.spatial_merge_size,
                    temporal_patch_size=vc.temporal_patch_size,
                )
            if video:
                options.update(**sampling, fps=None, min_frames=vc.temporal_patch_size)
            return cls(**options)
        raise publisher_sources.MissingReference(f"visual processor for {family}")
