"""Export the pinned NVIDIA VoiceChat streaming reference to an off-tree NPZ."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch
import wave


MANIFEST = Path(__file__).resolve().parents[1] / "fixtures/voicechat/sources.json"


def verify_files(root, files):
    for name, expected in files.items():
        path = root / name
        with path.open("rb") as source:
            actual = hashlib.file_digest(source, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"{path}: expected SHA-256 {expected}, found {actual}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speech-source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--base-assets", type=Path, required=True)
    parser.add_argument("--system-prompt", default="")
    parser.add_argument("--decoded-checkpoint", type=Path)
    parser.add_argument("--decoded-layout")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    speech_source = args.speech_source.resolve()
    checkpoint = args.checkpoint.resolve()
    base_assets = args.base_assets.resolve()
    manifest = json.loads(MANIFEST.read_text())
    reference = manifest["streaming_reference"]
    wrapper = reference["streaming_wrapper"]
    revision = subprocess.check_output(
        ["git", "-C", speech_source, "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != manifest["revision"]:
        raise ValueError(f"expected Speech revision {manifest['revision']}, found {revision}")
    subprocess.run(
        ["git", "-C", speech_source, "diff", "--quiet", "HEAD", "--", "nemo"],
        check=True,
    )
    sample = reference["sample"]
    tts_source = "nemo/collections/speechlm2/modules/ear_tts_model.py"
    verify_files(
        speech_source,
        {
            wrapper: manifest["files_sha256"][wrapper],
            tts_source: manifest["files_sha256"][tts_source],
            sample["path"]: sample["sha256"],
        },
    )
    verify_files(checkpoint, reference["checkpoint"]["files_sha256"])
    verify_files(base_assets, reference["base_assets"]["files_sha256"])
    execution_checkpoint = checkpoint
    if args.decoded_layout or args.decoded_checkpoint:
        if args.decoded_layout not in manifest["dense_reference_layouts"] or not args.decoded_checkpoint:
            parser.error("--decoded-checkpoint requires a pinned --decoded-layout")
        execution_checkpoint = args.decoded_checkpoint.resolve()
        verify_files(execution_checkpoint, {
            key: value for key, value in reference["checkpoint"]["files_sha256"].items()
            if key != "model.safetensors"
        })

    sys.path.insert(0, str(speech_source))
    import numpy as np
    import torch

    from nemo.collections.speechlm2.inference.model_wrappers.nemotron_voicechat_inference_wrapper import (
        NemotronVoicechatInferenceWrapper,
    )
    from nemo.collections.speechlm2.modules import ear_tts_model, ear_tts_vae_codec

    def full_precision():
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    class PinnedVoiceChat(NemotronVoicechatInferenceWrapper):
        def _load_and_merge_configs(self):
            config = super()._load_and_merge_configs()
            config.model.stt.model.pretrained_llm = str(base_assets)
            config.model.stt.model.pretrained_weights = False
            config.model.speech_generation.model.pretrained_lm_name = str(base_assets)
            return config

        def _initialize_model(self):
            full_precision()
            return super()._initialize_model()

        def _prepare_tts_initial_state(self):
            # Transformers 4.56 SDPA ignores T5Gemma's attention logit softcap.
            # Select the implementation that applies it before populating the cache.
            character_encoder = self.model.tts_model.tts_model.embed_subword.backbone.encoder
            character_encoder.set_attn_implementation("eager")
            return super()._prepare_tts_initial_state()

    def seed():
        torch.manual_seed(reference["seed"])
        torch.cuda.manual_seed_all(reference["seed"])

    seed()
    model = PinnedVoiceChat({
        "model_path": str(execution_checkpoint),
        "llm_checkpoint_path": str(execution_checkpoint),
        "engine_type": "native",
        "device": "cuda:0",
        "compute_dtype": "float32",
        "speaker_name": "Aria",
        "temperature": 0.0,
        "top_p": 1.0,
        "use_codec_cache": True,
        "use_perception_cache": True,
    })
    def host(tensor):
        return tensor.detach().cpu().numpy()

    full_precision()
    prefill = {}
    with torch.inference_mode():
        embedded, positions = model._prepare_system_prompt_embeddings(args.system_prompt)
        if positions:
            stt = model.model.stt_model
            hidden = stt.llm(inputs_embeds=embedded, return_dict=True, use_cache=False)
            for name in ("lm_head", "function_head"):
                prefill[f"prefill_{name}"] = host(getattr(stt, name)(hidden.last_hidden_state).float())
            tokens = [model.tokenizer.bos_id, *model.tokenizer.text_to_ids(args.system_prompt),
                      model.tokenizer.eos_id]
            prefill["prefill_ids"] = np.asarray(tokens * model.model_cfg.get("system_prompt_repeat_n", 1))
    seed()

    scores = {"lm_head": [], "function_head": []}
    codes = []
    uniforms = []
    gaussians = []
    draw_offsets = [0]
    codec_inputs = []
    codec = model.model.tts_model.audio_codec
    decode = codec.decode

    def capture_scores(rows):
        def capture(_layer, _input, logits):
            rows.append(host(logits[:, -1:].float()))
        return capture

    infer = model.infer_one_step

    def capture_frame(*args, **kwargs):
        frame = infer(*args, **kwargs)
        if isinstance(frame["code"], torch.Tensor):
            codes.append(host(frame["code"]))
        draw_offsets.append(len(uniforms))
        return frame

    def record_draw(draw, values):
        def capture(*args, **kwargs):
            value = draw(*args, **kwargs)
            values.append(host(value.float()))
            return value
        return capture

    gumbel = ear_tts_model.gumbel_like
    uniform = record_draw(torch.rand_like, uniforms)
    gaussian = record_draw(torch.randn_like, gaussians)
    generate = ear_tts_model.RVQEARTTSModel.generate_step

    def capture_gumbel(*args, **kwargs):
        with patch.object(torch, "rand_like", uniform):
            return gumbel(*args, **kwargs)

    def capture_refinement(*args, **kwargs):
        with patch.object(ear_tts_model, "gumbel_like", capture_gumbel), patch.object(
            torch, "randn_like", gaussian
        ):
            return generate(*args, **kwargs)

    def capture_codec(code, *args, **kwargs):
        if kwargs.get("cache") is not None:
            codec_inputs.append(code.detach().clone())
        return decode(code, *args, **kwargs)

    handles = [
        getattr(model.model.stt_model, name).register_forward_hook(capture_scores(rows))
        for name, rows in scores.items()
    ]
    model.infer_one_step = capture_frame
    try:
        with tempfile.TemporaryDirectory() as work:
            clip = Path(work) / "input.wav"
            with wave.open(str(speech_source / sample["path"]), "rb") as wav:
                if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
                    raise ValueError("the reference requires mono 16 kHz PCM16 input")
                wav.setpos(sample["first_frame"] * 1280)
                pcm = wav.readframes(sample["frames"] * 1280)
                if len(pcm) != sample["frames"] * 1280 * 2:
                    raise ValueError("the pinned audio excerpt is truncated")
                with wave.open(str(clip), "wb") as target:
                    target.setparams(wav.getparams())
                    target.writeframes(pcm)
            with (
                torch.inference_mode(),
                patch.object(ear_tts_model.RVQEARTTSModel, "generate_step", capture_refinement),
                patch.object(codec, "decode", capture_codec),
            ):
                result = model.inference_realtime_streaming(
                    str(clip), num_frames_per_chunk=1, system_prompt=args.system_prompt
                )
    finally:
        for handle in handles:
            handle.remove()
        model.infer_one_step = infer

    if len(codes) != sample["frames"] or any(
        len(rows) != sample["frames"] for rows in scores.values()
    ):
        raise ValueError("reference did not produce score rows and codes for all input frames")
    if len(draw_offsets) != sample["frames"] + 1 or not uniforms or len(uniforms) != len(gaussians):
        raise ValueError("reference did not capture paired speech draws for the streaming frames")
    if len(codec_inputs) != sample["frames"]:
        raise ValueError("reference did not capture the codes passed to the streaming codec")
    with torch.inference_mode():
        codec_input = torch.cat(codec_inputs, dim=1)
        flushed, _ = decode(codec_input, cache=ear_tts_vae_codec.CausalConv1dCache(), flush=True)
    if flushed.shape[-1] <= result["audio"].shape[-1]:
        raise ValueError("the reference codec flush returned no tail")
    with args.output.open("xb") as output:
        np.savez_compressed(
            output,
            **prefill,
            lm_head=np.stack(scores["lm_head"], axis=1),
            function_head=np.stack(scores["function_head"], axis=1),
            tokens_text=host(result["tokens_text"]),
            tokens_function=host(result["function_tokens"]),
            tokens_len=host(result["tokens_len"]),
            tokens_audio=np.stack(codes, axis=1),
            codec_input=host(codec_input),
            audio_with_flush=host(flushed.float()),
            mixture_uniforms=np.stack(uniforms),
            latent_gaussians=np.stack(gaussians),
            speech_draw_offsets=np.asarray(draw_offsets),
            input_pcm=np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768,
            audio=host(result["audio"].float()),
            runtime=json.dumps({
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(),
                "tf32": False,
                "character_encoder_attention": "eager",
                "speech_revision": revision,
                "checkpoint_revision": reference["checkpoint"]["revision"],
                "decoded_layout": args.decoded_layout,
                "base_revision": reference["base_assets"]["revision"],
                "system_prompt": args.system_prompt,
            }),
        )


if __name__ == "__main__":
    main()
