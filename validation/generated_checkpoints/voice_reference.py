"""NeMo VoiceChat component probes for compact and full publisher geometries."""

import json
from types import SimpleNamespace

import nemo_reference as nemo
import publisher_weights as bindings
import torch
from omegaconf import OmegaConf


def group(weights, prefix):
    return {k.removeprefix(prefix): v for k, v in weights.items() if k.startswith(prefix)}


def rows(*results):
    values = []
    for value in results:
        value = value.flatten()
        if not value.isfinite().all() or value.max() == value.min():
            raise ValueError("constant or nonfinite VoiceChat reference output")
        values.append(value.tolist())
    return values


def codec_model(weights, config, request):
    state = group(weights, "waveform." if request["compact"] else "tts_model.audio_codec.")
    model = nemo.ear().RVQVAEModel(OmegaConf.create(config))
    if request["input"] != "codec-encode":
        model.register_module("encoder", None)
    if request["compact"]:
        # The compact synthesis artifact contains only the codebook centroids.
        model.prvq.register_module("_variance_list", None)
    return nemo.bind(model, state)


def codec(weights, config, request):
    model = codec_model(weights, config, request)
    if request["input"] == "codec-encode":
        pcm = torch.tensor(request["pcm"])[None, None]
        latents = model.ae_encode(pcm)
        codes, _ = model.encode(pcm, torch.tensor([pcm.shape[-1]]))
        decoded, _ = model.decode(codes)
        return rows(latents, codes, decoded)
    codes = torch.tensor(request["codes"]).reshape(1, -1, config["num_quantizers"])
    if request["input"] == "codec-control":
        codes = nemo.ear().replace_control_speech_codes(
            codes, weights["tts_model._control_codes"], weights["tts_model.codec_silence_tokens"]
        )
        pcm, _ = model.decode(codes)
        return rows(codes, pcm)
    pcm, _ = model.decode(codes)
    return rows(pcm)


def reference(publisher, path, request):
    kind = request["input"]
    compact = request["compact"]
    config = json.loads((path / "config.json").read_text())
    perception = config["model"]["stt"]["model"]["perception"]
    rnnt = config["_rnnt_merge_info"]
    synthesizer = config["model"]["speech_generation"]["model"]
    audio = synthesizer["codec_config"]
    if compact:
        directory = {
            "speech": "perception",
            "rnnt": "perception",
            "speech-rnnt": "perception",
            "function": "function",
            "tts": "tts",
            "codec": "codec",
        }[kind]
        _, weights = publisher.safetensors(path / ("voicechat-" + directory))
        text = json.loads((path / "backbone.json").read_text())
        perception["encoder"].update(n_layers=1, d_model=16, n_heads=2, subsampling_conv_channels=8)
        perception["output_dim"] = text["hidden_size"]
        rnnt["decoder_config"].update(vocab_size=8)
        rnnt["decoder_config"]["prednet"].update(pred_hidden=16, pred_rnn_layers=2)
        rnnt["joint_config"].update(num_classes=8, vocabulary=rnnt["joint_config"]["vocabulary"][:8])
        rnnt["joint_config"]["jointnet"].update(encoder_hidden=16, pred_hidden=16, joint_hidden=16)
        audio.update(latent_size=8, base_hidden_size=8, channel_mult=[1, 1, 1], num_blocks=1)
        if kind == "function" and "quantization" in text:
            publisher.unpack_mlx(weights, text["quantization"], "nemotron_h")
    else:
        import voice_store

        text = json.loads((path / "text-backbone/config.json").read_text())
        store = voice_store.Store(path, config, publisher)
        if kind == "voicechat":
            return voice_store.backbone(publisher, text, store, request)
        weights = store.component(kind)
    if kind in {"frontend", "frontend-rnnt", "speech", "speech-rnnt"}:
        state = group(weights, "stt_model.perception.")
        if kind.startswith("frontend"):
            if compact or "features" in request:
                raise ValueError("the NeMo frontend requires PCM and retained coefficients")
            featurizer = "preprocessor.featurizer."
            mel = nemo.frontend(group(state, featurizer), perception["preprocessor"], request["pcm"])
            if kind == "frontend":
                if len(mel) != 9:
                    raise ValueError("wrong first frontend window")
                return rows(mel[:8])
            # Five streaming steps consume 33 rows. The final eight hops
            # supply lookahead to the centered STFT.
            if len(mel) != 41:
                raise ValueError("expected five 80 ms audio frames")
            mel = mel[:33][None]
        else:
            mel = torch.tensor(request["features"]).reshape(1, 33, 128)
        if kind == "speech":
            return rows(*nemo.speech(state, perception, mel))
        frames = nemo.streaming_encoder(group(state, "encoder."), perception, mel)
    if kind in {"rnnt", "frontend-rnnt", "speech-rnnt"}:
        if kind == "rnnt":
            frames = torch.tensor(request["frames"]).reshape(1, -1, perception["encoder"]["d_model"])
        elif frames.shape[1] != 5 or len(request["labels"]) != 4 or "frames" in request:
            raise ValueError("expected five encoder frames and four forced RNNT labels")
        scores = nemo.rnnt(
            group(weights, "stt_model.rnnt_decoder."),
            group(weights, "stt_model.rnnt_joint."),
            rnnt,
            frames,
            request["labels"],
            score_after_label=kind != "rnnt",
        )
        return rows(*scores)
    if kind == "function":
        # NeMo's DuplexSTTModel copies the Nemotron language head into a
        # separately trained projection. Load the independent parameter.
        from transformers import NemotronHConfig, NemotronHForCausalLM

        with torch.device("meta"):
            cfg = NemotronHConfig(**text)
            head = NemotronHForCausalLM._from_config(cfg, attn_implementation="eager").lm_head
        state = group(weights, "stt_model.function_head.")
        bindings.load(head, state, assign=True)
        hidden = torch.tensor(request["hidden"]).reshape(1, 2, -1)
        return rows(*head.eval().float()(hidden)[0])
    if kind in {"codec", "codec-control", "codec-encode"}:
        return codec(weights, audio, request)
    if kind == "tts":
        values, chosen = synthesis(weights, synthesizer, request, text, path, {} if compact else store.tables)
        if compact:
            _, waveform = publisher.safetensors(path / "voicechat-codec")
        else:
            waveform = store.component("codec")
        decoder = codec_model(waveform, audio, request)
        pcm, _ = decoder.decode(chosen.reshape(1, 1, audio["num_quantizers"]))
        return rows(*values, chosen, pcm)
    raise ValueError(kind)


class ForcedMixtures(torch.overrides.TorchFunctionMode):
    """Supply identical draws to the unmodified NeMo iterative sampling loop."""

    def __init__(self, request):
        self.mixtures = list(request["mixtures"])
        self.noise = list(request["noise"])

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.Tensor.argmax:
            assert args[1] == -1 and args[0].shape[:2] == (1, 1)
            return torch.tensor([[self.mixtures.pop(0)]])
        if func is torch.randn_like:
            return torch.tensor(self.noise.pop(0)).reshape_as(args[0])
        return func(*args, **(kwargs or {}))


def read_tokens(path):
    vocab = json.loads((path / "text-backbone/tokenizer.json").read_text())["model"]["vocab"]
    return sorted(vocab, key=vocab.get)


def synthesis(weights, settings, request, text, path, tables):
    size = text["vocab_size"]
    config = settings["tts_config"]
    if request["compact"]:
        geometry = dict(
            head_dim=8,
            hidden_size=16,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=1,
            intermediate_size=32,
            layer_types=["full_attention"],
            query_pre_attn_scalar=8,
        )
        config["backbone_config"].update(geometry)
        config["cas_config"]["backbone_config"]["encoder"].update(geometry)
        config["latent_size"] = 8
        config["mog_head_config"].update(low_rank=2, num_predictions=4, num_layers=1, intermediate_size=16)
        tokens = [chr(97 + i) if i < 26 else f"a{i}" for i in range(size)]
    else:
        tokens = read_tokens(path)
    vocab = {token: i for i, token in enumerate(tokens)}
    if len(tokens) != size or len(vocab) != size:
        raise ValueError("invalid VoiceChat vocabulary")
    # TTS uses the base-model tokens, before the live EOS override.
    eos = None if request["compact"] else tokens[text["eos_token_id"]]
    tokenizer = SimpleNamespace(
        vocab=vocab,
        vocab_size=len(tokens),
        ids_to_tokens=tokens.__getitem__,
        bos_token="<s>",
        eos_token=eos,
        get_vocab=lambda: vocab,
    )
    tokenizer.tokenizer = tokenizer
    for geom in [config["backbone_config"], config["cas_config"]["backbone_config"]]:
        geom["attn_implementation"] = "eager"
    from transformers.initialization import no_init_weights

    with no_init_weights():
        model = nemo.ear_tts().RVQEARTTSModel(OmegaConf.create(config), tokenizer)
    state = group(weights, "tts_model.tts_model.")
    model.set_rvq_embs(state["rvq_embs"])
    for key, value in model.named_buffers():
        if key.endswith((".special_flags", ".is_continuation", ".pad_tensor")):
            if request["compact"]:
                state[key] = value
            elif not torch.equal(value, state[key]):
                raise ValueError(f"saved TTS flags disagree with the tokenizer at {key}")
    if tables:
        # The split conversion persists the publisher's character sequences
        # without the extra padding entry. Account for all stored IDs.
        mapping = model.embed_subword.subword_id_to_char_ids
        offsets = [0]
        codes = []
        for index in range(size):
            codes.extend(mapping.get(index, ()))
            offsets.append(len(codes))
        for name, items in (("char_ids", codes), ("char_offsets", offsets)):
            if not torch.equal(tables["tts.subword." + name].flatten(), torch.tensor(items)):
                raise ValueError(f"inconsistent VoiceChat {name}")
    bindings.load(model, state, assign=True)
    model.float().eval()
    mask = torch.tensor(request["mask"])[None]
    codes = torch.tensor(request["codes"]).reshape(1, -1, 31)
    n = mask.shape[-1]
    kwargs = dict(code=codes[:, :n], audio_mask=mask, training=False, guidance_enabled=True, use_cache=True)
    projected = model(**kwargs)
    result = model(**kwargs, audio_prompt_latent=weights["tts_model.audio_prompt_latents.Aria"])
    values = [projected.hidden_states, result.hidden_states]
    for i, token in enumerate(request["text"]):
        ids = torch.tensor([[token]])
        used = torch.ones_like(ids, dtype=torch.bool)
        values.append(model.embed_subword(ids, used))
        result = model(
            code=codes[:, n + i : n + i + 1],
            subword_ids=ids,
            subword_mask=used,
            past_key_values=result.past_key_values,
            training=False,
            guidance_enabled=True,
            use_cache=True,
        )
        values.extend(result.hidden_states.unbind())
    model.mog_head.proj_logits.register_forward_hook(lambda m, args, x: values.append(x))
    with ForcedMixtures(request) as forced:
        chosen, _, _ = model.generate_step(
            result.hidden_states,
            num_iter=8,
            guidance_scale=settings["inference_guidance_scale"],
            top_p_or_k=settings["inference_top_p_or_k"],
            noise_scale=settings["inference_noise_scale"],
        )
    if forced.mixtures or forced.noise:
        raise ValueError("unconsumed NeMo mixture draws")
    return values, chosen
