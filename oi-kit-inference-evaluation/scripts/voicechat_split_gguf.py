"""Published split VoiceChat tensor names and NeMo storage equivalents."""

PERCEPTION = {
    "a.mel_filters": "preprocessor.featurizer.fb",
    "a.window": "preprocessor.featurizer.window",
    "a.pre_encode.out.weight": "encoder.pre_encode.out.weight",
    "a.pre_encode.out.bias": "encoder.pre_encode.out.bias",
    "mm.a.proj.weight": "proj.weight",
    "mm.a.proj.bias": "proj.bias",
}
CONFORMER = {
    "attn_q.weight": "self_attn.linear_q.weight",
    "attn_k.weight": "self_attn.linear_k.weight",
    "attn_v.weight": "self_attn.linear_v.weight",
    "attn_out.weight": "self_attn.linear_out.weight",
    "linear_pos.weight": "self_attn.linear_pos.weight",
    "pos_bias_u": "self_attn.pos_bias_u",
    "pos_bias_v": "self_attn.pos_bias_v",
    "ffn_up.weight": "feed_forward1.linear1.weight",
    "ffn_down.weight": "feed_forward1.linear2.weight",
    "ffn_up_1.weight": "feed_forward2.linear1.weight",
    "ffn_down_1.weight": "feed_forward2.linear2.weight",
    "conv_pw1.weight": "conv.pointwise_conv1.weight",
    "conv_pw2.weight": "conv.pointwise_conv2.weight",
    "conv_dw.weight": "conv.depthwise_conv.weight",
}
CONFORMER_NORMS = {
    "ffn_norm": "norm_feed_forward1",
    "ln1": "norm_self_att",
    "norm_conv": "norm_conv",
    "conv_norm": "conv.batch_norm",
    "ffn_norm_1": "norm_feed_forward2",
    "ln2": "norm_out",
}
BACKBONE = {
    "token_embd.weight": "embed_tokens.weight",
    "output.weight": "lm_head.weight",
    "output_norm.weight": "llm.norm_f.weight",
}
BACKBONE_LAYER = {
    "attn_norm.weight": "norm.weight",
    "ssm_in.weight": "mixer.in_proj.weight",
    "ssm_out.weight": "mixer.out_proj.weight",
    "ssm_conv1d.weight": "mixer.conv1d.weight",
    "ssm_conv1d.bias": "mixer.conv1d.bias",
    "ssm_a": "mixer.A_log",
    "ssm_d": "mixer.D",
    "ssm_dt.bias": "mixer.dt_bias",
    "ssm_norm.weight": "mixer.norm.weight",
    "attn_q.weight": "mixer.q_proj.weight",
    "attn_k.weight": "mixer.k_proj.weight",
    "attn_v.weight": "mixer.v_proj.weight",
    "attn_output.weight": "mixer.o_proj.weight",
    "ffn_up.weight": "mixer.up_proj.weight",
    "ffn_down.weight": "mixer.down_proj.weight",
}
TTS = {
    "codec.silence_tokens": "codec_silence_tokens",
    "tts.control_codes": "_control_codes",
    "tts.audio_prompt_latents": "audio_prompt_latents.Aria",
    "tts.audio_prompt_proj.weight": "tts_model.audio_prompt_projection_W",
    "tts.bos_emb": "tts_model.bos_emb",
    "tts.null_emb": "tts_model.null_emb",
    "tts.embed_code.weight": "tts_model.embed_code.weight",
    "tts.subword.embed_tokens.weight": "tts_model.embed_subword.embed_tokens.weight",
    "tts.subword.proj.weight": "tts_model.embed_subword.proj_embedding.weight",
    "tts.subword.cont_emb.weight": "tts_model.embed_subword.subword_flag_emb.cont_emb.weight",
    "tts.subword.is_continuation": "tts_model.embed_subword.subword_flag_emb.is_continuation",
    "tts.subword.special_emb.weight": "tts_model.embed_subword.bos_eos_emb.special_emb.weight",
    "tts.subword.special_flags": "tts_model.embed_subword.bos_eos_emb.special_flags",
    "tts.fusion.norm.weight": "tts_model.gated_fusion_audio_text.final_norm.weight",
    "tts.mog.low_mat": "tts_model.mog_head.low_mat",
    "tts.mog.norm.weight": "tts_model.mog_head.mlp_stack.3.weight",
    "codec.rvq_embs": "tts_model.rvq_embs",
    "codec.dec.head.weight": "audio_codec.decoder.layers.12.weight",
}
TRANSFORMER_LAYER = {
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
}
TTS_NORMS = {
    "ffn_norm.weight": "pre_feedforward_layernorm.weight",
    "post_ffw_norm.weight": "post_feedforward_layernorm.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
}
SUBWORD_TABLES = frozenset({"tts.subword.char_ids", "tts.subword.char_offsets"})


def perception(name):
    if name.startswith("a.blk."):
        _, _, layer, parameter = name.split(".", 3)
        if parameter in CONFORMER:
            parameter = CONFORMER[parameter]
        else:
            norm, suffix = parameter.split(".")
            parameter = f"{CONFORMER_NORMS[norm]}.{suffix}"
        return f"stt_model.perception.encoder.layers.{layer}.{parameter}", None
    if name.startswith("a.conv1d."):
        parameter = "encoder.pre_encode.conv." + name.removeprefix("a.conv1d.")
    else:
        parameter = PERCEPTION[name]
    return "stt_model.perception." + parameter, None


def backbone(name):
    if name.startswith("blk."):
        _, layer, parameter = name.split(".", 2)
        return (
            f"stt_model.llm.layers.{layer}.{BACKBONE_LAYER[parameter]}",
            "log-negative" if parameter == "ssm_a" else None,
        )
    return "stt_model." + BACKBONE[name], None


def transformer(name, character):
    root = "tts_model.tts_model."
    stack = "embed_subword.backbone.encoder" if character else "backbone"
    if name == "output_norm.weight":
        return f"{root}{stack}.norm.weight", "unit-offset"
    _, layer, parameter = name.split(".", 2)
    if parameter in TRANSFORMER_LAYER:
        return f"{root}{stack}.layers.{layer}.{TRANSFORMER_LAYER[parameter]}", None
    norm = {
        **TTS_NORMS,
        "attn_norm.weight": (
            "pre_self_attn_layernorm.weight" if character else "input_layernorm.weight"
        ),
        "post_attention_norm.weight": (
            "post_self_attn_layernorm.weight" if character else "post_attention_layernorm.weight"
        ),
    }[parameter]
    return f"{root}{stack}.layers.{layer}.{norm}", "unit-offset"


def tts(name):
    if name.startswith(("blk.", "output_norm.")):
        return transformer(name, character=False)
    if name.startswith(("tts.subword.blk.", "tts.subword.output_norm.")):
        return transformer(name.removeprefix("tts.subword."), character=True)
    if name in TTS:
        parameter = TTS[name]
        offset = name in {"tts.fusion.norm.weight", "tts.mog.norm.weight"}
        return "tts_model." + parameter, "unit-offset" if offset else None
    if name.startswith("tts.fusion."):
        return "tts_model.tts_model.gated_fusion_audio_text." + name.removeprefix("tts.fusion."), None
    if name.startswith("tts.mog.blk."):
        _, _, _, layer, parameter = name.split(".", 4)
        prefix = f"tts_model.tts_model.mog_head.mlp_stack.{layer}."
        if parameter.startswith(("pre_norm.", "post_norm.")):
            return prefix + parameter, "unit-offset"
        return prefix + TRANSFORMER_LAYER[parameter], None
    if name.startswith("tts.mog."):
        return "tts_model.tts_model.mog_head.proj_" + name.removeprefix("tts.mog."), None
    if name.startswith("codec.rvq."):
        _, _, book, parameter = name.split(".")
        root = "tts_model.audio_codec.prvq."
        if parameter == "variance":
            return f"{root}_variance_list.{book}.variance", None
        if parameter == "mus":
            return f"{root}mus_list.{book}", None
        raise KeyError(name)
    if name.startswith("codec.dec.up."):
        return "tts_model.audio_codec.decoder.layers." + name.removeprefix("codec.dec.up."), None
    _, _, block_tag, block, parameter, suffix = name.split(".")
    if block_tag != "blk":
        raise KeyError(name)
    block = int(block)
    layer = 1 + block + block // 3
    part = {"dwconv": "dwconv", "pw1": "pwconv1", "pw2": "pwconv2", "norm": "norm"}[parameter]
    return f"tts_model.audio_codec.decoder.layers.{layer}.{part}.{suffix}", None


def function_head(name):
    if name != "function_head.weight":
        raise KeyError(name)
    return "stt_model.function_head.weight", None


def from_dense_companion(name):
    return name.startswith((
        "stt_model.rnnt_decoder.",
        "stt_model.rnnt_joint.",
        "tts_model.audio_codec.encoder.",
    )) or name.endswith(".pad_tensor")
