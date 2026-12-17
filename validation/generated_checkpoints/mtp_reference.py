"""Embedded and sidecar predictions with Transformers' MtpModel and MtpCache."""

import publisher_weights as bindings
import torch
from transformers.cache_utils import DynamicCache, MtpCache
from transformers.modeling_layers import MtpModel


def qwen4_sidecar(p, path, source):
    import qwen4_reference

    reader, params = p.read_gguf(source)
    target_reader, _ = p.read_gguf(path)
    config = qwen4_reference.configuration(target_reader)
    layer = config["num_hidden_layers"]
    root = f"blk.{layer}.nextn."
    state = {}
    if "qwen4exp.nextn_shared_target_tensors" not in reader.fields:
        state["embed_tokens.weight"] = params.pop("token_embd.weight")
        state["shared_head.weight"] = params.pop("output.weight")
    base = "layers.0."
    state[base + "e_proj.weight"], state[base + "h_proj.weight"] = params.pop(root + "eh_proj.weight").chunk(
        2, 1
    )
    for name in ("enorm", "hnorm"):
        state[base + name + ".weight"] = params.pop(root + name + ".weight") - 1
    mixer = base + "hyper_connection_mixer."
    state[mixer + "hc_norm.weight"] = params.pop(root + "hc_head_norm.weight") - 1
    for axis in ("down", "up"):
        state[mixer + f"input_mix_weight_{axis}.weight"] = params.pop(root + f"hc_head_{axis}.weight")
    block = qwen4_reference.translate(reader, params, config, prediction=True)
    for key, tensor in block.items():
        state[base + "mtp_block." + key.removeprefix(f"model.layers.{layer}.")] = tensor
    return state


def inkling_prediction(p, source):
    prefix = "model.mtp.layers.0."
    state, body = {}, {}
    for key, tensor in source.items():
        if not key.startswith(prefix):
            continue
        key = key.removeprefix(prefix)
        if key.startswith("transformer_block."):
            body["model.llm.layers.0." + key.removeprefix("transformer_block.")] = tensor
        else:
            role = {
                "input_proj.weight": "eh_proj.weight",
                "embed_norm.weight": "enorm.weight",
                "hidden_norm.weight": "hnorm.weight",
            }[key]
            state["layers.0." + role] = tensor
    for key, tensor in p.inkling(body, {}).items():
        state[key.replace("model.layers.0.", "layers.0.mtp_block.")] = tensor
    return state


def parameters(p, path, source, family, config):
    if path.is_file():
        if family == "qwen4_exp":
            return qwen4_sidecar(p, path, source)
        import gguf_image

        _, params = gguf_image.qwen_text(*p.read_gguf(path), family, prediction=True)
        params = {name: v for name, v in params.items() if name.startswith("mtp.")}
    else:
        outer, raw = p.safetensors(source)
        if family == "inkling":
            mtp = outer["mtp_config"]
            config.mtp_local_layer_ids = mtp["local_layer_ids"]
            config.chain_hidden_post_norm = mtp["chain_hidden_post_norm"]
            return inkling_prediction(p, raw)
        text = outer.get("text_config", outer)
        quant = outer.get("quantization") or outer.get("quantization_config")
        prefix = (
            f"model.layers.{config.num_hidden_layers}."
            if family in {"deepseek_v3", "glm4_moe_lite"}
            else "mtp."
        )
        bank = {name: v for name, v in raw.items() if name.startswith(prefix)}
        params = p.convert_weights(bank, text, quant, prediction=True)
    state = {}
    for key, tensor in params.items():
        if family in {"deepseek_v3", "glm4_moe_lite"}:
            name = key.removeprefix(prefix)
            if name in ("eh_proj.weight", "enorm.weight", "hnorm.weight"):
                name = "layers.0." + name
            elif name == "shared_head.norm.weight":
                name = "layers.0.post_norm.weight"
            elif name == "shared_head.head.weight":
                name = "shared_head.weight"
            elif name != "embed_tokens.weight":
                name = "layers.0.mtp_block." + name
        elif key.startswith("mtp.layers.0."):
            name = "layers.0.mtp_block." + key.removeprefix("mtp.layers.0.")
        elif key.startswith("mtp.hyper_connection_mixer."):
            name = "layers.0." + key.removeprefix("mtp.")
        else:
            role = {
                "mtp.fc.weight": "eh_proj.weight",
                "mtp.fc_embedding.weight": "e_proj.weight",
                "mtp.fc_hidden.weight": "h_proj.weight",
                "mtp.norm.weight": "post_norm.weight",
                "mtp.pre_fc_norm_embedding.weight": "enorm.weight",
                "mtp.pre_fc_norm_hidden.weight": "hnorm.weight",
            }[key]
            name = "layers.0." + role
        if name in state:
            raise ValueError(f"duplicate MTP binding {name}")
        state[name] = tensor
    return state


def verified_prefixes(target, request, *, hyper_connections=False):
    """Advance the target and prediction caches by exactly the committed IDs.

    At each step the target sees the predecessor, and the MTP receives its
    output plus the next token. If verification accepts a draft and a bonus,
    the intermediate state is cached without claiming a proposal at that step.
    """
    prompt, continuation = request["prompt"], request["continuation"]
    positions = request["positions"]
    if (
        not positions
        or positions[0] != 1
        or positions != sorted(set(positions))
        or len(continuation) != positions[-1]
        or request["capacity"] != 1
    ):
        raise ValueError("invalid verified MTP positions")
    tokens = torch.tensor([prompt + continuation])
    cache = None
    start = 0
    for position in range(1, len(continuation) + 1):
        end = len(prompt) + position - 1
        context = target(
            input_ids=tokens[:, start:end],
            past_key_values=cache,
            use_cache=True,
            output_hidden_states=True,
            tie_last_hidden_states=not hyper_connections,
        )
        cache = getattr(context, "cache", None)
        if cache is None:
            cache = getattr(context, "past_key_values", None)
        if cache is None or cache.get_seq_length() != end:
            raise ValueError("publisher MTP target lost its cached prefix")
        yield start, tokens[:, start + 1 : end + 1], context.hidden_states[-1], position in positions
        start = end


def reference(p, path, source, family, request):
    target = p.load_model(path, family)
    config = target.config
    config.num_mtp_layers = 1
    if family in {"qwen3_5", "qwen3_next", "qwen4_exp"}:
        config.mtp_layer_types = ["indexed_attention" if family == "qwen4_exp" else "full_attention"]
    if family == "glm4_moe_lite":
        config.mtp_mlp_layer_types = ["sparse"]
    state = parameters(p, path, source, family, config)

    drafter = MtpModel(target, 1)
    # A physical prediction vocabulary is local to the predictor. Avoid
    # replacing the target parameters when loading a distinct embedding/head.
    if "embed_tokens.weight" in state:
        drafter.embed_tokens = bindings.embedding(state["embed_tokens.weight"].float())
    else:
        state["embed_tokens.weight"] = target.get_input_embeddings().weight
    if "shared_head.weight" in state:
        vocab, width = state["shared_head.weight"].shape
        drafter.shared_head = torch.nn.Linear(width, vocab, bias=False)
    else:
        state["shared_head.weight"] = target.lm_head.weight
    bindings.load(drafter, state)
    drafter.float().eval()
    # QSA compresses physical K/V slots. MtpCache also shifts the query
    # offset by the prediction depth, making a group complete one token
    # early and exposing the next key during batched prefill. The predictor
    # already receives its shifted rotary positions explicitly below.
    cache_type = DynamicCache if family == "qwen4_exp" else MtpCache
    cache = cache_type(config=drafter.config)
    cache.activate_past_recording(recurrent_states_to_keep=1)
    rows = []
    for start, ids, hidden, observed in verified_prefixes(
        target, request, hyper_connections=family == "qwen4_exp"
    ):
        _, scores, _ = drafter(
            input_ids=ids,
            last_hidden_states=hidden,
            position_ids=torch.arange(start + 1, start + ids.size(1) + 1)[None],
            attention_mask=torch.ones_like(ids),
            mtp_cache=cache,
            do_sample=False,
        )
        if cache.get_seq_length() != start + ids.size(1):
            raise ValueError("publisher predictor lost its cached prefix")
        if observed:
            rows.append(scores[0, 0].tolist())
    return rows
