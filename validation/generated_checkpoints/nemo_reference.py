"""Offline loader for pinned NeMo evaluation modules.

Only the requested definitions are executed. Training, export, Hydra module
discovery, adapters, and instrumentation are absent during eager inference.
The neural modules, their forward methods, masks and state updates come from
the publisher files verified by publisher_sources.
"""

import contextlib
import dataclasses
import logging
import math
import random
import sys
from abc import ABC, abstractmethod
from collections import OrderedDict
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import publisher_sources
import publisher_weights as bindings
import torch
from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict
from torch import nn
from torch.nn import functional as F


class AccessMixin:
    @staticmethod
    def is_access_enabled(*args, **kwargs):
        return False


class AdapterModuleMixin:
    def is_adapter_available(self):
        return False


class Exportable:
    pass


class StreamingEncoder:
    pass


def typecheck(*args, **kwargs):
    return lambda fn: fn


typecheck.disable_checks = typecheck


def publisher_scope(**symbols):
    """Provide the imports and base classes used by the selected NeMo definitions."""
    return dict(
        __name__=__name__,
        ABC=ABC,
        abstractmethod=abstractmethod,
        OrderedDict=OrderedDict,
        logging=logging,
        math=math,
        random=random,
        np=np,
        torch=torch,
        nn=nn,
        F=F,
        DictConfig=DictConfig,
        ListConfig=ListConfig,
        OmegaConf=OmegaConf,
        open_dict=open_dict,
        AccessMixin=AccessMixin,
        AdapterModuleMixin=AdapterModuleMixin,
        Exportable=Exportable,
        StreamingEncoder=StreamingEncoder,
        typecheck=typecheck,
        **symbols,
    )


def definitions(scope, file, names):
    publisher_sources.definitions("nemo-" + file + ".py", names.split(), scope)


@lru_cache
def asr():
    scope = publisher_scope(
        NeuralModule=nn.Module,
        AttentionAdapterModuleMixin=AdapterModuleMixin,
        activation_registry={},
        avoid_float16_autocast_context=contextlib.nullcontext,
        LayerNorm=nn.LayerNorm,
        INF_VAL=10000.0,
        dataclass=dataclasses.dataclass,
    )
    definitions(scope, "asr_models_config", "CacheAwareStreamingConfig")
    definitions(scope, "regularization_utils", "compute_stochastic_depth_drop_probs")
    definitions(scope, "activations", "Swish")
    definitions(scope, "causal_convs", "CausalConv1D CausalConv2D")
    definitions(scope, "subsampling", "calc_length ConvSubsampling")
    definitions(
        scope,
        "multi_head_attention",
        "MultiHeadAttention RelPositionMultiHeadAttention PositionalEncoding RelPositionalEncoding",
    )
    definitions(scope, "conformer_modules", "ConformerLayer ConformerConvolution ConformerFeedForward")
    definitions(scope, "conformer_encoder", "ConformerEncoder")
    definitions(scope, "perception", "AudioPerceptionModule IdentityConnector")
    rnn = scope.copy()
    definitions(rnn, "rnn", "rnn LSTMDropout label_collate")
    scope["rnn"] = SimpleNamespace(**rnn)
    definitions(scope, "rnnt_abstract", "AbstractRNNTJoint AbstractRNNTDecoder")
    scope["rnnt_abstract"] = SimpleNamespace(**scope)
    definitions(scope, "rnnt", "RNNTDecoder RNNTJoint")
    return SimpleNamespace(**scope)


def bind(model, weights):
    model.float().eval()
    bindings.load(model, weights)
    for name, value in model.named_parameters():
        if value.device.type != "cpu" or value.dtype != torch.float32:
            raise ValueError(f"{name}: expected a CPU FP32 publisher parameter")
    return model


def conformer(config):
    encoder = config["encoder"].copy()
    encoder.pop("_target_")
    return asr().ConformerEncoder(**encoder)


def speech(weights, config, mel):
    lib = asr()
    # Wire NeMo's identity connector explicitly. Inputs are already the
    # publisher's frame-major feature windows, with no augmentation.
    model = lib.AudioPerceptionModule.__new__(lib.AudioPerceptionModule)
    nn.Module.__init__(model)
    model.encoder = conformer(config)
    model.modality_adapter = lib.IdentityConnector()
    model.modality_adapter_quantizer_levels = None
    model.spec_augmentation = None
    model.proj = nn.Linear(config["encoder"]["d_model"], config["output_dim"])
    bind(model, weights)
    projected, lengths, hidden = model(
        processed_signal=mel.mT, processed_signal_length=torch.tensor([mel.shape[1]]), return_encoder_emb=True
    )
    if lengths.item() != hidden.shape[1]:
        raise ValueError("unexpected padded Conformer output")
    return hidden, projected


def streaming_encoder(weights, config, mel):
    """Feed consecutive windows to NeMo with its own cached attention and convolution state."""
    encoder = bind(conformer(config), weights)
    cache = encoder.get_initial_cache_state()
    stream = encoder.streaming_cfg
    first, step = stream.chunk_size
    context = stream.pre_encode_cache_size[1]
    drop = stream.drop_extra_pre_encoded
    if first + 4 * step != mel.shape[1] or stream.shift_size != stream.chunk_size:
        raise ValueError(f"unexpected NeMo streaming schedule {stream}")
    outputs = []
    for end in range(first, mel.shape[1] + 1, step):
        # The first window has no overlap. Left-pad incomplete context
        # on subsequent windows before the causal subsampler.
        width = first if end == first else context + step
        window = mel[:, max(0, end - width) : end].mT
        window = torch.nn.functional.pad(window, (width - window.shape[-1], 0))
        stream.drop_extra_pre_encoded = 0 if end == first else drop
        hidden, length, *cache = encoder(
            audio_signal=window,
            length=torch.tensor([width]),
            cache_last_channel=cache[0],
            cache_last_time=cache[1],
            cache_last_channel_len=cache[2],
        )
        if length.item() != 1 or hidden.shape[-1] != 1:
            raise ValueError("expected one streaming Conformer output")
        outputs.append(hidden)
    return torch.cat(outputs, dim=-1).mT


def rnnt(decoder_weights, joint_weights, config, frames, labels, *, score_after_label=False):
    lib = asr()
    decoder = config["decoder_config"].copy()
    decoder.pop("_target_")
    joint = config["joint_config"].copy()
    joint.pop("_target_")
    # Read unnormalized logits on CPU before NeMo's optional log-softmax.
    joint.update(log_softmax=False, fuse_loss_wer=False)
    predictor = bind(lib.RNNTDecoder(**decoder), decoder_weights)
    projection = bind(lib.RNNTJoint(**joint), joint_weights)

    def predict(label, **kwargs):
        # macOS oneDNN cannot create the FP32 LSTM primitive. Limit native
        # ATen execution to the predictor, leaving joint scoring unchanged.
        backend = contextlib.nullcontext()
        if sys.platform == "darwin":
            backend = torch.backends.mkldnn.flags(
                enabled=False, deterministic=None, allow_tf32=None, fp32_precision=None
            )
        with backend:
            return predictor.predict(label, **kwargs)

    prediction, state = predict(None, add_sos=True, batch_size=1)
    rows = []
    for index, frame in enumerate(frames.unbind(dim=1)):
        rows.append(projection.joint(frame[:, None], prediction[:, -1:]).flatten())
        if index < len(labels):
            prediction, state = predict(torch.tensor([[labels[index]]]), state=state, add_sos=False)
            if score_after_label:
                # The next decision is blank, on the same acoustic frame.
                rows.append(projection.joint(frame[:, None], prediction[:, -1:]).flatten())
    return torch.stack(rows)


@lru_cache
def ear():
    scope = publisher_scope(contextmanager=contextlib.contextmanager, Tensor=torch.Tensor)
    definitions(scope, "duplex_ear_tts", "replace_control_speech_codes")
    definitions(
        scope,
        "ear_tts_vae_codec",
        "disable_tf32 zero_module sequence_mask spectrogram spec_to_wav CausalConv1dCache "
        "LayerNormNd ConvNeXt1d PreTrainedEMAVariance PreTrainedProbabilisticVQ Wav2Latent Latent2Wav RVQVAEModel",
    )
    return SimpleNamespace(**scope)


@lru_cache
def ear_tts():
    import transformers

    scope = publisher_scope(
        transformers=transformers,
        AutoConfig=transformers.AutoConfig,
        AutoModel=transformers.AutoModel,
        AutoModelForTextEncoding=transformers.AutoModelForTextEncoding,
        TopKLogitsWarper=transformers.TopKLogitsWarper,
        TopPLogitsWarper=transformers.TopPLogitsWarper,
        dataclass=dataclasses.dataclass,
        fields=dataclasses.fields,
        Tensor=torch.Tensor,
        contextmanager=contextlib.contextmanager,
    )
    definitions(scope, "precision", "fp32_precision")
    # NeMo declares its CPU fallback inside an except block.
    publisher_sources.definitions("nemo-ear_tts_model.py", ["batch_matmul_pytorch"], scope, nested=True)
    scope["batch_matmul"] = scope["batch_matmul_pytorch"]
    definitions(
        scope,
        "ear_tts_model",
        "RMSNorm MLP MLPLayer gumbel_like sequence_mask get_masking_rate "
        "RVQEARTTSOutput find_and_delete_module build_vocabs depthsum_encoding_step MoGHead "
        "SubwordFlagEmbedding BOSEOSEmbedding CharAwareSubwordEncoder GatedProjectedSumRMSNorm RVQEARTTSModel",
    )
    return SimpleNamespace(**scope)


def frontend(weights, config, pcm):
    # The checkpoint supplies the filterbank and window. Supply them to
    # NeMo's constructor instead of regenerating the filterbank with librosa.
    scope = publisher_scope(
        CONSTANT=1e-5,
        librosa=SimpleNamespace(filters=SimpleNamespace(mel=lambda **k: weights["fb"][0].numpy())),
    )
    definitions(scope, "features", "FilterbankFeatures normalize_batch")
    cfg = config.copy()
    cfg.pop("_target_")
    cfg["nfilt"] = cfg.pop("features")
    cfg["n_window_size"] = round(cfg.pop("window_size") * cfg["sample_rate"])
    cfg["n_window_stride"] = round(cfg.pop("window_stride") * cfg["sample_rate"])
    model = bind(scope["FilterbankFeatures"](**cfg), weights)
    features, lengths = model(torch.tensor([pcm]), torch.tensor([len(pcm)]))
    # Centered STFT includes the frame exactly at the right boundary.
    frames = len(pcm) // cfg["n_window_stride"] + 1
    if lengths.item() != frames or features.shape[2] < frames:
        raise ValueError(f"wrong mel frontend length {lengths}")
    return features[0, :, :frames].mT
