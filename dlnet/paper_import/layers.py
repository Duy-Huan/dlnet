"""torch.nn layer -> card node mapping."""

from __future__ import annotations

from torch import nn

from .errors import ImportUnsupported

# ----------------------------------------------------------------------------- torch.nn layers

ACT_MODULES = {
    nn.ReLU: ("relu",), nn.ReLU6: ("relu6",), nn.SELU: ("selu",), nn.SiLU: ("silu",), nn.Mish: ("mish",),
    nn.Hardswish: ("hardswish",), nn.Hardsigmoid: ("hardsigmoid",), nn.Sigmoid: ("sigmoid",), nn.Tanh: ("tanh",),
    nn.Softsign: ("softsign",), nn.Tanhshrink: ("tanhshrink",), nn.LogSigmoid: ("logsigmoid",),
    nn.LeakyReLU: ("leaky_relu", "negative_slope"), nn.ELU: ("elu", "alpha"), nn.CELU: ("celu", "alpha"),
    nn.Hardtanh: ("hardtanh", "min_val", "max_val"), nn.Softplus: ("softplus", "beta", "threshold"),
    nn.Hardshrink: ("hardshrink", "lambd"), nn.Softshrink: ("softshrink", "lambd"),
    nn.Threshold: ("threshold", "threshold", "value"), nn.Softmax: ("softmax", "dim"),
    nn.LogSoftmax: ("log_softmax", "dim"), nn.GLU: ("glu", "dim"),
}  # fmt: skip
SKIP_MODULES = (
    nn.Identity,
    nn.Dropout,
    nn.Dropout1d,
    nn.Dropout2d,
    nn.Dropout3d,
    nn.AlphaDropout,
    nn.FeatureAlphaDropout,
)
TUPLE_MODULES = (
    nn.LSTM,
    nn.GRU,
    nn.RNN,
    nn.MultiheadAttention,
)  # return (output, state): only [0] is supported


LIB_LEAVES = (
    "ShiftedWindowAttention",
    "ShiftedWindowAttentionV2",
)  # torchvision classes ported to ops_lib


def _axes(v, n):
    """One value, or a list when the axes differ (what the card's ops take)."""
    v = tuple(v) if isinstance(v, tuple | list) else (v,) * n
    return v[0] if len(set(v)) == 1 else list(v)


def _module(m, name, x_shape):
    """(card op, args) of a torch.nn layer, or None when it does nothing at inference.
    x_shape: the input's shape with the batch axis."""
    n = len(x_shape) - 2  # spatial axes
    if isinstance(m, nn.Conv1d | nn.Conv2d | nn.Conv3d):
        k, d = tuple(m.kernel_size), tuple(m.dilation)
        p = m.padding
        if isinstance(p, str):
            if p == "valid":
                p = (0,) * len(k)
            elif all((di * (ki - 1)) % 2 == 0 for ki, di in zip(k, d, strict=True)):
                p = tuple(di * (ki - 1) // 2 for ki, di in zip(k, d, strict=True))
            else:
                raise ImportUnsupported(
                    f"{name}: padding='same' with an even kernel pads unevenly: write it with a pad node"
                )
        args = {"out": m.out_channels, "k": _axes(k, len(k)), "pad": _axes(p, len(k))}
        if set(m.stride) != {1}:
            args["s"] = _axes(m.stride, len(k))
        if m.groups != 1:
            args["groups"] = (
                "depthwise" if m.groups == m.in_channels == m.out_channels else m.groups
            )
        if set(d) != {1}:
            args["dilation"] = _axes(d, len(k))
        if m.bias is None:
            args["bias"] = False
        if m.padding_mode != "zeros":
            args["padding_mode"] = m.padding_mode
        return "conv", args
    if isinstance(m, nn.ConvTranspose1d | nn.ConvTranspose2d | nn.ConvTranspose3d):
        k = len(m.kernel_size)
        return "conv_t", {"out": m.out_channels, "k": _axes(m.kernel_size, k), "s": _axes(m.stride, k),
                          "pad": _axes(m.padding, k), "out_pad": _axes(m.output_padding, k), "groups": m.groups,
                          "dilation": _axes(m.dilation, k), "bias": m.bias is not None}  # fmt: skip
    if isinstance(m, nn.Linear):
        return "linear", {"out": m.out_features} if m.bias is not None else {
            "out": m.out_features,
            "bias": False,
        }
    if isinstance(m, nn.BatchNorm1d | nn.BatchNorm2d | nn.BatchNorm3d | nn.SyncBatchNorm):
        return "batch_norm", {
            "eps": m.eps,
            "momentum": m.momentum,
            "affine": m.affine,
            "track": m.track_running_stats,
        }
    if isinstance(m, nn.LayerNorm):
        return "layer_norm", {"axes": len(m.normalized_shape), "eps": m.eps, "affine": m.elementwise_affine,
                              "bias": m.bias is not None}  # fmt: skip
    if isinstance(m, nn.GroupNorm):
        return "group_norm", {"groups": m.num_groups, "eps": m.eps, "affine": m.affine}
    if isinstance(m, nn.InstanceNorm1d | nn.InstanceNorm2d | nn.InstanceNorm3d):
        return "instance_norm", {"eps": m.eps, "affine": m.affine, "track": m.track_running_stats}
    if isinstance(m, nn.RMSNorm):
        return "rms_norm", {
            "axes": len(m.normalized_shape),
            "eps": m.eps,
            "affine": m.elementwise_affine,
        }
    if isinstance(m, nn.LocalResponseNorm):
        return "local_response_norm", {"size": m.size, "alpha": m.alpha, "beta": m.beta, "k": m.k}
    if isinstance(m, nn.GELU):
        return "activation", {"fn": "gelu" if m.approximate == "none" else "gelu_tanh"}
    if type(m) in ACT_MODULES:
        fn, *keys = ACT_MODULES[type(m)]
        args = {"fn": fn}
        for key, slot in zip(keys, ("a", "b"), strict=False):
            v = getattr(m, key)
            if v is None:
                raise ImportUnsupported(
                    f"{name}: {type(m).__name__}({key}=None): give the axis explicitly"
                )
            args[slot] = v
        return "activation", args
    if isinstance(m, nn.PReLU):
        return "prelu", {"n": m.num_parameters, "init": float(m.init)}
    if isinstance(m, SKIP_MODULES) or type(m).__name__ in ("DropPath", "StochasticDepth"):
        return None
    if isinstance(m, nn.MaxPool1d | nn.MaxPool2d | nn.MaxPool3d):
        return "pooling", {"mode": "max", "k": _axes(m.kernel_size, n), "s": _axes(m.stride, n), "pad": _axes(m.padding, n),
                           "dilation": _axes(m.dilation, n), "ceil": bool(m.ceil_mode)}  # fmt: skip
    if isinstance(m, nn.AvgPool1d | nn.AvgPool2d | nn.AvgPool3d):
        args = {"mode": "avg", "k": _axes(m.kernel_size, n), "s": _axes(m.stride, n), "pad": _axes(m.padding, n),
                "ceil": bool(m.ceil_mode), "count_pad": bool(m.count_include_pad)}  # fmt: skip
        if getattr(m, "divisor_override", None):
            args["divisor"] = m.divisor_override
        return "pooling", args
    if isinstance(m, nn.LPPool1d | nn.LPPool2d | nn.LPPool3d):
        return "pooling", {"mode": "lp", "p": float(m.norm_type), "k": _axes(m.kernel_size, n),
                           "s": _axes(m.stride or m.kernel_size, n), "ceil": bool(m.ceil_mode)}  # fmt: skip
    if isinstance(m, nn.AdaptiveAvgPool1d | nn.AdaptiveAvgPool2d | nn.AdaptiveAvgPool3d | nn.AdaptiveMaxPool1d
                  | nn.AdaptiveMaxPool2d | nn.AdaptiveMaxPool3d):  # fmt: skip
        if getattr(m, "return_indices", False):
            raise ImportUnsupported(f"{name}: adaptive max pooling with return_indices")
        return "adaptive_pool", {"mode": "max" if "Max" in type(m).__name__ else "avg",
                                 "size": list(m.output_size) if isinstance(m.output_size, tuple) else m.output_size}  # fmt: skip
    if isinstance(m, nn.Flatten):
        return "flatten_axes", {"start": m.start_dim, "end": m.end_dim}
    if isinstance(m, nn.Unflatten):
        return "unflatten", {"axis": m.dim, "sizes": list(m.unflattened_size)}
    if isinstance(m, nn.Upsample):
        args = {"mode": m.mode, "align_corners": m.align_corners}
        if m.size is not None:
            args.update(size=list(m.size) if isinstance(m.size, tuple) else m.size, scale=None)
        else:
            args["scale"] = (
                list(m.scale_factor) if isinstance(m.scale_factor, tuple) else m.scale_factor
            )
        return "upsample", args
    if isinstance(m, nn.PixelShuffle):
        return "pixel_shuffle", {"r": m.upscale_factor}
    if isinstance(m, nn.PixelUnshuffle):
        return "pixel_shuffle", {"r": m.downscale_factor, "inverse": True}
    if isinstance(m, nn.ChannelShuffle):
        return "channel_shuffle", {"groups": m.groups}
    if isinstance(
        m,
        nn.ZeroPad1d
        | nn.ZeroPad2d
        | nn.ZeroPad3d
        | nn.ConstantPad1d
        | nn.ConstantPad2d
        | nn.ConstantPad3d,
    ):
        return "pad", {
            "pads": list(m.padding),
            "mode": "constant",
            "value": float(getattr(m, "value", 0.0)),
        }
    if isinstance(m, nn.ReflectionPad1d | nn.ReflectionPad2d | nn.ReflectionPad3d):
        return "pad", {"pads": list(m.padding), "mode": "reflect"}
    if isinstance(m, nn.ReplicationPad1d | nn.ReplicationPad2d | nn.ReplicationPad3d):
        return "pad", {"pads": list(m.padding), "mode": "replicate"}
    if isinstance(m, nn.CircularPad1d | nn.CircularPad2d | nn.CircularPad3d):
        return "pad", {"pads": list(m.padding), "mode": "circular"}
    if isinstance(m, nn.Embedding):
        if m.max_norm is not None:
            raise ImportUnsupported(
                f"{name}: Embedding(max_norm=...) renormalises its weights in forward"
            )
        return "embedding", {
            "num": m.num_embeddings,
            "dim": m.embedding_dim,
            "padding_idx": m.padding_idx,
        }
    if isinstance(m, nn.LSTM | nn.GRU | nn.RNN):
        args = {"cell": type(m).__name__.lower(), "hidden": m.hidden_size, "layers": m.num_layers, "bias": m.bias,
                "batch_first": m.batch_first, "bidirectional": m.bidirectional}  # fmt: skip
        if isinstance(m, nn.RNN):
            args["nonlinearity"] = m.nonlinearity
        if getattr(m, "proj_size", 0):
            args["proj"] = m.proj_size
        if m.dropout:
            pass  # dropout between layers: nothing at inference
        return "recurrent", args
    if isinstance(m, nn.Unfold | nn.Fold):

        def pair(q):
            return [int(t) for t in q] if isinstance(q, tuple | list) else int(q)

        args = {
            "k": pair(m.kernel_size),
            "dilation": pair(m.dilation),
            "pad": pair(m.padding),
            "s": pair(m.stride),
        }
        if isinstance(m, nn.Fold):
            return "col2im", {"size": pair(m.output_size), **args}
        return "im2col", args
    if type(m).__name__ in LIB_LEAVES and type(m).__module__.startswith("torchvision"):
        return "window_attention", {"heads": m.num_heads, "window": list(m.window_size), "shift": list(m.shift_size),
                                    "qkv_bias": m.qkv.bias is not None, "proj_bias": m.proj.bias is not None,
                                    "version": 2 if type(m).__name__.endswith("V2") else 1}  # fmt: skip
    raise ImportUnsupported(f"{name}: layer {type(m).__name__} has no card equivalent")
