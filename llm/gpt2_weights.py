"""
Download OpenAI's pretrained GPT-2 weights and copy them into my GPTModel.

OpenAI released GPT-2 as a TensorFlow checkpoint, so we read it with tensorflow
(only for loading) and then assign every array to the matching PyTorch parameter.
"""
import json
import os

import numpy as np
import requests
import torch
from tqdm import tqdm

BASE_CONFIG = {
    "vocab_size": 50257,
    "context_length": 1024,
    "drop_rate": 0.0,
    "qkv_bias": True,   # OpenAI's GPT-2 DOES use bias in Q, K, V
}

MODEL_CONFIGS = {
    "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}

FILENAMES = [
    "checkpoint", "encoder.json", "hparams.json",
    "model.ckpt.data-00000-of-00001", "model.ckpt.index",
    "model.ckpt.meta", "vocab.bpe",
]
BASE_URLS = [
    "https://openaipublic.blob.core.windows.net/gpt-2/models",
    "https://huggingface.co/rasbt/gpt2-tensorflow/resolve/main",   # mirror if OpenAI's link fails
]


def gpt2_config(choose_model="gpt2-small (124M)"):
    cfg = dict(BASE_CONFIG)
    cfg.update(MODEL_CONFIGS[choose_model])
    return cfg


def download_file(urls, destination):
    for i, url in enumerate(urls):
        try:
            with requests.get(url, stream=True, timeout=60) as response:
                response.raise_for_status()
                file_size = int(response.headers.get("content-length", 0))
                if os.path.exists(destination) and file_size and os.path.getsize(destination) == file_size:
                    print(f"File already exists and is up-to-date: {destination}")
                    return
                with open(destination, "wb") as f, tqdm(total=file_size, unit="iB", unit_scale=True,
                                                        desc=os.path.basename(destination)) as bar:
                    for chunk in response.iter_content(1024 * 1024):
                        f.write(chunk)
                        bar.update(len(chunk))
                return
        except requests.exceptions.RequestException:
            if i + 1 == len(urls):
                raise
            print(f"Download failed from {url}, trying mirror...")


def load_gpt2_params_from_tf_ckpt(ckpt_path, settings):
    import tensorflow as tf

    params = {"blocks": [{} for _ in range(settings["n_layer"])]}
    for name, _ in tf.train.list_variables(ckpt_path):
        variable_array = np.squeeze(tf.train.load_variable(ckpt_path, name))
        parts = name.split("/")[1:]                     # skip "model/"
        target = params
        if parts[0].startswith("h"):                    # h0, h1, ... = transformer block number
            target = params["blocks"][int(parts[0][1:])]
        for key in parts[1:-1]:
            target = target.setdefault(key, {})
        target[parts[-1]] = variable_array
    return params


def download_and_load_gpt2(model_size, models_dir):
    """model_size: '124M', '355M', '774M' or '1558M'. Returns (settings, params)."""
    import tensorflow as tf

    allowed = ("124M", "355M", "774M", "1558M")
    if model_size not in allowed:
        raise ValueError(f"Model size not in {allowed}")
    model_dir = os.path.join(models_dir, model_size)
    os.makedirs(model_dir, exist_ok=True)
    for filename in FILENAMES:
        urls = [f"{base}/{model_size}/{filename}" for base in BASE_URLS]
        download_file(urls, os.path.join(model_dir, filename))

    tf_ckpt_path = tf.train.latest_checkpoint(model_dir)
    with open(os.path.join(model_dir, "hparams.json"), encoding="utf-8") as f:
        settings = json.load(f)
    return settings, load_gpt2_params_from_tf_ckpt(tf_ckpt_path, settings)


def assign(left, right):
    if left.shape != right.shape:
        raise ValueError(f"Shape mismatch. Left: {left.shape}, Right: {right.shape}")
    return torch.nn.Parameter(torch.tensor(right))


def load_weights_into_gpt(gpt, params):
    """Map OpenAI names -> our names.  wte=tok_emb, wpe=pos_emb, c_attn=Q|K|V packed together,
    c_proj=out_proj, mlp.c_fc / mlp.c_proj = FeedForward, ln_1/ln_2 = norm1/norm2, g/b = scale/shift."""
    gpt.pos_emb.weight = assign(gpt.pos_emb.weight, params["wpe"])
    gpt.tok_emb.weight = assign(gpt.tok_emb.weight, params["wte"])

    for b in range(len(params["blocks"])):
        blk, p = gpt.trf_blocks[b], params["blocks"][b]

        q_w, k_w, v_w = np.split(p["attn"]["c_attn"]["w"], 3, axis=-1)
        blk.att.W_query.weight = assign(blk.att.W_query.weight, q_w.T)
        blk.att.W_key.weight = assign(blk.att.W_key.weight, k_w.T)
        blk.att.W_value.weight = assign(blk.att.W_value.weight, v_w.T)

        q_b, k_b, v_b = np.split(p["attn"]["c_attn"]["b"], 3, axis=-1)
        blk.att.W_query.bias = assign(blk.att.W_query.bias, q_b)
        blk.att.W_key.bias = assign(blk.att.W_key.bias, k_b)
        blk.att.W_value.bias = assign(blk.att.W_value.bias, v_b)

        blk.att.out_proj.weight = assign(blk.att.out_proj.weight, p["attn"]["c_proj"]["w"].T)
        blk.att.out_proj.bias = assign(blk.att.out_proj.bias, p["attn"]["c_proj"]["b"])

        blk.ff.layers[0].weight = assign(blk.ff.layers[0].weight, p["mlp"]["c_fc"]["w"].T)
        blk.ff.layers[0].bias = assign(blk.ff.layers[0].bias, p["mlp"]["c_fc"]["b"])
        blk.ff.layers[2].weight = assign(blk.ff.layers[2].weight, p["mlp"]["c_proj"]["w"].T)
        blk.ff.layers[2].bias = assign(blk.ff.layers[2].bias, p["mlp"]["c_proj"]["b"])

        blk.norm1.scale = assign(blk.norm1.scale, p["ln_1"]["g"])
        blk.norm1.shift = assign(blk.norm1.shift, p["ln_1"]["b"])
        blk.norm2.scale = assign(blk.norm2.scale, p["ln_2"]["g"])
        blk.norm2.shift = assign(blk.norm2.shift, p["ln_2"]["b"])

    gpt.final_norm.scale = assign(gpt.final_norm.scale, params["g"])
    gpt.final_norm.shift = assign(gpt.final_norm.shift, params["b"])
    gpt.out_head.weight = assign(gpt.out_head.weight, params["wte"])   # weight tying: output head reuses wte


def load_pretrained_gpt2(choose_model="gpt2-small (124M)", models_dir=None):
    """Convenience: build GPTModel with the right config and fill it with OpenAI weights."""
    from llm.model import GPTModel
    from llm.paths import MODELS_DIR

    cfg = gpt2_config(choose_model)
    model_size = choose_model.split(" ")[-1].strip("()")
    settings, params = download_and_load_gpt2(model_size, str(models_dir or MODELS_DIR / "gpt2"))
    model = GPTModel(cfg)
    load_weights_into_gpt(model, params)
    model.eval()
    return model, cfg
