"""
GPT-2 pretrained weights loader from OpenAI.

This module downloads and loads pretrained GPT-2 weights from OpenAI's
TensorFlow checkpoints and converts them to PyTorch format.
"""

import json
import os
import numpy as np
import requests
import torch
from tqdm import tqdm


def download_and_load_gpt2(model_size, models_dir):
    """
    Download and load GPT-2 pretrained weights.
    
    Downloads GPT-2 checkpoint files from OpenAI and loads parameters.
    
    Args:
        model_size (str): Model size ('124M', '355M', '774M', '1558M')
        models_dir (str): Directory to save/load models
    
    Returns:
        tuple: (settings, params)
            - settings (dict): Model hyperparameters
            - params (dict): Model weights as numpy arrays
    """
    try:
        import tensorflow as tf
    except ImportError:
        raise ImportError("TensorFlow is required. Install with: pip install tensorflow")

    allowed_sizes = ("124M", "355M", "774M", "1558M")
    if model_size not in allowed_sizes:
        raise ValueError(f"Model size not in {allowed_sizes}")

    model_dir = os.path.join(models_dir, model_size)
    base_url = "https://openaipublic.blob.core.windows.net/gpt-2/models"
    filenames = [
        "checkpoint", "encoder.json", "hparams.json",
        "model.ckpt.data-00000-of-00001", "model.ckpt.index",
        "model.ckpt.meta", "vocab.bpe"
    ]

    os.makedirs(model_dir, exist_ok=True)
    for filename in filenames:
        file_url = os.path.join(base_url, model_size, filename)
        file_path = os.path.join(model_dir, filename)
        download_file(file_url, file_path)

    tf_ckpt_path = tf.train.latest_checkpoint(model_dir)
    settings = json.load(open(os.path.join(model_dir, "hparams.json")))
    params = load_gpt2_params_from_tf_ckpt(tf_ckpt_path, settings)

    return settings, params


def download_file(url, destination):
    """
    Download file with progress bar.
    
    Args:
        url (str): URL to download from
        destination (str): Local path to save to
    """
    if os.path.exists(destination):
        file_size_local = os.path.getsize(destination)
        print(f"File exists: {destination}")
        return

    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    
    file_size = int(response.headers.get("Content-Length", 0))
    desc = os.path.basename(url)
    
    with tqdm(total=file_size, unit="iB", unit_scale=True, desc=desc) as pbar:
        with open(destination, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))


def load_gpt2_params_from_tf_ckpt(ckpt_path, settings):
    """
    Load GPT-2 parameters from TensorFlow checkpoint.
    
    Args:
        ckpt_path (str): Path to TensorFlow checkpoint
        settings (dict): Model settings from hparams.json
    
    Returns:
        dict: Parameters as numpy arrays
    """
    try:
        import tensorflow as tf
    except ImportError:
        raise ImportError("TensorFlow is required. Install with: pip install tensorflow")

    params = {"blocks": [{} for _ in range(settings["n_layer"])]}

    for name, _ in tf.train.list_variables(ckpt_path):
        variable_array = np.squeeze(tf.train.load_variable(ckpt_path, name))
        variable_name_parts = name.split("/")[1:]

        target_dict = params
        if variable_name_parts[0].startswith("h"):
            layer_number = int(variable_name_parts[0][1:])
            target_dict = params["blocks"][layer_number]

        for key in variable_name_parts[1:-1]:
            target_dict = target_dict.setdefault(key, {})

        last_key = variable_name_parts[-1]
        target_dict[last_key] = variable_array

    return params
