"""SaltCheck web demo.  pip install gradio segmentation-models-pytorch ; python app.py

Needs segformer.pt and quality_head.pt (from the real Kaggle run) in ./outputs
"""
import json
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image

import saltcheck as sc

sc.QUICK, sc.SIZE, sc.MC_RUNS = False, 256, 20
OUT = Path("outputs")
CHECK_BELOW = 0.70  # predicted IoU under this is flagged; a demo choice, not a validated limit

model = sc.build_model("segformer", pretrained=False)
model.load_state_dict(torch.load(OUT / "segformer.pt", map_location=sc.DEVICE))
head = sc.QualityHead()
head.load_state_dict(torch.load(OUT / "quality_head.pt", map_location="cpu"))
head.eval()


def run(path):
    if path is None:
        raise gr.Error("Upload a seismic image first.")
    original = Image.open(path).convert("L")
    x = sc.load_image(path)[None]
    prob, doubt, stats, feats = sc.analyse(model, x)
    with torch.no_grad():
        score = float(head(torch.tensor(feats), torch.tensor(stats))[0])
    base = np.repeat(x[0][..., None], 3, axis=2)
    salt = base.copy()
    mask = prob[0] > 0.5
    salt[mask] = 0.5 * salt[mask] + 0.5 * np.array([1.0, 0.7, 0.0])
    heat = np.clip(doubt[0], 0, 1)[..., None]
    unsure = base * (1 - heat) + np.array([1.0, 0.1, 0.1]) * heat
    verdict = "Geologist should check" if score < CHECK_BELOW else "Lower priority"
    text = (f"## {verdict}\nPredicted accuracy (IoU): **{score:.2f}**  \n"
            f"Salt covers **{mask.mean():.0%}** of the image.\n\n"
            "This is an estimate and can be wrong.")
    show = lambda a: Image.fromarray((a * 255).astype(np.uint8)).resize((404, 404))
    return original.resize((404, 404)), show(salt), show(unsure), text


results_file = OUT / "results.json"
results = results_file.read_text() if results_file.exists() else "{}"

with gr.Blocks(title="SaltCheck") as demo:
    gr.Markdown("# SaltCheck\nFinds salt in seismic images and tells you which answers to double-check. "
                "**Research prototype, not for real drilling decisions.**")
    with gr.Tab("Home"):
        inp = gr.Image(type="filepath", label="Upload a seismic image")
        btn = gr.Button("Check for salt", variant="primary")
        with gr.Row():
            a, b, c = gr.Image(label="Original"), gr.Image(label="Salt found"), gr.Image(label="Where AI is unsure (red)")
        verdict_box = gr.Markdown()
        btn.click(run, inp, [a, b, c, verdict_box])
    with gr.Tab("About SaltCheck"):
        gr.Markdown("**Method:** SegFormer with its Transformer fine-tuned, Monte Carlo "
                    "dropout and flip checks for doubt, and a small added head that predicts accuracy.\n\n"
                    "**Data:** TGS Salt Identification Challenge (Kaggle).\n\n"
                    "**Limits:** one public dataset of small 2D images; expert review is simulated.")
        gr.JSON(json.loads(results), label="Measured results")
    with gr.Tab("About Us"):
        gr.Markdown("Add your team names and team number here.")

if __name__ == "__main__":
    demo.launch()
