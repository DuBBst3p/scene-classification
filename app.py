"""Aplicație Streamlit:  streamlit run app.py"""
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image, ImageOps

from common import CLASSES, build_model, get_device, make_transforms

st.set_page_config(page_title="Natural Scene Classifier", page_icon="🏞️")
DEV = get_device()
MAX_PIXELS = 50_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


@st.cache_resource
def load_model(path: str):
    ck = torch.load(path, map_location="cpu")
    m = build_model(ck["model"], load_weights=False)
    m.load_state_dict(ck["state"])
    return m.eval().to(DEV), ck["model"], ck["size"]


def cam_layer(model, name):
    if name == "cnn":
        return model.backbone[0]
    if name == "resnet50":
        return model.backbone.layer4
    return None  # Grad-CAM simplu nu e definit pentru ViT


def grad_cam(model, layer, x, cls):
    acts, grads = [], []

    def fwd(_, __, out):
        acts.append(out)
        out.register_hook(lambda g: grads.append(g))

    h = layer.register_forward_hook(fwd)
    with torch.enable_grad():
        model.zero_grad()
        model(x)[0, cls].backward()
    h.remove()
    w = grads[0].mean((2, 3), keepdim=True)
    cam = F.relu((w * acts[0]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach().cpu().numpy()


st.title("🏞️ Natural Scene Classifier")
st.caption("Încarcă o fotografie și modelul spune ce tip de peisaj este: " + ", ".join(CLASSES) + ".")

ckpts = sorted(Path("checkpoints").glob("*.pt"))
if not ckpts:
    st.warning("Nu există checkpoint-uri. Rulează mai întâi `python train.py --model resnet50`.")
    st.stop()

path = st.sidebar.selectbox("Model", ckpts, format_func=lambda p: p.stem)
model, name, size = load_model(str(path))
show_cam = st.sidebar.checkbox("Arată Grad-CAM", value=True, disabled=cam_layer(model, name) is None)

files = st.file_uploader("Imagini", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True)
_, ev_tf = make_transforms(size)

for f in files or []:
    try:
        img = ImageOps.exif_transpose(Image.open(f)).convert("RGB")  # RGB + orientare corectă
    except Exception as e:
        st.error(f"{f.name}: imagine invalidă ({e})")
        continue
    x = ev_tf(img).unsqueeze(0).to(DEV)  # aceeași preprocesare ca la antrenare
    with torch.no_grad():
        probs = F.softmax(model(x), 1)[0].cpu()
    top = probs.topk(3)
    st.subheader(f"{CLASSES[top.indices[0]]}  ({top.values[0]:.1%})")
    c1, c2 = st.columns(2)
    c1.image(img, caption=f.name, use_container_width=True)
    if show_cam and cam_layer(model, name) is not None:
        cam = grad_cam(model, cam_layer(model, name), x, int(top.indices[0]))
        base = img.resize((size, size))
        heat = Image.fromarray((colormaps["jet"](cam)[..., :3] * 255).astype("uint8"))
        c2.image(Image.blend(base, heat, 0.45), caption="Grad-CAM", use_container_width=True)
    st.bar_chart(pd.DataFrame({"probabilitate": [float(probs[i]) for i in top.indices]},
                              index=[CLASSES[i] for i in top.indices]))
