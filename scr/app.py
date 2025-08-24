import os
import cv2
import numpy as np
import tkinter as tk
import tensorflow as tf
from PIL import Image, ImageTk
from tkinter import filedialog, messagebox
from tensorflow.keras.models import load_model
from directions import MODEL_PATH

IMG_SIZE   = (224, 224)

USE_IMAGENET_PREPROC = False
if USE_IMAGENET_PREPROC:
    from tensorflow.keras.applications.densenet import preprocess_input
else:
    preprocess_input = None


model = load_model(MODEL_PATH)

def preprocess_image_pil(pil_img):
    img = pil_img.resize(IMG_SIZE)
    x = np.array(img, dtype=np.float32)
    if preprocess_input is not None:
        x = preprocess_input(x)
    else:
        x = x / 255.0
    return np.expand_dims(x, axis=0)

def load_image(path):
    img = Image.open(path).convert("RGB")
    original = img.copy()
    x = preprocess_image_pil(img)
    return original, x

def predict_image(x):
    prob = model.predict(x, verbose=0).ravel()[0]
    return float(prob)


def occlusion_map(original_pil, model, preprocess_fn=None, img_size=(224,224),
                  patch=24, stride=8, baseline='blur', class_index=0, batch_size=64):
    img = original_pil.resize(img_size)
    arr = np.array(img).astype(np.float32)

    if preprocess_fn is not None:
        base_inp = preprocess_fn(arr.copy())
    else:
        base_inp = arr / 255.0
    base_prob = model.predict(base_inp[None, ...], verbose=0).ravel()
    base_prob = base_prob[class_index] if base_prob.size > 1 else base_prob[0]

    if baseline == 'gray':
        patch_value = np.full((patch, patch, 3), 128, dtype=np.float32)
    else:
        blurred = cv2.GaussianBlur(arr, (31, 31), 0).astype(np.float32)
        patch_value = blurred[0:patch, 0:patch, :]

    H, W, _ = arr.shape
    heat = np.zeros((H, W), dtype=np.float32)

    inputs = []
    positions = []
    for y in range(0, H - patch + 1, stride):
        for x in range(0, W - patch + 1, stride):
            tmp = arr.copy()
            tmp[y:y+patch, x:x+patch, :] = patch_value
            if preprocess_fn is not None:
                inpt = preprocess_fn(tmp.copy())
            else:
                inpt = tmp / 255.0
            inputs.append(inpt)
            positions.append((y, x))

            if len(inputs) >= batch_size:
                probs = model.predict(np.array(inputs), verbose=0)
                probs = probs[:, class_index] if probs.ndim > 1 else probs
                for (yy, xx), prob in zip(positions, probs):
                    drop = max(0.0, base_prob - prob)
                    heat[yy:yy+patch, xx:xx+patch] += drop
                inputs, positions = [], []

    if inputs:
        probs = model.predict(np.array(inputs), verbose=0)
        probs = probs[:, class_index] if probs.ndim > 1 else probs
        for (yy, xx), prob in zip(positions, probs):
            drop = max(0.0, base_prob - prob)
            heat[yy:yy+patch, xx:xx+patch] += drop

    heat -= heat.min()
    heat /= (heat.max() + 1e-8)
    return heat

def overlay_heatmap_cv(original_pil, heat, img_size=(224,224), alpha=0.6):
    base = original_pil.resize(img_size)
    base_cv = cv2.cvtColor(np.array(base), cv2.COLOR_RGB2BGR)
    heat_resized = cv2.resize(heat, img_size)
    heat_norm = cv2.normalize(heat_resized, None, 0, 255, cv2.NORM_MINMAX)
    heat_uint8 = np.uint8(heat_norm)
    heatmap = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)
    combo = cv2.addWeighted(base_cv, alpha, heatmap, 1 - alpha, 0)
    return Image.fromarray(cv2.cvtColor(combo, cv2.COLOR_BGR2RGB))


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Pneumonia Detector (Occlusion Map)")
        self.geometry("820x600")
        self.configure(bg="#111")

        # Panels
        self.image_panel = tk.Label(self, bg="#111")
        self.image_panel.place(x=20, y=20, width=360, height=360)

        self.heatmap_panel = tk.Label(self, bg="#111")
        self.heatmap_panel.place(x=420, y=20, width=360, height=360)

        # Info / Prediction
        self.info_label = tk.Label(
            self, text="Load a chest X-ray image",
            fg="#eaeaea", bg="#111", font=("Segoe UI", 12)
        )
        self.info_label.place(x=20, y=400)

        self.pred_label = tk.Label(
            self, text="",
            fg="#eaeaea", bg="#111", font=("Segoe UI", 12, "bold")
        )
        self.pred_label.place(x=20, y=430)

        # Buttons
        self.btn_load = tk.Button(
            self, text="Open Image", command=self.on_choose,
            font=("Segoe UI", 11), bg="#333", fg="#eaeaea"
        )
        self.btn_load.place(x=20, y=520, width=140, height=36)

        self.btn_occ = tk.Button(
            self, text="Show Occlusion Map", command=self.on_show_occ,
            font=("Segoe UI", 11), bg="#333", fg="#eaeaea", state="disabled"
        )
        self.btn_occ.place(x=180, y=520, width=180, height=36)

        # State
        self.current_original = None
        self.current_x = None
        self.current_prob = None
        self.current_heatmap = None

    def show_pil_on(self, pil_img, panel):
        img = pil_img.copy()
        img.thumbnail((360, 360))
        tkimg = ImageTk.PhotoImage(img)
        panel.configure(image=tkimg)
        panel.image = tkimg

    def on_choose(self):
        path = filedialog.askopenfilename(
            title="Choose X-ray image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp")]
        )
        if not path:
            return
        try:
            original, x = load_image(path)
            prob = predict_image(x)

            self.current_original = original
            self.current_x = x
            self.current_prob = float(prob)
            self.current_heatmap = None

            self.show_pil_on(original, self.image_panel)
            self.heatmap_panel.configure(image="")
            self.heatmap_panel.image = None

            self.pred_label.config(
                text=f"Probability of Pneumonia: {prob:.3f}"
            )
            self.btn_occ.config(state="normal")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def on_show_occ(self):
        if self.current_x is None:
            return
        heat = occlusion_map(
            self.current_original, model,
            preprocess_fn=preprocess_input if USE_IMAGENET_PREPROC else None,
            img_size=IMG_SIZE, patch=32, stride=16, baseline='blur', class_index=0
        )
        overlay = overlay_heatmap_cv(self.current_original, heat, img_size=IMG_SIZE)
        self.current_heatmap = overlay
        self.show_pil_on(overlay, self.heatmap_panel)

if __name__ == "__main__":
    app = App()
    app.mainloop()
