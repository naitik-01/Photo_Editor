
import os
import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
import torch
from PIL import Image, ImageTk, ImageFilter

from diffusers import StableDiffusionInpaintPipeline, DDIMScheduler
from diffusers import UNet2DConditionModel
from insightface.app import FaceAnalysis

try:
    from rembg import remove, new_session
except Exception:
    remove = None
    new_session = None


# ============================================================
# CONFIG
# ============================================================

BASE_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"

# Only the inpainting UNet is taken from this repo. The rest of
# the components are reused from the already-downloaded SD1.5.
INPAINT_REPO = "stable-diffusion-v1-5/stable-diffusion-inpainting"

FACEID_REPO = "h94/IP-Adapter-FaceID"
FACEID_MODEL = "ip-adapter-faceid_sd15.bin"

SIZE = 512
STEPS = 18

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32


# ============================================================
# AI ENGINE
# ============================================================

class AIEngine:
    def __init__(self):
        self.pipe = None
        self.face_app = None
        self.rembg_session = None
        self.loaded = False

    def load_face_analyzer(self):
        if self.face_app is not None:
            return

        print("Loading InsightFace...")

        self.face_app = FaceAnalysis(
            name="buffalo_l",
            providers=["CPUExecutionProvider"],
        )
        self.face_app.prepare(
            ctx_id=-1,
            det_size=(640, 640),
        )

    def load_foreground(self):
        if self.rembg_session is not None:
            return

        if new_session is None:
            raise RuntimeError(
                "rembg is not installed. Run:\n"
                "python -m pip install rembg"
            )

        print("Loading foreground segmentation...")
        self.rembg_session = new_session("u2netp")

    def load_model(self):
        if self.loaded:
            return

        print("\n======================================")
        print("Loading INPAINTING AI")
        print("Device:", DEVICE)
        print("======================================")

        # Load the already cached SD1.5 components.
        base = StableDiffusionInpaintPipeline.from_pretrained(
            BASE_MODEL,
            torch_dtype=DTYPE,
            safety_checker=None,
            requires_safety_checker=False,
            low_cpu_mem_usage=True,
        )

        # Replace the normal SD1.5 UNet with the inpainting UNet.
        # This avoids downloading the duplicate VAE/text encoder.
        print("Loading SD1.5 inpainting UNet...")
        inpaint_unet = UNet2DConditionModel.from_pretrained(
            INPAINT_REPO,
            subfolder="unet",
            torch_dtype=DTYPE,
            low_cpu_mem_usage=True,
        )

        base.unet = inpaint_unet

        base.scheduler = DDIMScheduler.from_config(
            base.scheduler.config
        )

        self.pipe = base

        if DEVICE == "cuda":
            print("Enabling CPU offload...")
            self.pipe.enable_model_cpu_offload()

            try:
                self.pipe.enable_vae_slicing()
            except Exception:
                pass
        else:
            self.pipe = self.pipe.to("cpu")

        # FaceID works with the inpaint pipeline too because the
        # current Diffusers inpaint pipeline exposes IP-Adapter.
        print("Loading FaceID adapter...")
        self.pipe.load_ip_adapter(
            FACEID_REPO,
            subfolder=None,
            weight_name=FACEID_MODEL,
            image_encoder_folder=None,
            low_cpu_mem_usage=True,
        )
        self.pipe.set_ip_adapter_scale(0.80)

        self.load_face_analyzer()
        self.load_foreground()

        self.loaded = True

        print("======================================")
        print("INPAINTING SYSTEM READY")
        print("======================================\n")

    # --------------------------------------------------------
    # IMAGE HELPERS
    # --------------------------------------------------------

    @staticmethod
    def fit_square(image):
        image = image.convert("RGB")
        image.thumbnail((SIZE, SIZE), Image.Resampling.LANCZOS)

        canvas = Image.new("RGB", (SIZE, SIZE), (0, 0, 0))
        x = (SIZE - image.width) // 2
        y = (SIZE - image.height) // 2
        canvas.paste(image, (x, y))
        return canvas

    @staticmethod
    def soften_mask(mask, blur=5):
        mask = mask.convert("L")
        if blur:
            mask = mask.filter(ImageFilter.GaussianBlur(blur))
        return mask

    @staticmethod
    def pil_mask_from_np(arr):
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, "L")

    def detect_face(self, image):
        self.load_face_analyzer()

        bgr = cv2.cvtColor(
            np.asarray(image.convert("RGB")),
            cv2.COLOR_RGB2BGR,
        )

        faces = self.face_app.get(bgr)

        if not faces:
            return None

        faces = sorted(
            faces,
            key=lambda f:
                (f.bbox[2] - f.bbox[0])
                * (f.bbox[3] - f.bbox[1]),
            reverse=True,
        )

        return faces[0]

    def face_embedding(self, face):
        if face is None or face.normed_embedding is None:
            return None

        emb = torch.from_numpy(
            face.normed_embedding
        ).float()

        # Diffusers IP-Adapter FaceID expects the negative and
        # positive embeddings concatenated for CFG.
        # Shape: [2, 1, 1, 512]
        emb = emb.unsqueeze(0)          # [1,512]
        emb = torch.stack([emb], 0)    # [1,1,512]
        emb = emb.unsqueeze(0)         # [1,1,1,512]

        negative = torch.zeros_like(emb)

        embeds = torch.cat(
            [negative, emb],
            dim=0,
        )

        if DEVICE == "cuda":
            embeds = embeds.to(
                device="cuda",
                dtype=torch.float16,
            )
        else:
            embeds = embeds.float()

        return embeds

    # --------------------------------------------------------
    # FOREGROUND MASK
    # --------------------------------------------------------

    def foreground_mask(self, image):
        self.load_foreground()

        rgba = image.convert("RGBA")
        result = remove(
            rgba,
            session=self.rembg_session,
            alpha_matting=False,
        )

        alpha = np.asarray(result.getchannel("A"))
        alpha = cv2.GaussianBlur(alpha, (5, 5), 0)

        return self.pil_mask_from_np(alpha)

    # --------------------------------------------------------
    # MASK BUILDERS
    # --------------------------------------------------------

    def build_mask(self, image, feature):
        """
        White = edit
        Black = preserve
        """

        w, h = image.size
        mask = np.zeros((h, w), dtype=np.uint8)

        face = self.detect_face(image)

        # Hair ------------------------------------------------
        if feature == "Long Hair" or feature == "Short Hair" \
                or feature == "Wavy Hair" or feature == "Curly Hair" \
                or feature == "Straight Hair":

            if face is None:
                # Fallback: top-middle region
                cv2.ellipse(
                    mask,
                    (w // 2, int(h * 0.25)),
                    (int(w * 0.30), int(h * 0.22)),
                    0, 0, 360, 255, -1,
                )
            else:
                x1, y1, x2, y2 = face.bbox.astype(int)
                fw = x2 - x1
                fh = y2 - y1

                # Cover hair above and slightly around the head.
                hx1 = max(0, int(x1 - 0.45 * fw))
                hx2 = min(w, int(x2 + 0.45 * fw))
                hy1 = max(0, int(y1 - 0.90 * fh))
                hy2 = min(h, int(y1 + 0.25 * fh))

                cv2.ellipse(
                    mask,
                    ((hx1 + hx2) // 2, (hy1 + hy2) // 2),
                    ((hx2 - hx1) // 2, (hy2 - hy1) // 2),
                    0, 0, 360, 255, -1,
                )

        # Glasses --------------------------------------------
        elif feature in ("No Glasses", "Glasses", "Sunglasses"):
            if face is None:
                cv2.rectangle(
                    mask,
                    (int(w * .25), int(h * .25)),
                    (int(w * .75), int(h * .48)),
                    255, -1,
                )
            else:
                x1, y1, x2, y2 = face.bbox.astype(int)
                fh = y2 - y1
                ey = int(y1 + .43 * fh)

                cv2.ellipse(
                    mask,
                    ((x1 + x2) // 2, ey),
                    (int((x2 - x1) * .52), int(fh * .16)),
                    0, 0, 360, 255, -1,
                )

        # Beard ------------------------------------------------
        elif feature in ("No Beard", "Light Beard", "Full Beard"):
            if face is not None:
                x1, y1, x2, y2 = face.bbox.astype(int)
                fh = y2 - y1
                cv2.ellipse(
                    mask,
                    ((x1 + x2) // 2, int(y1 + .72 * fh)),
                    (int((x2 - x1) * .48), int(fh * .27)),
                    0, 0, 360, 255, -1,
                )
            else:
                cv2.ellipse(
                    mask,
                    (w // 2, int(h * .55)),
                    (int(w * .25), int(h * .18)),
                    0, 0, 360, 255, -1,
                )

        # Makeup / age / face variation -----------------------
        elif feature in (
            "Natural Makeup",
            "Party Makeup",
            "Heavy Makeup",
            "Younger",
            "Slightly Younger",
            "Slightly Older",
            "Older",
            "Face Change",
        ):
            if face is not None:
                x1, y1, x2, y2 = face.bbox.astype(int)
                pad_x = int((x2 - x1) * .10)
                pad_y = int((y2 - y1) * .10)

                cv2.ellipse(
                    mask,
                    ((x1 + x2) // 2, (y1 + y2) // 2),
                    (
                        int((x2 - x1) * .56) + pad_x,
                        int((y2 - y1) * .57) + pad_y,
                    ),
                    0, 0, 360, 255, -1,
                )
            else:
                cv2.ellipse(
                    mask,
                    (w // 2, int(h * .40)),
                    (int(w * .22), int(h * .24)),
                    0, 0, 360, 255, -1,
                )

        # Dress ------------------------------------------------
        elif feature in (
            "Formal Suit",
            "Casual Clothes",
            "Traditional Dress",
            "Party Dress",
        ):
            fg = np.asarray(
                self.foreground_mask(image)
            )

            # Lower part of the foreground. This avoids masking
            # the face and most of the hair.
            lower = np.zeros((h, w), dtype=np.uint8)
            start_y = int(h * .45)
            lower[start_y:, :] = 255

            mask = cv2.bitwise_and(
                fg.astype(np.uint8),
                lower,
            )

            # Fallback if foreground is too small.
            if np.count_nonzero(mask) < 0.03 * w * h:
                cv2.rectangle(
                    mask,
                    (int(w * .20), start_y),
                    (int(w * .80), h),
                    255, -1,
                )

        # Background ------------------------------------------
        elif feature in (
            "Garden",
            "Beach",
            "Office",
            "Studio",
            "Mountain",
        ):
            fg = np.asarray(
                self.foreground_mask(image)
            )

            # Edit everything except the detected foreground.
            mask = 255 - fg.astype(np.uint8)

        else:
            raise ValueError(
                f"Unsupported feature: {feature}"
            )

        # Small dilation + blur gives natural boundaries.
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=1)

        return self.soften_mask(
            self.pil_mask_from_np(mask),
            blur=4,
        )

    # --------------------------------------------------------
    # PROMPT
    # --------------------------------------------------------

    @staticmethod
    def feature_prompt(feature):
        prompts = {
            "Long Hair":
                "same person with naturally long realistic hair, "
                "photographic hair strands",

            "Short Hair":
                "same person with naturally short realistic hair",

            "Wavy Hair":
                "same person with natural wavy hair",

            "Curly Hair":
                "same person with natural curly hair",

            "Straight Hair":
                "same person with natural straight hair",

            "No Glasses":
                "same person without glasses, natural eyes",

            "Glasses":
                "same person wearing realistic prescription glasses",

            "Sunglasses":
                "same person wearing realistic sunglasses",

            "No Beard":
                "same person clean shaven, natural skin",

            "Light Beard":
                "same person with realistic light beard stubble",

            "Full Beard":
                "same person with a realistic full beard",

            "Natural Makeup":
                "same person with subtle natural makeup",

            "Party Makeup":
                "same person with realistic party makeup",

            "Heavy Makeup":
                "same person with realistic professional makeup",

            "Formal Suit":
                "same person wearing a realistic formal suit",

            "Casual Clothes":
                "same person wearing realistic casual clothes",

            "Traditional Dress":
                "same person wearing realistic traditional clothing",

            "Party Dress":
                "same person wearing a realistic party outfit",

            "Garden":
                "realistic natural garden background, "
                "matching original lighting",

            "Beach":
                "realistic beach background, "
                "matching original lighting",

            "Office":
                "realistic modern office background, "
                "matching original lighting",

            "Studio":
                "realistic professional photo studio background",

            "Mountain":
                "realistic mountain background, "
                "matching original lighting",

            "Younger":
                "same person appearing naturally younger",

            "Slightly Younger":
                "same person appearing slightly younger",

            "Slightly Older":
                "same person appearing slightly older",

            "Older":
                "same person appearing naturally older",

            "Face Change":
                "subtle natural facial variation while preserving "
                "the person's identity",
        }

        return prompts[feature]

    # --------------------------------------------------------
    # INPAINT
    # --------------------------------------------------------

    def inpaint(
        self,
        image,
        mask,
        prompt,
        negative_prompt,
        face_embeds=None,
        face_scale=0.80,
        strength=0.85,
        steps=18,
    ):
        self.load_model()

        if face_embeds is not None:
            self.pipe.set_ip_adapter_scale(face_scale)

        image = image.convert("RGB").resize(
            (SIZE, SIZE),
            Image.Resampling.LANCZOS,
        )

        mask = mask.convert("L").resize(
            (SIZE, SIZE),
            Image.Resampling.LANCZOS,
        )

        # Make sure mask has useful white pixels.
        if np.asarray(mask).max() < 10:
            raise ValueError(
                "Generated mask is empty. "
                "Try another feature/photo."
            )

        generator = torch.Generator(
            device="cpu"
        ).manual_seed(
            int(np.random.randint(0, 2**31 - 1))
        )

        kwargs = dict(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=image,
            mask_image=mask,
            strength=strength,
            num_inference_steps=steps,
            guidance_scale=6.5,
            generator=generator,
        )

        if face_embeds is not None:
            kwargs["ip_adapter_image_embeds"] = [
                face_embeds
            ]

        print("Running inpainting...")

        generated = self.pipe(**kwargs).images[0]

        # CRITICAL:
        # Composite generated pixels ONLY where the mask is
        # white. Everything else is copied from the original.
        original = image.convert("RGB")
        mask_np = np.asarray(mask).astype(np.float32) / 255.0

        # Slightly soften edge only.
        mask_np = cv2.GaussianBlur(
            mask_np,
            (0, 0),
            sigmaX=1.2,
        )

        mask_np = np.expand_dims(
            mask_np,
            axis=2,
        )

        out_np = np.asarray(original).astype(np.float32)
        gen_np = np.asarray(generated).astype(np.float32)

        final_np = (
            out_np * (1.0 - mask_np)
            +
            gen_np * mask_np
        )

        final = Image.fromarray(
            np.clip(
                final_np,
                0,
                255
            ).astype(np.uint8)
        )

        if DEVICE == "cuda":
            torch.cuda.empty_cache()

        return final


# ============================================================
# TKINTER APP
# ============================================================

class PhotoEditorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Photo Transformer")
        self.root.geometry("1250x850")
        self.root.minsize(1050, 720)
        self.root.configure(bg="#101010")

        self.ai = AIEngine()

        self.original_image = None
        self.result_image = None

        self.build_ui()

    # --------------------------------------------------------
    # UI
    # --------------------------------------------------------

    def build_ui(self):
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        header = tk.Frame(
            self.root,
            bg="#101010",
        )
        header.grid(
            row=0,
            column=0,
            sticky="ew",
            padx=20,
            pady=(10, 5),
        )

        tk.Label(
            header,
            text="AI PHOTO TRANSFORMER",
            font=("Segoe UI", 24, "bold"),
            fg="white",
            bg="#101010",
        ).pack()

        tk.Label(
            header,
            text="Local • Free • Original-Preserving Inpainting",
            font=("Segoe UI", 10),
            fg="#888888",
            bg="#101010",
        ).pack()

        preview = tk.Frame(
            self.root,
            bg="#101010",
        )
        preview.grid(
            row=1,
            column=0,
            sticky="nsew",
            padx=18,
            pady=5,
        )

        preview.grid_rowconfigure(0, weight=1)
        preview.grid_columnconfigure(0, weight=1)
        preview.grid_columnconfigure(1, weight=1)

        self.original_label = self.create_preview(
            preview, "ORIGINAL", 0
        )
        self.result_label = self.create_preview(
            preview, "RESULT", 1
        )

        self.create_controls()
        self.create_footer()

    def create_preview(self, parent, title, column):
        frame = tk.Frame(
            parent,
            bg="#181818",
            bd=1,
            relief="solid",
        )
        frame.grid(
            row=0,
            column=column,
            sticky="nsew",
            padx=(0, 5) if column == 0 else (5, 0),
        )

        tk.Label(
            frame,
            text=title,
            font=("Segoe UI", 12, "bold"),
            fg="white",
            bg="#181818",
        ).pack(pady=5)

        label = tk.Label(
            frame,
            text=(
                "No image selected"
                if title == "ORIGINAL"
                else "Result will appear here"
            ),
            font=("Segoe UI", 11),
            fg="#777777",
            bg="#222222",
        )
        label.pack(
            fill="both",
            expand=True,
            padx=10,
            pady=(0, 10),
        )
        return label

    def create_controls(self):
        controls = tk.LabelFrame(
            self.root,
            text=" EDIT FEATURES ",
            font=("Segoe UI", 10, "bold"),
            fg="white",
            bg="#151515",
            bd=1,
        )
        controls.grid(
            row=2,
            column=0,
            sticky="ew",
            padx=18,
            pady=(0, 5),
        )

        controls.grid_columnconfigure(1, weight=1)
        controls.grid_columnconfigure(4, weight=1)

        tk.Label(
            controls,
            text="Face Change",
            fg="white",
            bg="#151515",
        ).grid(row=0, column=0, padx=7)

        self.face_slider = tk.Scale(
            controls,
            from_=0,
            to=100,
            orient="horizontal",
            length=220,
            showvalue=True,
            bg="#151515",
            fg="white",
            highlightthickness=0,
            troughcolor="#444444",
        )
        self.face_slider.set(10)
        self.face_slider.grid(
            row=0,
            column=1,
            sticky="ew",
        )

        tk.Label(
            controls,
            text="0 = strongest identity",
            fg="#777777",
            bg="#151515",
        ).grid(row=0, column=2, padx=5)

        def combo(label, values, row, col, attr):
            tk.Label(
                controls,
                text=label,
                fg="white",
                bg="#151515",
            ).grid(
                row=row,
                column=col,
                padx=7,
                pady=2,
                sticky="w",
            )

            box = ttk.Combobox(
                controls,
                values=values,
                state="readonly",
                width=18,
            )
            box.set("Original")
            box.grid(
                row=row,
                column=col + 1,
                sticky="ew",
                padx=5,
            )
            setattr(self, attr, box)

        combo(
            "Hair",
            [
                "Original",
                "Long Hair",
                "Short Hair",
                "Wavy Hair",
                "Curly Hair",
                "Straight Hair",
            ],
            1, 0, "hair"
        )

        combo(
            "Beard",
            [
                "Original",
                "No Beard",
                "Light Beard",
                "Full Beard",
            ],
            1, 3, "beard"
        )

        combo(
            "Glasses",
            [
                "Original",
                "No Glasses",
                "Glasses",
                "Sunglasses",
            ],
            2, 0, "glasses"
        )

        combo(
            "Makeup",
            [
                "Original",
                "Natural Makeup",
                "Party Makeup",
                "Heavy Makeup",
            ],
            2, 3, "makeup"
        )

        combo(
            "Dress",
            [
                "Original",
                "Formal Suit",
                "Casual Clothes",
                "Traditional Dress",
                "Party Dress",
            ],
            3, 0, "dress"
        )

        combo(
            "Background",
            [
                "Original",
                "Garden",
                "Beach",
                "Office",
                "Studio",
                "Mountain",
            ],
            3, 3, "background"
        )

        combo(
            "Age",
            [
                "Original",
                "Younger",
                "Slightly Younger",
                "Slightly Older",
                "Older",
            ],
            4, 0, "age"
        )

    def create_footer(self):
        footer = tk.Frame(
            self.root,
            bg="#101010",
            height=60,
        )
        footer.grid(
            row=3,
            column=0,
            sticky="ew",
            padx=18,
            pady=(0, 10),
        )
        footer.grid_propagate(False)

        self.status = tk.Label(
            footer,
            text=f"Ready | {DEVICE.upper()}",
            fg="#999999",
            bg="#101010",
        )
        self.status.pack(side="left")

        buttons = tk.Frame(
            footer,
            bg="#101010",
        )
        buttons.pack(side="right")

        self.upload_button = tk.Button(
            buttons,
            text="UPLOAD IMAGE",
            command=self.upload_image,
            font=("Segoe UI", 10, "bold"),
            padx=18,
            pady=7,
        )
        self.upload_button.pack(side="left", padx=4)

        self.generate_button = tk.Button(
            buttons,
            text="GENERATE",
            command=self.start_generation,
            font=("Segoe UI", 10, "bold"),
            padx=28,
            pady=7,
        )
        self.generate_button.pack(side="left", padx=4)

        self.download_button = tk.Button(
            buttons,
            text="DOWNLOAD RESULT",
            command=self.download_result,
            font=("Segoe UI", 10, "bold"),
            padx=18,
            pady=7,
            state="disabled",
        )
        self.download_button.pack(side="left", padx=4)

    # --------------------------------------------------------
    # IMAGE DISPLAY
    # --------------------------------------------------------

    def upload_image(self):
        path = filedialog.askopenfilename(
            title="Select Photo",
            filetypes=[
                ("Images", "*.png *.jpg *.jpeg *.webp"),
                ("All files", "*.*"),
            ],
        )

        if not path:
            return

        try:
            self.original_image = Image.open(
                path
            ).convert("RGB")

            self.show_image(
                self.original_image,
                self.original_label,
            )

            self.result_image = None

            self.result_label.configure(
                image="",
                text="Result will appear here",
            )
            self.result_label.image = None

            self.download_button.config(
                state="disabled"
            )

            self.status.config(
                text="Image loaded."
            )

        except Exception as e:
            messagebox.showerror(
                "Upload Error",
                str(e),
            )

    def show_image(self, image, label):
        if image is None:
            return

        width = label.winfo_width()
        height = label.winfo_height()

        if width < 100:
            width = 550
        if height < 100:
            height = 400

        preview = image.copy()
        preview.thumbnail(
            (width - 20, height - 20),
            Image.Resampling.LANCZOS,
        )

        photo = ImageTk.PhotoImage(preview)

        label.configure(
            image=photo,
            text="",
        )
        label.image = photo

    # --------------------------------------------------------
    # SELECT FEATURE
    # --------------------------------------------------------

    def selected_feature(self):
        selected = []

        if self.hair.get() != "Original":
            selected.append(self.hair.get())

        if self.beard.get() != "Original":
            selected.append(self.beard.get())

        if self.glasses.get() != "Original":
            selected.append(self.glasses.get())

        if self.makeup.get() != "Original":
            selected.append(self.makeup.get())

        if self.dress.get() != "Original":
            selected.append(self.dress.get())

        if self.background.get() != "Original":
            selected.append(self.background.get())

        if self.age.get() != "Original":
            selected.append(self.age.get())

        return selected

    # --------------------------------------------------------
    # GENERATION
    # --------------------------------------------------------

    def start_generation(self):
        if self.original_image is None:
            messagebox.showwarning(
                "No Image",
                "Please upload an image first.",
            )
            return

        features = self.selected_feature()

        if not features:
            messagebox.showwarning(
                "No Feature Selected",
                "Select at least one feature to edit.",
            )
            return

        self.upload_button.config(state="disabled")
        self.generate_button.config(state="disabled")
        self.download_button.config(state="disabled")

        self.status.config(
            text="Creating mask and generating..."
        )

        threading.Thread(
            target=self.generate_worker,
            args=(features,),
            daemon=True,
        ).start()

    def generate_worker(self, features):
        try:
            # ------------------------------------------------
            # Start with 512x512 image. The final composite is
            # always based on this exact original frame.
            # ------------------------------------------------
            original = self.ai.fit_square(
                self.original_image
            )

            # ------------------------------------------------
            # One combined mask for all selected features.
            # ------------------------------------------------
            combined = np.zeros(
                (SIZE, SIZE),
                dtype=np.uint8,
            )

            for feature in features:
                print("Creating mask:", feature)

                m = self.ai.build_mask(
                    original,
                    feature,
                )

                combined = np.maximum(
                    combined,
                    np.asarray(m),
                )

            mask = Image.fromarray(
                combined.astype(np.uint8),
                "L",
            )

            # ------------------------------------------------
            # Prompt
            # ------------------------------------------------
            feature_text = ", ".join(
                self.ai.feature_prompt(f)
                for f in features
            )

            prompt = (
                "photorealistic real photograph, "
                "preserve the original person's identity, "
                "preserve original pose and composition, "
                "natural skin texture, realistic lighting, "
                "real camera photograph, "
                + feature_text
            )

            negative = (
                "cartoon, anime, illustration, painting, CGI, "
                "3d render, fake skin, plastic skin, "
                "different person, changed identity, "
                "deformed face, distorted eyes, bad anatomy, "
                "blurry, low quality, oversharpened"
            )

            # ------------------------------------------------
            # FaceID only when a human face is detected.
            # For background/dress/hair, the unmasked face is
            # already copied from the original.
            # ------------------------------------------------
            face = self.ai.detect_face(original)

            face_embeds = None

            if face is not None:
                face_embeds = self.ai.face_embedding(
                    face
                )

            # Face strength from slider.
            change = self.face_slider.get()

            face_scale = (
                0.95
                - (change / 100.0) * 0.30
            )

            # Strong preservation by default.
            face_scale = max(
                0.60,
                min(0.95, face_scale),
            )

            # Face-edit features need FaceID.
            face_features = {
                "Natural Makeup",
                "Party Makeup",
                "Heavy Makeup",
                "Younger",
                "Slightly Younger",
                "Slightly Older",
                "Older",
            }

            if any(
                f in face_features
                for f in features
            ):
                if face is None:
                    raise ValueError(
                        "A face is required for this feature."
                    )

            # ------------------------------------------------
            # Inpaint.
            # ------------------------------------------------
            result = self.ai.inpaint(
                image=original,
                mask=mask,
                prompt=prompt,
                negative_prompt=negative,
                face_embeds=face_embeds,
                face_scale=face_scale,
                strength=0.82,
                steps=STEPS,
            )

            self.result_image = result

            self.root.after(
                0,
                lambda: self.show_image(
                    result,
                    self.result_label,
                ),
            )

            self.root.after(
                0,
                lambda: self.download_button.config(
                    state="normal"
                ),
            )

            self.root.after(
                0,
                lambda: self.status.config(
                    text="Generation complete."
                ),
            )

        except Exception as e:
            print("\n======================================")
            print("GENERATION ERROR")
            print("======================================")
            import traceback
            traceback.print_exc()

            error_text = str(e)

            self.root.after(
                0,
                lambda: messagebox.showerror(
                    "Generation Error",
                    error_text,
                ),
            )

            self.root.after(
                0,
                lambda: self.status.config(
                    text="Generation failed.",
                ),
            )

        finally:
            self.root.after(
                0,
                lambda: self.upload_button.config(
                    state="normal"
                ),
            )

            self.root.after(
                0,
                lambda: self.generate_button.config(
                    state="normal"
                ),
            )

    # --------------------------------------------------------
    # DOWNLOAD
    # --------------------------------------------------------

    def download_result(self):
        if self.result_image is None:
            messagebox.showwarning(
                "No Result",
                "Generate an image first.",
            )
            return

        path = filedialog.asksaveasfilename(
            title="Save Result",
            initialfile="ai_edited_photo.png",
            defaultextension=".png",
            filetypes=[
                ("PNG", "*.png"),
                ("JPEG", "*.jpg"),
            ],
        )

        if not path:
            return

        try:
            self.result_image.save(path)
            self.status.config(
                text=f"Saved: {Path(path).name}"
            )
            messagebox.showinfo(
                "Saved",
                "Image saved successfully.",
            )
        except Exception as e:
            messagebox.showerror(
                "Save Error",
                str(e),
            )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    print("\n======================================")
    print("AI PHOTO TRANSFORMER")
    print("======================================")
    print("Device:", DEVICE)

    if DEVICE == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )
        print(
            "VRAM:",
            round(
                torch.cuda.get_device_properties(0)
                .total_memory / (1024 ** 3),
                2,
            ),
            "GB",
        )

    print("======================================\n")

    root = tk.Tk()
    app = PhotoEditorApp(root)
    root.mainloop()
