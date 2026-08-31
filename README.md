# AI Photo Transformer

A Python + Tkinter desktop prototype for identity-preserving photo editing.

## Features

- Upload a human portrait.
- Preserve the original person's identity using a face-focused IP-Adapter reference.
- Control:
  - Face variation
  - Hair
  - Beard
  - Glasses
  - Makeup
  - Dress
  - Background
  - Age
- Preview original and generated image side-by-side.
- Save the generated result.

## Important limitation

This is an identity-preserving diffusion prototype, not a mathematically exact face-identity editor.

The `Face Change` slider controls denoising strength and prompt conditioning. It does not guarantee an exact percentage change in facial geometry.

For stronger identity preservation, a dedicated IP-Adapter FaceID/InstantID pipeline can be added later.

## Hardware

Recommended:

- NVIDIA GPU
- 8 GB+ VRAM for experimentation
- 12 GB+ VRAM is more comfortable for SDXL

CPU mode is included for testing, but SDXL generation on CPU can be extremely slow.

## Installation

Create a virtual environment:

Windows:

    python -m venv venv
    venv\Scripts\activate

Install packages:

    pip install -r requirements.txt

For NVIDIA GPU, install a PyTorch build appropriate for your CUDA driver from:
https://pytorch.org/get-started/locally/

Then run:

    python app.py

## First run

The first run downloads the SDXL model and IP-Adapter files from Hugging Face.

Internet is required for the initial model download.

After the models are cached, they can be reused locally.

## How it works

    Original image
          |
          v
    Face detection
          |
          v
    Face crop used as identity reference
          |
          +----------------+
          |                |
          v                v
    Original image     IP-Adapter
          |             face reference
          +-------+--------+
                  |
                  v
            SDXL img2img
                  |
                  v
             Result image

The original image is kept as the img2img starting point and the detected face is separately supplied as the IP-Adapter reference.

## Why identity can still drift

Diffusion models are stochastic generators. Hair, clothing, lighting, pose and facial edits can interact with one another.

For a production-grade system, add:

- InsightFace face embeddings / IP-Adapter FaceID
- semantic segmentation
- separate masks for face, hair, clothes and background
- face restoration
- landmark consistency checks
- identity similarity scoring
- iterative refinement
