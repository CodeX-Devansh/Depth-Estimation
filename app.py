
#!/usr/bin/env python
# coding: utf-8

import asyncio
import uuid
import shutil
import os
import time
import sys
import traceback

import torch
import numpy as np
import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse


# ============================================================
# CONFIGURATION
# ============================================================

UPLOAD_DIR = "/tmp/temp_uploads"
OUTPUT_DIR = "/tmp/temp_outputs"

# MiDaS model configuration
MODEL_TYPE = "DPT_Hybrid"

# Deployment verification marker
print("DEPLOYMENT VERSION: MIDAS-TRUST-FIX-V1")

# Create temporary directories
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# MODEL LOADING
# ============================================================

print("Loading MiDaS model...")
start_load_time = time.time()

try:
    # Select available device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    # Configure writable PyTorch Hub cache
    TORCH_CACHE = os.path.join(
        os.environ.get("TORCH_HOME", "/tmp/torch_cache"),
        "hub"
    )

    os.makedirs(TORCH_CACHE, exist_ok=True)

    torch.hub.set_dir(TORCH_CACHE)

    print(f"PyTorch Hub cache: {TORCH_CACHE}")

    # Load MiDaS model
    # trust_repo=True prevents interactive repository confirmation
    midas_model = torch.hub.load(
        "intel-isl/MiDaS",
        MODEL_TYPE,
        trust_repo=True
    )

    # Load MiDaS preprocessing transforms
    midas_transforms = torch.hub.load(
        "intel-isl/MiDaS",
        "transforms",
        trust_repo=True
    )

    # Select appropriate transformation
    if MODEL_TYPE == "MiDaS_small":
        transform = midas_transforms.small_transform
    else:
        transform = midas_transforms.dpt_transform

    # Move model to selected device
    midas_model.to(device)
    midas_model.eval()

    load_time = time.time() - start_load_time

    print(
        f"MiDaS model '{MODEL_TYPE}' loaded successfully "
        f"in {load_time:.2f} seconds."
    )

except Exception as e:

    print(
        f"FATAL ERROR: Could not load MiDaS model "
        f"'{MODEL_TYPE}'."
    )

    print(f"Error details: {e}")

    traceback.print_exc()

    sys.exit(1)


# ============================================================
# DEPTH PREDICTION
# ============================================================

def predict_depth(
    image_path: str,
    output_dir: str,
    colormap: str = "plasma"
) -> str:

    """
    Reads an image, predicts depth using MiDaS,
    generates a depth visualization and returns its path.
    """

    try:

        print(f"Processing image: {image_path}")

        # Read input image
        img_bgr = cv2.imread(image_path)

        if img_bgr is None:
            raise ValueError(
                f"Could not read image file: {image_path}"
            )

        # Convert BGR to RGB
        img_rgb = cv2.cvtColor(
            img_bgr,
            cv2.COLOR_BGR2RGB
        )

        # Apply MiDaS preprocessing
        input_batch = transform(img_rgb).to(device)

        # Perform depth inference
        with torch.no_grad():

            start_pred_time = time.time()

            prediction = midas_model(input_batch)

            pred_time = time.time() - start_pred_time

            print(
                f"Inference time: {pred_time:.3f} seconds"
            )

            # Resize prediction to original image dimensions
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=img_rgb.shape[:2],
                mode="bicubic",
                align_corners=False
            ).squeeze()

        # Convert prediction to NumPy
        depth_map = prediction.cpu().numpy()

        # Normalize depth values
        depth_min = depth_map.min()
        depth_max = depth_map.max()

        if depth_max - depth_min > 1e-6:

            normalized_map = (
                (depth_map - depth_min) /
                (depth_max - depth_min)
            )

        else:

            normalized_map = np.zeros_like(depth_map)

        # ====================================================
        # SAVE DEPTH VISUALIZATION
        # ====================================================

        output_filename = (
            f"depth_{uuid.uuid4().hex[:8]}.png"
        )

        output_path = os.path.join(
            output_dir,
            output_filename
        )

        plt.figure(figsize=(10, 6))

        plt.imshow(
            normalized_map,
            cmap=colormap
        )

        plt.title(
            f"Estimated Depth Map ({MODEL_TYPE})"
        )

        cbar = plt.colorbar()

        cbar.set_label(
            "Relative Inverse Depth (Higher Value = Closer)"
        )

        plt.axis("off")

        plt.tight_layout()

        plt.savefig(output_path)

        plt.close()

        print(
            f"Saved depth map visualization to: {output_path}"
        )

        return output_path

    except Exception as e:

        print(
            f"Error during depth prediction for {image_path}: {e}"
        )

        traceback.print_exc()

        raise


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="MiDaS Depth Estimation API"
)


# ============================================================
# FRONTEND ENDPOINT
# ============================================================

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():

    """
    Serves the main HTML frontend.
    """

    html_file_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "index.html"
    )

    if not os.path.exists(html_file_path):

        return HTMLResponse(
            content=(
                "<html><body><h1>Error</h1>"
                "<p>Frontend file 'index.html' not found.</p>"
                "</body></html>"
            ),
            status_code=404
        )

    try:

        with open(
            html_file_path,
            "r",
            encoding="utf-8"
        ) as f:

            return HTMLResponse(
                content=f.read(),
                status_code=200
            )

    except Exception as e:

        print(f"Error reading index.html: {e}")

        raise HTTPException(
            status_code=500,
            detail="Internal Server Error reading frontend file."
        )


# ============================================================
# IMAGE PREDICTION ENDPOINT
# ============================================================

@app.post("/predict/", response_class=FileResponse)
async def create_prediction(

    file: UploadFile = File(...),

    colormap: str = Query(
        "plasma",
        enum=[
            "viridis",
            "plasma",
            "magma",
            "inferno",
            "cividis",
            "gray"
        ]
    )

):

    """
    Accepts an uploaded image, predicts depth using MiDaS,
    and returns the generated depth map image.
    """

    temp_filepath = None
    output_path = None

    # Validate uploaded file extension
    allowed_extensions = {
        "png",
        "jpg",
        "jpeg",
        "bmp",
        "webp"
    }

    filename = file.filename or ""

    file_ext = (
        filename.rsplit(".", 1)[-1].lower()
        if "." in filename
        else ""
    )

    if file_ext not in allowed_extensions:

        raise HTTPException(
            status_code=400,
            detail=(
                f"Invalid file type '{file_ext}'. "
                f"Allowed types: {allowed_extensions}"
            )
        )

    try:

        # ====================================================
        # SAVE TEMPORARY UPLOAD
        # ====================================================

        temp_filename = (
            f"upload_{uuid.uuid4().hex[:8]}.{file_ext}"
        )

        temp_filepath = os.path.join(
            UPLOAD_DIR,
            temp_filename
        )

        start_save_time = time.time()

        with open(temp_filepath, "wb") as buffer:

            shutil.copyfileobj(
                file.file,
                buffer
            )

        save_time = time.time() - start_save_time

        print(
            f"Uploaded file saved to: {temp_filepath} "
            f"in {save_time:.3f} seconds"
        )

        # ====================================================
        # GENERATE DEPTH MAP
        # ====================================================

        print(f"Using colormap: {colormap}")

        output_path = predict_depth(
            temp_filepath,
            OUTPUT_DIR,
            colormap=colormap
        )

        # Return generated depth map
        return FileResponse(
            output_path,
            media_type="image/png",
            filename=f"depth_{colormap}_{filename}"
        )

    except ValueError as ve:

        print(
            f"Value Error processing file: {ve}"
        )

        raise HTTPException(
            status_code=400,
            detail=str(ve)
        )

    except Exception as e:

        print(
            f"An unexpected error occurred during "
            f"prediction for {filename}: {e}"
        )

        raise HTTPException(
            status_code=500,
            detail=(
                f"Internal server error during prediction: {e}"
            )
        )

    finally:

        # Clean up temporary uploaded image
        if (
            temp_filepath
            and os.path.exists(temp_filepath)
        ):

            try:

                os.remove(temp_filepath)

                print(
                    f"Removed temporary input file: {temp_filepath}"
                )

            except Exception as e:

                print(
                    f"Warning: Error removing temporary input "
                    f"file {temp_filepath}: {e}"
                )

        await file.close()


# ============================================================
# LOCAL DEVELOPMENT
# ============================================================

if __name__ == "__main__":

    import uvicorn

    print(
        "Starting FastAPI server for LOCAL DEVELOPMENT..."
    )

    port = int(
        os.environ.get("PORT", 8000)
    )

    host = "127.0.0.1"

    uvicorn.run(
        "app:app",
        host=host,
        port=port,
        reload=True
    )

