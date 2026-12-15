import gradio as gr
import numpy as np
import io
import re
import base64
import requests
from PIL import Image, ImageFilter, ImageOps
import subprocess
import time

SAM3_SERVER_URL = "http://127.0.0.1:8080"
DEFAULT_SAM_MODEL = "sam3-f32"


def build_sam_server_cmd(model_name: str | None, nms_thresh: float | None, score_thresh: float | None) -> list[str]:
    selected_model = model_name or DEFAULT_SAM_MODEL

    return [
        "./sam3-server",
        "-m", selected_model,
        "--models-dir", "models/sam",
        "--nogpu",
        "--threads", "8",
        "--host", "0.0.0.0",
        "--port", "8080",
        "--slots", "1",
        "--nms-threshold", str(nms_thresh),
        "--score-threshold", str(score_thresh),
    ]


sam_server_process = None

cached_masks = []


def start_sam_server(model_name, nms_thresh, score_thresh):
    global sam_server_process
    selected_model = model_name.split(".")[0] or DEFAULT_SAM_MODEL
    if (
            sam_server_process is not None
            and sam_server_process.poll() is None
    ):
        return
    cmd = build_sam_server_cmd(selected_model, nms_thresh, score_thresh)

    sam_server_process = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    for _ in range(30):
        try:
            r = requests.get(
                f"{SAM3_SERVER_URL}/health",
                timeout=1
            )

            if r.ok:
                return

        except Exception as e:
            print(e)
            pass

        time.sleep(1)

    raise RuntimeError(
        "SAM3 server failed to start"
    )


def stop_sam_server():
    global sam_server_process

    if sam_server_process is None:
        return

    try:
        sam_server_process.terminate()

        sam_server_process.wait(
            timeout=10
        )

    except Exception:

        try:
            sam_server_process.kill()
        except Exception:
            pass

    sam_server_process = None


def free_system_memory():
    pass


def decode_server_mask(mask_data):
    raw = base64.b64decode(
        mask_data["mask_base64"]
    )

    mask = np.frombuffer(
        raw,
        dtype=np.uint8
    )

    mask = mask.reshape(
        mask_data["height"],
        mask_data["width"]
    )

    return mask > 0


def generate_sam3_masks(input_image_editor, text_prompt, sam_model, nms_thresh, score_thresh):
    global cached_masks

    cached_masks.clear()

    start_sam_server(sam_model, nms_thresh, score_thresh)

    if input_image_editor is None:
        return (
            gr.update(),
            gr.update(choices=[], value=[]),
            "Load an image first."
        )

    image_data = input_image_editor.get("background")

    if image_data is None:
        return (
            gr.update(),
            gr.update(choices=[], value=[]),
            "No image found."
        )

    if not isinstance(image_data, np.ndarray):
        image_data = np.array(image_data)

    image = Image.fromarray(
        image_data
    ).convert("RGB")

    try:
        buf = io.BytesIO()
        image.save(buf, format="PNG")

        image_b64 = base64.b64encode(
            buf.getvalue()
        ).decode()
        try:
            response = requests.post(
                f"{SAM3_SERVER_URL}/detect",
                json={
                    "image_base64": image_b64,
                    "text_prompt": text_prompt,
                    "cleanup": True
                },
                timeout=300
            )

            response.raise_for_status()

            result = response.json()
        finally:
            buf.close()
            stop_sam_server()

    except Exception as e:
        return (
            gr.update(),
            gr.update(
                choices=[],
                value=[]
            ),
            f"SAM3 server error: {e}"
        )

    detections = result.get(
        "detections",
        []
    )

    if not detections:
        return (
            gr.update(),
            gr.update(
                choices=[],
                value=[]
            ),
            "No masks detected"
        )

    image_w, image_h = image.size

    for det in detections:
        try:
            mask_info = det["mask"]

            mask_np = decode_server_mask(
                mask_info
            )

            if (
                    mask_info["width"] == image_w
                    and
                    mask_info["height"] == image_h
            ):
                cached_masks.append(mask_np)

            else:
                full_mask = np.zeros(
                    (image_h, image_w),
                    dtype=bool
                )

                h, w = mask_np.shape

                h = min(h, image_h)
                w = min(w, image_w)

                full_mask[:h, :w] = mask_np[:h, :w]

                cached_masks.append(
                    full_mask
                )

        except Exception as e:
            print(
                "mask decode error:",
                e
            )

    choices = [
        f"Mask {i + 1} ({det['score']:.2f})"
        for i, det in enumerate(
            detections
        )
    ]

    default_selection = (
        [choices[0]]
        if choices else []
    )

    initial_editor_data = update_editor_layers(
        image,
        default_selection
    )

    return (
        initial_editor_data,
        gr.update(
            choices=choices,
            value=default_selection
        ),
        f"Generated {len(cached_masks)} masks"
    )


def update_editor_layers(image, selected_masks_names):
    global cached_masks

    if image is None:
        return None

    bg_pil = ImageOps.exif_transpose(image).convert("RGBA")
    w, h = bg_pil.size

    combined_mask = np.zeros((h, w), dtype=bool)
    for name in selected_masks_names:
        match = re.search(r"Mask\s+(\d+)", name)
        if match:
            idx = int(match.group(1)) - 1
            if 0 <= idx < len(cached_masks):
                combined_mask = np.logical_or(combined_mask, cached_masks[idx])

    mask_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    mask_rgba[combined_mask] = [0, 0, 255, 160]

    # Scale or pad both background and mask into the exact (CANVAS_H, CANVAS_W) frame
    scale = min(800 / w, 800 / h)
    new_w, new_h = int(w * scale), int(h * scale)

    bg_resized = np.array(bg_pil.resize((new_w, new_h), Image.Resampling.BILINEAR))
    mask_resized = np.array(
        Image.fromarray(mask_rgba).resize(
            (new_w, new_h), Image.Resampling.NEAREST
        )
    )

    # Center both identically inside the (CANVAS_H, CANVAS_W) array
    offset_x = (800 - new_w) // 2
    offset_y = (800 - new_h) // 2

    canvas_bg = np.zeros((800, 800, 4), dtype=np.uint8)
    canvas_mask = np.zeros((800, 800, 4), dtype=np.uint8)

    canvas_bg[offset_y: offset_y + new_h, offset_x: offset_x + new_w] = (
        bg_resized
    )
    canvas_mask[offset_y: offset_y + new_h, offset_x: offset_x + new_w] = (
        mask_resized
    )

    return {
        "background": canvas_bg,
        "layers": [canvas_mask],
        "composite": canvas_bg,
    }


def on_checkbox_change(selected_masks, input_image_editor):
    if input_image_editor is None:
        return None

    image_data = input_image_editor.get(
        "background"
    )

    if image_data is None:
        return None

    if not isinstance(
            image_data,
            np.ndarray
    ):
        image_data = np.array(
            image_data
        )

    image = Image.fromarray(
        image_data
    ).convert("RGB")

    return update_editor_layers(
        image,
        selected_masks
    )


def process_corrected_mask(
        editor_output,
        dilation_radius,
        erosion_radius,
        blur_radius,
        invert=False
):
    if (
            editor_output is None
            or not editor_output.get("layers")
    ):
        return (
            "No mask found.",
            None
        )

    mask_layer = np.array(
        editor_output["layers"][0]
    )

    final_binary_mask = (
                                mask_layer[:, :, 3] > 0
                        ).astype(np.uint8) * 255

    if invert:
        final_binary_mask = (
                255 - final_binary_mask
        )

    mask_img = Image.fromarray(
        final_binary_mask
    ).convert("L")

    if dilation_radius > 0:
        kernel_size = (
                dilation_radius * 2 + 1
        )

        if kernel_size % 2 == 0:
            kernel_size += 1

        mask_img = mask_img.filter(
            ImageFilter.MaxFilter(
                kernel_size
            )
        )

    if erosion_radius > 0:
        kernel_size = (
                erosion_radius * 2 + 1
        )

        if kernel_size % 2 == 0:
            kernel_size += 1

        mask_img = mask_img.filter(
            ImageFilter.MinFilter(
                kernel_size
            )
        )

    if blur_radius > 0:
        mask_img = mask_img.filter(
            ImageFilter.GaussianBlur(
                radius=blur_radius
            )
        )

    mask_path = "/tmp/tmp_mask.png"

    mask_img.save(mask_path)

    return (
        (
            f"Mask generated "
            f"(dilate={dilation_radius}, "
            f"blur={blur_radius})"
        ),
        mask_path
    )


def swap_dimensions(w, h):
    return h, w


def crop_black_bands(image, mask=None, row_thresh=15.0):
    arr = np.array(image.convert("RGB"))

    # Average brightness across each column (axis=(0,2)) and each row (axis=(1,2))
    col_means = arr.mean(axis=(0, 2))
    row_means = arr.mean(axis=(1, 2))

    non_black_cols = np.where(col_means > row_thresh)[0]
    non_black_rows = np.where(row_means > row_thresh)[0]

    if len(non_black_cols) == 0 or len(non_black_rows) == 0:
        return (image, mask) if mask is not None else image

    left, right = int(non_black_cols[0]), int(non_black_cols[-1]) + 1
    top, bottom = int(non_black_rows[0]), int(non_black_rows[-1]) + 1

    cropped_img = image.crop((left, top, right, bottom))

    if mask is not None:
        cropped_mask = mask.crop((left, top, right, bottom))
        return cropped_img, cropped_mask

    return cropped_img


def resize_and_show(
        img,
        mask,
        w,
        h
):
    if img is None or mask is None:
        return None, None

    try:
        width = int(w)
        height = int(h)

    except ValueError:
        return img, mask

    image_data = img.get(
        "background"
    )

    if image_data is None:
        return None, None

    if not isinstance(
            image_data,
            np.ndarray
    ):
        image_data = np.array(
            image_data
        )

    img = Image.fromarray(
        image_data
    ).convert("RGB")
    mask = Image.open(mask)
    img, mask = crop_black_bands(img, mask)

    resized_img = img.resize(
        (width, height)
    )

    resized_mask = mask.resize(
        (width, height)
    )

    return (
        resized_img,
        resized_mask
    )
