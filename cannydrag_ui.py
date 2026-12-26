"""Collect drag instructions in Gradio and display the edit with both Canny maps."""

import os

import cv2
import gradio as gr
import numpy as np
from PIL import Image, ImageOps

from utils.canny_drag_utils import TASKS, Sample
from utils.canny_drag_utils_line import line_pairs
from utils.canny_drag_utils_region import region_pairs

TASK_HINTS = {
    "point": (
        "**Point** · Leave the structure canvas blank. Click a feature to move, "
        "then click where it should land."
    ),
    "line": (
        "**Line** · Trace one continuous contour on the structure canvas. "
        "Place handles along the contour, away from its two fixed ends."
    ),
    "region": (
        "**Region** · Outline or paint the object on the structure canvas. "
        "Use one pair to move it or two distinct handles to rotate or resize it."
    ),
}


class SketchCanvas(gr.Image):
    """A Gradio 3 sketch can send its base image before the brush layer is ready."""

    is_template = True

    def preprocess(self, value):
        if not isinstance(value, dict) or not value.get("image") or not value.get("mask"):
            return None
        return super().preprocess(value)


def instructions(task: str) -> str:
    """Explain what to paint before the first handle is placed."""
    return (
        "Outline or paint the **editable mask** around the source, path and destination. "
        "Closed outlines fill automatically. The third canvas shows the mask in amber "
        "and the source structure in green.\n\n"
        + TASK_HINTS[task]
    )


def prepare(image):
    """Resize the upload for the VAE and reset both canvases, clicks and outputs."""
    if image is None:
        return None, None, None, None, None, [], None, None, None
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    scale = min(512 / width, 768 / height)
    size = tuple(8 * round(dim * scale / 8) for dim in (width, height))
    if min(size) < 128:
        raise gr.Error("Crop the image so the shorter side is at least 128 pixels after resizing.")
    rgb = np.array(image.resize(size, Image.Resampling.LANCZOS))
    canvas = Image.fromarray(rgb)
    return rgb, rgb, canvas, canvas, canvas, [], None, None, None


def draw(image, controls):
    """Draw complete arrows and any unpaired handle on a copy of the source."""
    if image is None:
        raise gr.Error("Upload an image first.")
    preview = image.copy()
    for start, end in zip(controls[::2], controls[1::2]):
        cv2.arrowedLine(preview, start, end, (255, 255, 255), 3, cv2.LINE_AA, tipLength=0.25)
    for index, xy in enumerate(controls):
        cv2.circle(preview, xy, 6, (255, 255, 255), -1, cv2.LINE_AA)
        color = (230, 40, 45) if index % 2 == 0 else (25, 95, 235)
        cv2.circle(preview, xy, 5, color, -1, cv2.LINE_AA)
    return Image.fromarray(preview), controls


def select_point(image, controls, evt: gr.SelectData):
    return draw(image, controls + [list(evt.index)])


def close_and_fill_mask(mask: np.ndarray) -> np.ndarray | None:
    """Match the annotation tool's gap closing and external contour filling."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # Ignore small specks unless the user drew only a small object.
    regions = [contour for contour in contours if cv2.contourArea(contour) >= 64]
    if not regions:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) <= 0:
            return None
        regions = [largest]

    filled = np.zeros_like(mask)
    for region in regions:
        cv2.drawContours(filled, [region], -1, 255, cv2.FILLED)
    return filled


def strokes(sketch, image, *, fill):
    """Read a brush layer, allowing empty canvases while the user is drawing."""
    if sketch is None or sketch.get("mask") is None:
        return None
    mask = sketch["mask"]
    if mask.ndim == 3:
        mask = mask.max(axis=2)
    # Gradio can send an empty, temporary canvas while the upload is resizing.
    if not np.any(mask):
        return None
    if mask.shape != image.shape[:2]:
        raise ValueError("The sketch must match the source size. Upload the image again to reset.")
    binary = (mask > 0).astype(np.uint8) * 255
    return close_and_fill_mask(binary) if fill else binary


def read_masks(task, image, editable, structure):
    """Use the same masks for preview and editing. A line must stay a stroke."""
    mask = strokes(editable, image, fill=True)
    area = None if task == "point" else strokes(structure, image, fill=task == "region")
    return mask, area


def preview_masks(task, image, editable, structure, controls):
    """Tint the point canvas without touching the source or either brush layer."""
    if image is None:
        return None, None
    mask, area = read_masks(task, image, editable, structure)
    overlay = image.copy()
    if mask is not None:
        overlay[mask > 0] = (255, 180, 35)
    if area is not None:
        overlay[area > 0] = (30, 195, 115)
    base = cv2.addWeighted(image, 0.65, overlay, 0.35, 0)
    return base, draw(base, controls)[0]


def validate_controls(task, image, controls):
    """Reject ambiguous clicks before computing tracking pairs or loading models."""
    if not controls or len(controls) % 2:
        raise ValueError("Click a red handle followed by a blue target for each move.")
    height, width = image.shape[:2]
    if any(not (0 <= x < width and 0 <= y < height) for x, y in controls):
        raise ValueError("Keep all handles and targets inside the image.")

    handles = [tuple(point) for point in controls[::2]]
    targets = [tuple(point) for point in controls[1::2]]
    if len(set(handles)) != len(handles):
        raise ValueError("Two red handles coincide. Undo the duplicate and pick a different point.")
    if handles == targets:
        raise ValueError("Move at least one blue target away from its red handle.")
    if task == "region" and len(set(targets)) != len(targets):
        raise ValueError("Choose distinct blue targets to keep the region from collapsing.")


def make_sample(task, image, prompt, editable, structure, controls) -> Sample:
    """Keep the original clicks for warping and derive the pairs used for tracking."""
    if image is None:
        raise ValueError("Upload an image first.")
    validate_controls(task, image, controls)
    mask, area = read_masks(task, image, editable, structure)
    if mask is None:
        raise ValueError("Outline or paint the editable mask before editing.")
    if task != "point" and area is None:
        raise ValueError("Draw the source structure on the second canvas before editing.")
    if area is not None and not np.any((area > 0) & (mask > 0)):
        raise ValueError("Extend the editable mask on canvas 1 to cover the source structure.")
    points = controls
    if task == "line":
        points = line_pairs(controls, area)
        if points[::2] == points[1::2]:
            raise ValueError("Place a handle away from the fixed ends and bend the line farther.")
    elif task == "region":
        points = region_pairs(controls, area)
    return Sample(
        task=task,
        image=image,
        prompt=prompt.strip(),
        mask=mask,
        points=points,
        controls=controls,
        area=area,
    )


def run_edit(task, image, prompt, editable, structure, controls):
    """Display the final RGB image, source edges and moved edges in that order."""
    try:
        sample = make_sample(task, image, prompt, editable, structure, controls)
    except ValueError as error:
        raise gr.Error(str(error)) from error
    from cannydrag_pipeline import edit

    return tuple(Image.fromarray(array) for array in edit(sample))


def build_demo() -> gr.Blocks:
    """Build the interactive editor without loading diffusion models on startup."""
    with gr.Blocks(title="CannyDrag", analytics_enabled=False) as demo:
        gr.Markdown(
            "# CannyDrag\n"
            "Upload an image, describe the original scene and choose a drag mode. "
            "Use the three canvases below to define the edit."
        )
        image = gr.State(None)
        preview_base = gr.State(None)
        controls = gr.State([])
        with gr.Row():
            upload = gr.Image(
                label="Source image", type="pil", source="upload", interactive=True, height=210
            )
            with gr.Column():
                task = gr.Radio(list(TASKS), value="point", label="Drag mode")
                prompt = gr.Textbox(
                    label="Source prompt",
                    placeholder="A red sailboat on a calm lake",
                    lines=2,
                )
                hint = gr.Markdown(instructions("point"))
        with gr.Row():
            editable = SketchCanvas(
                label="1. Editable mask",
                type="numpy",
                tool="sketch",
                interactive=True,
                height=420,
                brush_radius=24,
            )
            structure = SketchCanvas(
                label="2. Source structure (line or region)",
                type="numpy",
                tool="sketch",
                interactive=True,
                height=420,
                brush_radius=8,
            )
            with gr.Column():
                preview = gr.Image(
                    label="3. Click handle (red), then target (blue)",
                    type="numpy",
                    interactive=False,
                )
                with gr.Row():
                    undo = gr.Button("Undo last click")
                    clear = gr.Button("Clear points")
        run = gr.Button("Edit image", variant="primary")
        with gr.Row():
            output = gr.Image(label="Edited image", interactive=False)
            edges = gr.Image(label="Source edges", interactive=False)
            moved = gr.Image(label="Moved edges", interactive=False)

        # Local interactions stay responsive while the GPU queue is busy.
        task.change(instructions, task, hint, queue=False)
        upload.change(
            prepare,
            upload,
            [image, preview_base, editable, structure, preview, controls, output, edges, moved],
            queue=False,
        )
        for event in (editable.edit, structure.edit, task.change):
            event(
                preview_masks,
                [task, image, editable, structure, controls],
                [preview_base, preview],
                queue=False,
                show_progress="hidden",
            )
        point_inputs = [preview_base, controls]
        preview.select(select_point, point_inputs, [preview, controls], queue=False)
        undo.click(
            lambda source, clicks: draw(source, clicks[:-1]),
            point_inputs,
            [preview, controls],
            queue=False,
        )
        clear.click(
            lambda source: draw(source, []), preview_base, [preview, controls], queue=False
        )
        run.click(
            run_edit, [task, image, prompt, editable, structure, controls], [output, edges, moved]
        )
    return demo


if __name__ == "__main__":
    # Gradio checks its own loopback URL, including on hosts with an HTTPS proxy.
    bypass = os.getenv("no_proxy", os.getenv("NO_PROXY", ""))
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = bypass + ",localhost,127.0.0.1,::1"
    build_demo().queue(concurrency_count=1).launch(server_name="127.0.0.1", share=False)
