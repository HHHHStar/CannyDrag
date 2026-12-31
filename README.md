<h1 align="center">CannyDrag: Unified Point, Line, and Region<br>Drag Editing via canny guidance</h1>

<p align="center">
  <strong>Sida Huang</strong><sup>1,2</sup>  
  <strong>Yilan Gao</strong><sup>2</sup>  
  <strong>Hongyuan Zhang</strong><sup>3</sup>  
  <strong>Xuelong Li</strong><sup>1</sup>
</p>
<p align="center">
  <sup>1</sup>TeleAI, China Telecom   <sup>2</sup>Northwestern Polytechnical University<br>
  <sup>3</sup>The University of Hong Kong
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.43825">arXiv:2612.43825</a> &nbsp;·
  <a href="#installation">Installation</a>  · 
  <a href="#gradio-demo">Gradio Demo</a>  · 
  <a href="#datasets">Datasets</a>  · 
  <a href="#evaluation">Evaluation</a>  · 
  <a href="#citation">Citation</a>
</p>

![A point drag turns a raccoon’s head, a line drag bends a cup handle, and region drags rotate a portrait and move a marmot. Each example shows the input, original edges, transformed edges and final edit.](assets/teaser.png)

## Introduction

This repository provides the official PyTorch implementation of **CannyDrag**.

Dragging the handle of a cup can mean bending the handle or moving the whole cup. **CannyDrag** uses the selected point, curve, or region to determine how the surrounding edges should move.

During denoising, we progressively transform the map through local warping, curve bending, or a similarity transform. ControlNet uses these intermediate maps to guide the edit beyond the immediate neighborhood of each handle point.

![CannyDrag uses the original canny map during inversion and progressively transformed maps during denoising. The three transformations are local warping, curve bending and a similarity transform.](assets/method.png)

## Installation

On Linux x86-64 with Conda and an NVIDIA GPU, run this command from the project root.

```bash
conda env create -f environment.yml && conda activate cannydrag
```

This installs Python 3.10, PyTorch 2.5.1 with CUDA 12.4, and all demo and evaluation dependencies. In a new shell, run `conda activate cannydrag`.

### Editing checkpoints

The Gradio demo and benchmark scripts use the three models below for editing. By default, CannyDrag reuses cached weights and downloads any missing weights on first use.

| Checkpoint                                                                                | Role in editing                                                                          | Environment variable (optional) |
| :---------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------- | :------------------------------ |
| [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) | Generates the edited image through iterative denoising.                                  | `CANNYDRAG_SD`                |
| [SD VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse)                                 | Encodes the source image into latents and decodes the edited latents back into an image. | `CANNYDRAG_VAE`               |
| [canny ControlNet](https://huggingface.co/lllyasviel/control_v11p_sd15_canny)              | Guides the edit using the original and transformed canny edges.                          | `CANNYDRAG_CONTROL`           |

If you already have a model outside the Hugging Face cache, set its variable to the local Diffusers directory before starting the demo or a benchmark script. For Stable Diffusion, use the folder containing `model_index.json`. For the VAE and ControlNet, use the folder containing `config.json` and the weights. Leave the other variables unset.

## Gradio Demo

```bash
python cannydrag_ui.py
```

Open the local URL printed in the terminal.

1. **Upload** a source image, choose a drag mode, and describe the original scene in **Source prompt**.
2. **Outline or paint the editable mask** around the starting position, the path, and the destination.
3. **Mark the source structure** on the second canvas for line or region editing. Skip this step for points.
4. **Check the preview and set the motion** on the third canvas. Click a handle (red), then its target (blue). Repeat for additional pairs and select **Edit image**.

The third canvas previews the editable mask in amber and the source structure in green. The demo closes small gaps and fills enclosed areas in the editable mask and region outlines. If the center stays unfilled, brush over the gap. Line strokes keep their original shape.

| Mode             | What to draw on the second canvas                     | Example from the opening figure                                                                        |
| ---------------- | ----------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| **Point**  | Leave it blank.                                       | Drag the raccoon’s nose to turn its head.                                                             |
| **Line**   | Trace one continuous curve. Its two ends stay fixed.  | Trace the cup handle from end to end, then drag the middle of the curve inward.                        |
| **Region** | Outline or paint the object at its original location. | One pair moves the marmot. Two distinct pairs can also specify rotation and scale, as in the portrait. |

The demo trains LoRA adapters automatically and displays the **edited image**, **source edges**, and **moved edges**. If the cup handle barely bends, check that the stroke extends past the selected point and that the editable mask covers the destination.

## Datasets

- **Point editing** uses the original [DragBench](https://github.com/Yujun-Shi/DragDiffusion/releases/download/v0.1.1/DragBench.zip) from DragDiffusion.
- **Line and region editing** use [DragBench-Line](https://huggingface.co/datasets/HHHHStar/CannyDrag/tree/main/DragBench-Line) and [DragBench-Region](https://huggingface.co/datasets/HHHHStar/CannyDrag/tree/main/DragBench-Region). We reannotated 100 DragBench images for each task. Together, the two benchmarks cover all ten DragBench categories.

From the project root, download both benchmarks from [Hugging Face](https://huggingface.co/datasets/HHHHStar/CannyDrag).

```bash
huggingface-cli download HHHHStar/CannyDrag --repo-type dataset --local-dir ../dataset \
    --include "DragBench-Line/*" "DragBench-Region/*"
```

Extract the original DragBench archive into `../dataset/`. The point script also accepts `dragbench/` and prefers `DragBench/` if both folders exist. Each task runs independently. To use a different location, pass the task directory with `--data`.

```text
parent/
├── CannyDrag/
└── dataset/
    ├── DragBench/
    ├── DragBench-Line/
    └── DragBench-Region/
```

<details>
<summary>Sample layout and annotations</summary>

All three benchmarks use the same sample layout. Here is one example from DragBench-Line.

```text
DragBench-Line/art_work/PJC_2023-09-14-1936-05/
├── original_image.png
├── user_drag.png
└── meta_data.pkl
```

`user_drag.png` previews the instruction. The loader reads the source image and trusted pickle metadata. Coordinates use `[x, y]` in source pixels, with handles and targets alternating in each list.

| Field                          | Meaning                                                                                                                                                    |
| ------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `prompt`, `mask`           | Source description and editable area.                                                                                                                      |
| `points`                     | Pairs for tracking and evaluation. Point editing uses the original clicks. Line and region editing use five and ten sampled pairs per image, respectively. |
| `point_origin`               | Original control pairs that define the line or region transform.                                                                                           |
| `line_area`, `region_area` | Source contour or object mask for the corresponding task.                                                                                                  |

Set `DRAGBENCH_ROOT` to the point dataset and `CANNYDRAG_DATASETS` to the directory containing `DragBench-Line/` and `DragBench-Region/`. The command-line option `--data` takes precedence.

</details>

## Evaluation

Choose a benchmark to train LoRA adapters, edit the images, and compute the metrics.

```bash
bash scripts/dragbench_run_cannydrag.sh          # Point
bash scripts/dragbench_line_run_cannydrag.sh     # Line
bash scripts/dragbench_region_run_cannydrag.sh   # Region
```

Each script prints the output directory. It saves `dragged_image.png` for each sample, individual scores in `per_sample.json`, and overall scores in `metrics.json`.

<details>
<summary>Separate stages and LoRA reuse</summary>

Use the same settings for inference and evaluation. To resume an interrupted run, repeat the inference command. It skips completed images.

```bash
# Edit DragBench-Line, then evaluate the saved images
bash scripts/dragbench_line_run_cannydrag.sh --stage infer
bash scripts/dragbench_line_run_cannydrag.sh --stage evaluate

# Optionally reuse the saved LoRA weights with a different latent learning rate
bash scripts/dragbench_line_run_cannydrag.sh --stage infer --train_lora false --latent_lr 0.01
```

To reuse LoRA weights, keep the dataset, model weights, output directory, and training settings unchanged. You can change `--optim_end_step` independently. Changing `--canny_end_step` affects joint LoRA training and requires new weights.

</details>

<details>
<summary>Command-line options</summary>

Run any script with `--help` to see its available options. The tracking grid has half the source image width and height, rounded down.

| Argument                         | Description                                                                          |
| -------------------------------- | ------------------------------------------------------------------------------------ |
| `--data`                       | Folder containing the categories. Also accepts`--dragbench_root`.                  |
| `--output`                     | Base directory for edited images, adapters and scores.                               |
| `--stage`                      | `run` for both stages, `infer` for edits only, `evaluate` for saved edits.     |
| `--optim_end_step`             | Maximum number of initial denoising steps with latent optimization.                  |
| `--canny_end_step`             | Number of initial denoising steps with canny guidance.                               |
| `--inv_strength`               | Fraction of the 50 DDIM steps used for inversion.                                    |
| `--controlnet_condition_scale` | Scale applied to ControlNet residuals.                                               |
| `--canny_low_threshold`        | Lower canny threshold.                                                               |
| `--canny_high_threshold`       | Upper canny threshold.                                                               |
| `--seed`                       | Editing seed. Training uses 0 and DIFT evaluation uses 42.                           |
| `--lam`                        | Weight of the background preservation loss.                                          |
| `--latent_lr`                  | Learning rate for latent optimization.                                               |
| `--feature_idx`                | U-Net feature layer. Use 0 for the middle block or 1–4 for the upsampling blocks.   |
| `--r1`                         | Motion supervision radius in feature pixels.                                         |
| `--r2`                         | Tracking search radius in feature pixels.                                            |
| `--d`                          | Maximum displacement per move in feature pixels.                                     |
| `--track_per_step`             | Maximum tracking rounds per denoising step.                                          |
| `--max_drag_per_track`         | Maximum latent updates between tracking rounds.                                      |
| `--max_track_no_change`        | Stop optimizing after this many rounds without movement.                             |
| `--drag_loss_threshold`        | Trigger tracking early when the sum of patch L1 losses falls to this value or below. |
| `--train_lora`                 | Train and save adapters for each image.                                              |
| `--use_lora`                   | Load adapters for editing.                                                           |
| `--train_controlnet_lora`      | Train the ControlNet adapter alongside the U-Net adapter.                            |
| `--infer_controlnet_lora`      | Use the ControlNet adapter when available and LoRA is enabled.                       |
| `--lora_steps`                 | LoRA training steps per image.                                                       |
| `--lora_lr`                    | LoRA learning rate.                                                                  |
| `--lora_batch_size`            | LoRA batch size.                                                                     |
| `--lora_rank`                  | LoRA rank.                                                                           |

</details>

## Acknowledgments

We thank the authors of [DragDiffusion](https://github.com/Yujun-Shi/DragDiffusion), [ControlNet](https://github.com/lllyasviel/ControlNet), and [Diffusers](https://github.com/huggingface/diffusers) for sharing their code.

## Contact

Please feel free to contact Sida Huang at [sidahuang2001@gmail.com](mailto:sidahuang2001@gmail.com) with any questions or suggestions about the code or benchmarks.

## Citation

If you use CannyDrag, DragBench-Line, or DragBench-Region in your research, please cite our [paper](https://arxiv.org/abs/2612.43825).

```bibtex
@misc{huang_cannydrag,
  title         = {{CannyDrag}: Unified Point, Line, and Region Drag Editing via canny Guidance},
  author        = {Huang, Sida and Gao, Yilan and Zhang, Hongyuan and Li, Xuelong},
  year          = {2026},
  eprint        = {2612.43825},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.43825}
}
```
