# Jeveration MLX Local Web Demo

A minimal local web demo for [Jeveration](https://github.com/c2p-cmd/jeveration-mlx-port) on Apple Silicon (MLX). Enter a single prompt and watch single-forward-pass images stream into a contact-sheet grid with random seeds, per-image timing, and cumulative total time. The model always renders natively at 512×512; the size controls center-crop and resize each frame to your chosen dimensions (64–2048 px per side).

## Requirements

- Apple Silicon Mac (M1/M2/M3/M4, 16 GB+ unified memory recommended)
- `git` and [`uv`](https://docs.astral.sh/uv/) (or Python 3.12+)
- ~4 GB free disk space for the 4-bit MLX weights

## Quick Start

1. **Setup** (clones `jeveration-mlx-port`, creates `.venv`, and downloads the 4-bit MLX weights):

   ```bash
   ./setup.sh
   ```

   *(Pass `--8bit` to download the 6.2 GB 8-bit weights instead.)*

2. **Run the web app**:

   ```bash
   ./run.sh
   ```

3. Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.
   - Enter a prompt and press **Generate** to continuously generate images with random seeds.
   - Click **Stop** to interrupt the loop.
   - Click **Clear** to wipe the grid and return to the empty state.
   - Click any generated image to inspect it at full resolution.
   - Use the independent **Aspect ratio** and **Resolution** (long-edge) selects, or the width/height fields, to pick an output size before generating. Aspect changes keep the resolution; resolution changes keep the aspect. Editing width/height directly switches the selects to Custom unless they match exactly.
   - Optionally tick **Enhance prompt with Selfactor** to rewrite your prompt once per run via the `imagePromptEnhance` workload (round-robin over `codex-terra`, `claude-sonnet`, `muse-ember`; defined in [`.selfactor/model.yaml`](.selfactor/model.yaml)). The UI shows which model enhanced the prompt. If you leave the size untouched, dimensions suggested by the enhancer are applied; sizes you chose always win. If enhancement fails, generation continues with your original prompt.

## CLI Demo

The standalone single-image CLI is also included:

```bash
.venv/bin/python demo.py "A lone pine tree on a small island in a calm lake at dawn." -o samples/pine.png
```

## Options

```bash
./run.sh --port 8080 --weights weights/mlx-int4
```

## Credits

- Model & paper: [Carol-lyh/Jeveration](https://github.com/Carol-lyh/Jeveration)
- MLX port & quantized weights: [c2p-cmd/jeveration-mlx-port](https://github.com/c2p-cmd/jeveration-mlx-port)
