# Omni-LLM

Give a language model capabilities it lacks. Your LLM handles the conversation and selects a tool. A specialist generates the image, video, 3D mesh, mask, depth map or audio. Use the same runtime from Python or from **Omni-LLM Studio**, the included local chat interface.

**The planner and each specialist are independently replaceable.** Our reference configuration pairs Gemma 4 with FLUX, Wan, TRELLIS, F5-TTS and other local models. You can keep any of those choices. This is inference-time composition: the planner and specialists keep their own weights.

## Use it in a Python project

Install from GitHub with Python 3.11 or newer. The distribution is named `omni-llm` and the Python import is `omni_llm`.

```bash
python -m pip install "omni-llm @ git+https://github.com/peytontolbert/omni-llm.git"
```

Point the planner at a running service that implements `POST /v1/chat/completions` with JSON-object response mode. Supply the name of a model your server actually serves.

```python
import os
from omni_llm import ChatCompletionsPlanner, OmniLLM

runtime = OmniLLM(planner=ChatCompletionsPlanner(
    base_url="http://127.0.0.1:8000/v1",
    model=os.environ["LLM_MODEL"],
))
plan = runtime.plan("Generate an image of a wooden violin on a workbench.")
if plan.mode == "image":
    artifacts = runtime.generate("image", plan.prompt, output_dir="outputs/violin-01")
    print(artifacts[0].path)
```

This example needs a configured image specialist. The base install supplies routing and the Python API. Install weights and dependencies for the capabilities you use, or supply your own adapters. A planner sees conversation text and input-role names. An external planner endpoint receives that text. An explicit call to `generate` skips planning.

## Replace one model

Pass `specialists={"image": Specialist("My image model", render)}` to `OmniLLM`. The same pattern works for speech, mesh generation and the other capability IDs. A render function receives the prompt, named input paths (plus reference transcript text for speech), a new output directory, and a seed. It writes files there and returns `Artifact(path, label, kind)` objects. For example, an image uses kind `image`, a WAV uses `audio`, and a GLB uses `mesh`. Use `file` for arrays and other downloadable data.

The [working adapter example](examples/custom_runtime.py) assigns Z-Image Turbo to the primary image tool and uses a configurable chat endpoint for planning. Its remaining capabilities use the reference workers. For a planner with a different API, pass a callable accepting a list of role/content messages and returning a dictionary with `mode`, `prompt`, `reply` and boolean `use_image`.

Call a tool directly when your application already knows the task:

```python
artifacts = runtime.generate("speech", "Welcome to the studio.",
    inputs={"audio": "reference.wav", "transcript": "Words in the recording."},
    output_dir="outputs/greeting-01", seed=42)
```

Use a fresh output path per call. Image-conditioned video dispatches to `far`; text-to-video uses `video`. The combined `maps` capability uses `metric` and `normal`, or you can replace `maps` outright. Custom adapters run in the calling process and control their own dependencies and device placement. Bundled workers run in isolated subprocesses.

## Run the studio

For the [reference setup](docs/reference.md), clone the repository and run:

```bash
python -m pip install ".[studio,models,gemma]"
omni-studio --install-viewer
omni-models list
omni-models fetch planner
omni-studio
```

Open **http://127.0.0.1:7878/**. Install individual media models from the reference catalog and their inference dependencies before using those tools. The 3D viewer installation uses npm. To use explicit tools alone, install the `studio` extra and run `omni-studio --tools-only`.

To launch the same interface with your choices, expose a no-argument factory in an importable Python module. It must return an `OmniLLM` instance. For the included example, set `LLM_BASE_URL`, `LLM_MODEL` and `IMAGE_CHECKPOINT` and run this from the repository root with the studio and adapter dependencies installed:

```bash
PYTHONPATH=examples OMNI_FACTORY=custom_runtime:create omni-studio
```

The studio uses your factory for automatic routing, explicit tool selections and multi-step jobs. A custom planner lets you omit the Gemma extra and checkpoint. `omni-models` manages the bundled reference catalog. Your adapters manage their own checkpoints.

## Repository layout

| Directory | Contents |
| --- | --- |
| `src/omni_llm/` | Importable runtime, planner interface, artifact and specialist contracts |
| `src/omni_llm/reference/` | Bundled Gemma planner and media inference workers |
| `src/omni_llm/catalog/` | Pinned reference model files and download sizes |
| `src/omni_llm/studio/` | Local HTTP app, chat UI and 3D viewer |
| `examples/`, `docs/`, `tests/` | Adapter example, reference setup and regression tests |
