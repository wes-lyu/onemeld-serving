# OneMeld

OneMeld serves multiple models under one name at `/v1/chat/completions`. Ask it to generate two cat photos, score each for clarity and composition, and recommend one. The client sends one request and gets both images and the comparison back in order.

In the [example profile](examples/onemeld/profile-sglang-48gb.yaml), Qwen3-VL plans the steps, SenseNova generates each image, and Qwen3-VL sees both images before it writes the recommendation. For spoken requests, Qwen3-ASR transcribes the instruction first. The planner decides the steps up front, so a later step can use an earlier result but cannot add an unplanned retry.

Each model runs in a separate worker process. OneMeld loads [SGLang](https://github.com/sgl-project/sglang) or [SGLang-Omni](https://github.com/sgl-project/sglang-omni) inside each worker, so workers can use different Python environments.

## Quick start

Use [uv](https://docs.astral.sh/uv/) and Python 3.12. Run the commands from the repository root.

```bash
git clone https://github.com/wes-lyu/onemeld-serving.git
cd onemeld-serving
uv venv --python 3.12
```

### Check the request flow on CPU

```bash
uv pip install -e ".[test]"
.venv/bin/python -m pytest -q tests/unit_test/test_end_to_end.py
```

The [test](tests/unit_test/test_end_to_end.py) runs the [cat comparison request](examples/onemeld/compare-cats.json) through the HTTP handler and three worker processes. Scripted backends produce two different solid-color images and a fixed comparison without downloading weights. Expect `1 passed`. Run `.venv/bin/python -m pytest -q tests/unit_test` for the full suite.

### Serve real models on a GPU

The example uses Linux and one CUDA GPU with 48 GB of memory. It was tested on a 48 GB RTX 4090. The profile names Hugging Face repositories for the model weights. To reuse local checkpoints, set each backend's `model` to its checkpoint directory before starting the server.

```bash
uv pip install --prerelease=allow -e ".[sglang]" httpx
.venv/bin/onemeld serve --config examples/onemeld/profile-sglang-48gb.yaml \
  --host 127.0.0.1 --port 8897
```

The workers start in profile order on the shared GPU. Qwen3-VL loads FP8 weights and handles planning as well as comparison. Qwen3-ASR warms up on 30 seconds of audio before SenseNova loads its diffusion transformer. SenseNova offloads its encoders and VAE to the CPU. See the [profile comments](examples/onemeld/profile-sglang-48gb.yaml) for the measured memory use.

### Send a request and save the images

In a second terminal at the repository root, check that `/health` reports `healthy` and `/v1/models` lists `onemeld`. The example sends a Mandarin prompt asking for two photos, individual scores and a recommendation.

```bash
curl -fsS http://127.0.0.1:8897/health
curl -fsS http://127.0.0.1:8897/v1/models
curl -fsS http://127.0.0.1:8897/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data-binary @examples/onemeld/compare-cats.json \
  -o response.json
```

Read `message.segments` for the ordered outputs and `message.content` for the combined text. The following command saves the two PNGs as `photo-1.png` and `photo-2.png` and prints the comparison.

```bash
.venv/bin/python - <<'PY'
import base64
import json
from pathlib import Path

message = json.loads(Path("response.json").read_text())["choices"][0]["message"]
images = [part for part in message["segments"] if part["kind"] == "image"]
for number, image in enumerate(images, start=1):
    payload = image["data"]["url"].split(",", 1)[1]
    Path(f"photo-{number}.png").write_bytes(base64.b64decode(payload))
print(message["content"])
PY
```

For streaming, set `"stream": true` and read `choices[0].delta.segment` from the server-sent events. Text also appears in `delta.content`.

## Validate a deployment

Stop the first server and restart it with a trace directory. Traces can contain prompts, model replies and generated media. Keep them local.

```bash
.venv/bin/onemeld serve --config examples/onemeld/profile-sglang-48gb.yaml \
  --port 8897 --trace-dir results/traces
```

On the same host, run the five [cases](examples/onemeld/cases/cases.json) that use text and images. Choose a new output directory for each run.

```bash
.venv/bin/python scripts/run_cases.py --url http://127.0.0.1:8897 \
  --trace-dir results/traces --output results/vision --only F1,F2,F3,F4,F6
```

Inspect `results/vision/summary.json` and each case's `report.json`. For example, F4 checks that both images reached the comparison step and that the answer includes scores for both photos and a recommendation. Review the photos yourself to judge whether the scores are accurate.

### Supply local audio for the four voice cases

Record each instruction in a quiet room and save it under `examples/onemeld/cases/` as a mono, 16 kHz, 16-bit PCM WAV under 30 seconds. The recordings stay local. Use the following prompts or read the corresponding transcripts in [cases.json](examples/onemeld/cases/cases.json).

| File | Instruction |
| --- | --- |
| `F5-instruction.wav` | 为儿童图书馆设计一张海报。先写出视觉设计方案，再生成图片。图片中不要出现文字。 |
| `F7-instruction.wav` | 生成两张猫咪照片，分别按清晰度、主体完整性和构图评分，推荐一张并说明原因。同分优先选清晰度更高的。 |
| `F8-instruction.wav` | Design a poster for a children's library. First write a visual design proposal, then generate the image. Do not include any text in the image. |
| `F9-instruction.wav` | Generate two photos of cats. Score each photo for clarity, subject completeness, and composition, then recommend one and explain why. If the scores are tied, prefer the photo with higher clarity. |

With the traced server running, use `--only F5,F7,F8,F9` to check just the voice cases. To run all nine cases three times, use the following command.

```bash
.venv/bin/python scripts/run_cases.py --trace-dir results/traces \
  --output results/all --repeat 3
```

## Mix serving frameworks

The [mixed profile](examples/onemeld/profile-sglang-omni-asr-48gb.yaml) uses SGLang-Omni for Qwen3-ASR and keeps the other two workers on SGLang. Install the `sglang-omni` extra in the ASR worker's environment. If that environment differs from the server's, set `backends.asr.python` to its Python executable. Keep the [pipeline's](examples/onemeld/sglang-omni-pipeline-qwen3-asr.yaml) `model_path` equal to `backends.asr.model`. Start the server from the repository root so the relative pipeline path resolves.

## Paired benchmark

The [experiment branch](https://github.com/wes-lyu/onemeld-serving/blob/paper-experiments/scripts/run_qwen_agent.py) runs OneMeld and Qwen-Agent 0.0.34 with the same three model workers. The reported run paired six workflows (F1, F2, F3, F4, F6 and F7) over three rounds on one 48 GB RTX 4090, with one active request at a time. Qwen-Agent used the planning rules. F7 used the original Mandarin recording, so a local recording changes that input.

| Metric | OneMeld | Qwen-Agent |
| --- | ---: | ---: |
| Workflows completed | 18/18 | 18/18 |
| Mean input tokens per request | 1,289 | 5,658 |
| Mean output tokens per request | 405 | 416 |
| Median end-to-end latency | 18.45 s | 20.26 s |

Completion measures whether the required steps ran and the requested outputs reached the client. The accuracy of the scores and recommendations in F4 and F7 remains unverified.

## Code and license

- [Composition reference](docs/developer_reference/umm_composition.md) explains plan validation, worker configuration and how to add a backend.
- [Orchestrator](onemeld/orchestrator.py) dispatches steps and publishes results in plan order.
- [Composition](onemeld/composition/) defines the planner prompt, validation and input references.
- [Backends](onemeld/backends/) implement the worker protocol and framework adapters.

OneMeld builds on [SGLang-Omni](https://github.com/sgl-project/sglang-omni/tree/01c037531225b0731577d7e6ef2b20227543a2c4) under the [Apache 2.0 license](LICENSE). This distribution retains the upstream code history and notices, with WAV assets removed from history.
