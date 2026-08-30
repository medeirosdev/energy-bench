# energy-bench

Reproducible energy measurement for local LLM inference.

Quantizing a model's weights saves memory. Whether it saves *energy* — and by
how much — depends on the model, the task, and how long the generation runs;
sometimes an INT4 model spends **more** energy than the BF16 one. `energy-bench`
measures that, reliably, and recommends the configuration that spends the least
energy without giving up quality.

The measurement core is the harness from a study that measured inference energy
on an L40S at a coefficient of variation of **0.83%**: the NVML accumulated-energy
counter, an idle-power baseline subtracted from every reading, and the NVML
handle matched to the GPU by UUID so a co-tenant's job on a shared node is never
measured.

> **Status: alpha.** The API may still move. The `transformers` backend is the
> only one implemented so far.

## Install

```sh
pip install energy-bench                     # core: measurement only
pip install "energy-bench[transformers]"      # + the transformers backend
pip install "energy-bench[transformers,bnb]"  # + bitsandbytes, for int4 / int8
pip install "energy-bench[datasets]"          # + build tasks from Hugging Face
```

`nvidia-ml-py` is the one hard dependency; everything else is an optional extra.

## Measure one configuration

```python
from energy_bench import measure, MeasureConfig, prepare_task
from energy_bench.backends.transformers import TransformersBackend

task = prepare_task("mmlu", n=150)  # 150 frozen examples, seeded

with TransformersBackend("Qwen/Qwen3-8B", precision="int4") as backend:
    report = measure(backend, task, MeasureConfig(reps=3), progress=print)

report.energy_j_net_mean      # mean net energy over the reps, in joules
report.energy_cv              # std / mean -- the reproducibility check
report.energy_per_out_tok_mj
report.accuracy
report.save("qwen3-8b_int4_mmlu.json")
```

## Sweep configurations and get a recommendation

```python
from energy_bench import sweep, recommend, SweepPoint, MeasureConfig
from energy_bench.backends.transformers import TransformersBackend

def make_backend(point):
    return TransformersBackend("Qwen/Qwen3-8B", precision=point.precision)

report = sweep(
    make_backend, task,
    [
        SweepPoint("bf16"),
        SweepPoint("int4"),
        SweepPoint("int4", max_new_tokens=8, label="int4+cap8"),
    ],
    MeasureConfig(reps=3),
    on_error="skip",   # a config that fails on this model is recorded, not fatal
)

report.matrix()               # energy and quality, one row per cell
report.deltas("bf16")         # energy saving and accuracy change vs bf16

rec = recommend(report, baseline="bf16", max_quality_drop=0.02)
rec.chosen                    # e.g. "int4"
rec.reason                    # why
```

## Adding a backend

A backend loads one model and generates text; it does no energy bookkeeping.
Subclass `energy_bench.backends.base.Backend` and implement `generate`,
`vram_bytes` and `device_uuid`. Then check it:

```python
from energy_bench.backends import assert_backend_contract

def test_my_backend():
    assert_backend_contract(lambda: MyBackend("a-tiny-model"))
```

## How the measurement works, and what it can't do

- **Energy** is the delta of NVML's accumulated-energy counter across the timed
  block (millijoule resolution). GPUs without that counter (pre-Volta, some MIG)
  fall back to integrating sampled power, and the reading says so.
- **Idle power** is measured with the model resident but not running, then
  `idle_w * duration` is subtracted from every reading. If the idle estimate is
  high the net energy can come out slightly negative — that is real noise, not
  clamped.
- **The GPU is matched by UUID**, so the meter never reads a neighbouring job's
  card. If no match is found it falls back to device 0 and warns.
- Tokens and scores are deterministic under greedy decoding, so only energy,
  power, duration and temperature vary across reps; their spread is the error
  bar.
- One hardware, one quantization method at a time. Numbers do not transfer
  across GPUs or runtimes.

## License

Apache-2.0.
