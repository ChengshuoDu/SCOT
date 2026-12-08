# SCOT

SCOT: Rethinking LLM Decoding from a Token Mass Competition Perspective via Source-Capacitated Optimal Transport (AAAI 2027).

## Core implementation

`scot_decoding.py` contains the original SCOT core from the submitted code package. The implementation and its default parameters are preserved unchanged.

At each decoding step, it builds a high-probability candidate pool, selects FPS anchors, computes normalized cosine transport costs, runs the source-capacitated transport solver, and retains an adaptive support based on the source marginal. The processor masks excluded logits and leaves retained logits unchanged.

This release contains the core logits processor. Model loading, dataset preparation, evaluation runners, and alternative-anchor ablation implementations are not included.

## Dependencies

- Python 3.10 or later
- PyTorch
- Hugging Face Transformers

## Minimal one-step usage

```python
import torch
from scot_decoding import SCOTConfig, SCOTLogitsProcessor

# Synthetic inputs; replace with a model's input embeddings and raw logits.
embeddings = torch.randn(512, 64)
input_ids = torch.zeros((1, 1), dtype=torch.long)
logits = torch.randn(1, 512)

config = SCOTConfig(selection_temperature=1.0)
processor = SCOTLogitsProcessor(embeddings, config)
filtered_logits = processor(input_ids, logits)
probabilities = torch.softmax(filtered_logits / config.selection_temperature, dim=-1)
next_token = torch.multinomial(probabilities, num_samples=1)
```

For an existing model, `make_scot_processor(model, config)` obtains the input embeddings automatically. Keep input tensors on the appropriate device. Pass raw logits to the processor, and apply the sampling temperature once when sampling from the masked logits. Do not apply additional top-k or top-p truncation if you intend to use the SCOT-selected support alone.

## Default configuration

```python
SCOTConfig(
    selection_temperature=1.0,
    pool_size=256,
    target_size=5,
    c=4.0,
    gamma=0.05,
    outer_iter=4,
    inner_iter=6,
    adaptive_mass=0.6,
)
```

Optional support-size statistics can be enabled with `subset_stats_path` when constructing the processor.

## Source verification

The core file is byte-identical to `scot_code/scot_decoding.py` in the original submitted archive. SHA256:

```text
b0a6f27568974f896f1c2a654f577e7dc8698e92e55840d98c775bd53f9e2c9f
```
