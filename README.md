# SCOT

SCOT: Rethinking LLM Decoding from a Token Mass Competition Perspective via Source-Capacitated Optimal Transport (AAAI 2027).

## Core implementation

At each decoding step, it builds a high-probability candidate pool, selects FPS anchors, computes normalized cosine transport costs, runs the source-capacitated transport solver, and retains an adaptive support based on the source marginal. The processor masks excluded logits and leaves retained logits unchanged.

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

For an existing model, `make_scot_processor(model, config)` obtains the input embeddings automatically.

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
