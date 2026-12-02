# GG-DBT

**Gradient-Guided Dual-Branch Transformer for ocean temperature downscaling**

GG-DBT reconstructs vertical ocean temperature profiles from surface observations and a climatological temperature profile. The accompanying study applies the model to downscaling three-dimensional temperature fields in the Northwestern Pacific from 1° to 0.25°. Each forward pass produces one profile per sample. Applying the model across grid points yields a three-dimensional field.

[Version history](CHANGELOG.md) · [Model source](model.py)

## Model

The surface branch projects all surface and contextual features at a grid point into a single token. The profile branch embeds each climatological temperature value as a depth token, encodes the sequence, and averages the encoded tokens over depth. The regression head concatenates both branch outputs with the original depth-ordered profile. A second connection adds that profile to an intermediate regression output.

The gradient guidance in the study is a training loss that emphasizes layers with strong vertical temperature gradients. Version 0.1.0 provides the network architecture. Reproducing the study also requires the training objective, preprocessing pipeline, data and trained weights.

## Input and output

| Tensor | Default shape | Meaning |
| --- | --- | --- |
| `surface_vars` | `(B, 7)` | Surface and contextual features for each sample |
| `profile_mean` | `(B, 31)` | Climatological temperatures in a consistent depth order |
| Model output | `(B, 31)` | Reconstructed temperatures in the same depth order |

Here `B` is the batch size. The default configuration uses three Transformer encoder layers per branch, six attention heads, a 66-dimensional embedding and a regression head with hidden width 256. When adapting the model to a different depth grid, set `profile_input_dim` and `out_dim` to the same number of levels so the profile skip connection remains aligned.

## Quick start

Run the following Python code from the repository root. It uses synthetic inputs and randomly initialized weights to check the model interface.

```python
import torch
from model import DualBranchTransformer

model = DualBranchTransformer().eval()
surface_vars = torch.randn(4, 7)
profile_mean = torch.randn(4, 31)

with torch.inference_mode():
    temperature = model(surface_vars, profile_mean)

print(temperature.shape)  # torch.Size([4, 31])
```

## Related manuscript

*A Gradient-Guided Dual-Branch Transformer for Downscaling Three-Dimensional Ocean Temperature Fields in the Northwestern Pacific Using Satellite Observations.*
