import torch
import torch.nn as nn
from .basic_blocks import Linear
from einops import rearrange, reduce

class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        '''
        Construct the RMSNorm module. This function should accept the following parameters:
            d_model: int Hidden dimension of the model
            eps: float = 1e-5 Epsilon value for numerical stability
            device: torch.device | None = None Device to store the parameters on
            dtype: torch.dtype | None = None Data type of the parameters
        '''
        super().__init__()
        self.eps = eps
        self.d_model = d_model
        self.weights = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''Process an input tensor of shape (batch_size, sequence_length, d_model) and return a tensor of the same shape.'''
        in_dtype = x.dtype      #use full precision to maintain stability
        x = x.to(torch.float32)

        rms = torch.sqrt(reduce(torch.square(x), "b n d -> b n 1", "mean") + self.eps)
        result = x * self.weights  / rms

        return result.to(in_dtype)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dtype=None, device=None):
        super().__init__()
        self.w1 = Linear(d_model, d_ff, dtype=dtype, device=device)
        self.w2 = Linear(d_ff, d_model, dtype=dtype, device=device)
        self.w3 = Linear(d_model, d_ff, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2.forward(SiLU(self.w1.forward(x)) * self.w3.forward(x))

def SiLU(in_features: torch.Tensor) -> torch.Tensor:
    return in_features * torch.sigmoid(in_features)