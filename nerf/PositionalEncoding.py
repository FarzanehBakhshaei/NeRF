import torch
import math

class PositionalEncoder:
    """ Turns each coordinate p into (p, sin(pi * p * 2^0), cos(pi * p * 2^0), ..., 
    sin(pi * p * 2^(L-1)), cos(pi * p * 2^(L-1)))"""

    def __init__(self, L, device):
        self.frequencies = 2 ** torch.arange(L, device=device) * math.pi 

    def forward(self, points):
        """ Multiply every coordinate by every frequency """
        p = points[..., None] # keep existing dimensions and insert a new dimension of size 1
        p_freq = p * self.frequencies #[[0.5],  * [π, 2π, 4π] = [[0.5·π, 0.5·2π, 0.5·4π]
                                      # [1.0]]                  [1.0·π, 1.0·2π, 1.0·4π]]
        encoded = torch.cat([torch.sin(p_freq), torch.cos(p_freq)], dim=-1)
        encoded = encoded.flatten(-2)
        return torch.cat([points, encoded], dim=-1) # [points, encoded]