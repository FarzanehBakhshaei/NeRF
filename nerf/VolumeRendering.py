import torch

class VolumeRenderer:
    def __init__(self, near=2.0, far=6.0, num_samples=64, device="mps"):
        """The paper uses near=2, far=6, and from near to far paper took 64 points along each ray. 
        From visualize camera I know that cameras are at 4.03 from center."""
        self.near = near
        self.far = far
        self.num_samples = num_samples
        self.t_values = torch.linspace(near, far, num_samples, device=device)
        deltas = self.t_values[1:] - self.t_values[:-1] #t[1:]: drops the first value. t[:-1]:drops the last value.
        self.deltas = torch.cat([deltas, torch.tensor([1e10], device= device)]) # torch.cat([[2, 2], [1e10]]) = [2, 2, 1e10]

    def sample_points(self, rays_origin, rays_direction): # each (N, 3)
        """Samples 3D points along each ray"""
        points =  self.t_values[:, None] * rays_direction[:, None, :] + rays_origin[:, None, :]
        return points   # (N, 64, 3)

    def compute_alphas(self, density):
        """Computes alpha for each sample: how much light is stopped there"""
        density = density.squeeze(-1) #squeeze(-1) removes the last dimension when its size is 1. density:[[[0], [1], [5]]] -> density.squeeze(-1):[[0, 1, 5]]
        alphas = 1 - torch.exp(-density * self.deltas)
        return alphas

    def compute_transmittance(self, alphas):
        """Computes transmittance for each sample: how much light reaches it"""
        cumprod = torch.cumprod((1-alphas), dim=-1) # cumprod is cumulative product. dim=-1 multiplies along the last dimension, which is the 64 samples for each ray.
        n_ones = torch.ones(alphas.shape[0], 1, device=alphas.device) #one 1 for each rays. alphas.shape[0] is N, the number of rays. Shape (N, 64), so index 0 -> N
        transmittance = torch.cat([n_ones, cumprod[:, :-1]], dim=-1) # drop the last cumprod and put 1 in front of all N lists
        return transmittance

    def compute_pixel_colors(self, rgb, density):
        """Computes the pixel color of each ray: sum of the sample colors, each multiplied by its weight (transmittance * alpha)"""
        alphas = self.compute_alphas(density)
        transmittance = self.compute_transmittance(alphas)
        weights = transmittance * alphas
        pixel_colors = (weights[..., None] * rgb).sum(dim=-2) # weights[..., None]: # keep existing dimensions and insert a new dimension of size 1. -> (N, 64, 1) -> sum(d=-2) adds alongs dimension -2 which is 64 samples -> (N, 3) one color per ray
        return pixel_colors

    

    