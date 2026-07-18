import torch
import torch.nn as nn
import numpy as np


def b_spline_basis(x, grid, k=3):
    x = x.unsqueeze(-1)
    g = grid.unsqueeze(0)
    bases = ((x >= g[:, :-1]) & (x < g[:, 1:])).float()
    for p in range(1, k + 1):
        n_b = bases.shape[1] - 1
        dl = g[0, p:n_b+p] - g[0, :n_b]
        dr = g[0, p+1:n_b+p+1] - g[0, 1:n_b+1]
        cl = torch.where(dl.unsqueeze(0) > 1e-8, (x - g[0, :n_b].unsqueeze(0)) / dl.unsqueeze(0), torch.zeros_like(x))
        cr = torch.where(dr.unsqueeze(0) > 1e-8, (g[0, p+1:n_b+p+1].unsqueeze(0) - x) / dr.unsqueeze(0), torch.zeros_like(x))
        bases = cl * bases[:, :n_b] + cr * bases[:, 1:n_b+1]
    return bases


class ScaledSilu(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class KANLayer(nn.Module):
    def __init__(self, n_in, n_out, grid=8, k=3):
        super().__init__()
        self.n_in, self.n_out, self.grid, self.k = n_in, n_out, grid, k
        gp = torch.linspace(-1, 1, grid + 2 * k + 1)
        self.register_buffer('grid_points', gp)
        self.c_spline = nn.Parameter(torch.zeros(n_out, n_in, grid + k))
        nn.init.normal_(self.c_spline, mean=0.0, std=0.1)
        self.w_base = nn.Parameter(torch.randn(n_out, n_in) * 0.1)
        self.w_spline = nn.Parameter(torch.randn(n_out, n_in) * 0.1)
        self.silu = ScaledSilu()
        self.norm_mean = nn.Parameter(torch.zeros(n_in), requires_grad=False)
        self.norm_std = nn.Parameter(torch.ones(n_in), requires_grad=False)

    def normalize(self, x):
        return (x - self.norm_mean) / (self.norm_std + 1e-8)

    def set_normalization(self, x):
        self.norm_mean.data = x.mean(dim=0)
        self.norm_std.data = x.std(dim=0) + 1e-8

    def forward(self, x):
        x_norm = self.normalize(x)
        base_out = self.silu(x_norm)
        basis_list = [b_spline_basis(x_norm[:, i], self.grid_points, self.k).unsqueeze(1)
                      for i in range(self.n_in)]
        spline_basis = torch.cat(basis_list, dim=1)
        spline_per_in = torch.einsum('oig,bij->boi', self.c_spline, spline_basis)
        spline_weighted = (spline_per_in * self.w_spline.unsqueeze(0)).sum(dim=-1)
        base_contrib = (base_out.unsqueeze(1) * self.w_base.unsqueeze(0)).sum(dim=-1)
        return base_contrib + spline_weighted


class KAN(nn.Module):
    def __init__(self, width, grid=8, k=3):
        super().__init__()
        self.width = width
        self.layers = nn.ModuleList([KANLayer(width[i], width[i+1], grid, k)
                                      for i in range(len(width) - 1)])
        self.norms = nn.ModuleList([
            nn.LayerNorm(width[i+1]) for i in range(len(width) - 2)
        ])

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self.norms[i](x)
        return torch.sigmoid(x)

    def set_normalization(self, x):
        self.layers[0].set_normalization(x)

    def get_phi_first_layer(self, x, feature_idx, n_points=200):
        means = x.mean(dim=0).unsqueeze(0)
        fmin, fmax = x[:, feature_idx].min().item(), x[:, feature_idx].max().item()
        x_range = torch.linspace(fmin, fmax, n_points)
        phi_values = torch.zeros(n_points)
        with torch.no_grad():
            for i in range(n_points):
                xi = means.clone()
                xi[0, feature_idx] = x_range[i]
                h = self.layers[0](xi)
                phi_values[i] = h.sum().item()
        return x_range.numpy(), phi_values.numpy()

    def get_pred_vs_feature(self, x, feature_idx, n_points=200):
        """Возвращает вероятность CVD (полный проход сети) при изменении одного признака."""
        means = x.mean(dim=0).unsqueeze(0)
        fmin, fmax = x[:, feature_idx].min().item(), x[:, feature_idx].max().item()
        x_range = torch.linspace(fmin, fmax, n_points)
        pred_values = torch.zeros(n_points)
        with torch.no_grad():
            for i in range(n_points):
                xi = means.clone()
                xi[0, feature_idx] = x_range[i]
                output = self(xi)
                pred_values[i] = torch.sigmoid(output).item()
        return x_range.numpy(), pred_values.numpy()
