"""Pixel-space Linf attacks; inputs are RGB float tensors in [0,1]."""
import torch
from torch.nn import functional as F


def attack(logits_fn, x, targets, epsilon=0.03, steps=1, step_size=None, generator=None):
    if not 0 <= epsilon <= 1 or steps < 1:
        raise ValueError("Invalid attack budget")
    original = x.detach()
    if original.min() < 0 or original.max() > 1:
        raise ValueError("Attack expects unnormalized [0,1] images")
    if steps == 1:
        adversarial = original.clone()
        step_size = epsilon
    else:
        delta = torch.rand(original.shape, device=x.device, generator=generator) * (2 * epsilon) - epsilon
        adversarial = (original + delta).clamp(0, 1)
        step_size = step_size if step_size is not None else epsilon / 4
    for _ in range(steps):
        adversarial = adversarial.detach().requires_grad_(True)
        loss = F.cross_entropy(logits_fn(adversarial), targets)
        gradient, = torch.autograd.grad(loss, adversarial)
        adversarial = adversarial.detach() + step_size * gradient.sign()
        adversarial = torch.maximum(torch.minimum(adversarial, original + epsilon), original - epsilon).clamp(0, 1)
    return adversarial.detach()
