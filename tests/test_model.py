import torch

from riqa.model import dense121_mcs


def test_forward_five_heads_and_backward():
    model = dense121_mcs(n_class=3, pretrained=False)
    x = torch.randn(2, 3, 64, 64)
    outputs = model(x, x.clone(), x.clone())
    assert len(outputs) == 5
    for head in outputs:
        assert head.shape == (2, 3)
        # sigmoid heads -> probabilities in [0, 1]
        assert head.min().item() >= 0.0 and head.max().item() <= 1.0

    outputs[4].sum().backward()  # fused head is differentiable end-to-end
    grads = [p.grad is not None for p in model.parameters() if p.requires_grad]
    assert any(grads)
