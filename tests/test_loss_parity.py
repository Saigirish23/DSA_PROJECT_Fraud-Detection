import torch

from src.train import AsymmetricFocalLoss


def test_softmax_sigmoid_logit_difference_parity():
    torch.manual_seed(42)
    logits = torch.randn(512, 2, dtype=torch.float64) * 5.0

    softmax_probs = torch.softmax(logits, dim=-1)
    z = logits[:, 1] - logits[:, 0]
    sigmoid_pos = torch.sigmoid(z)
    sigmoid_neg = torch.sigmoid(-z)

    torch.testing.assert_close(softmax_probs[:, 1], sigmoid_pos, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(softmax_probs[:, 0], sigmoid_neg, atol=1e-12, rtol=1e-12)


def test_asymmetric_focal_loss_shift_invariance():
    torch.manual_seed(42)
    logits = torch.randn(128, 2, dtype=torch.float32)
    targets = torch.randint(0, 2, (128,))
    shift = torch.randn(128, 1, dtype=torch.float32) * 10.0

    loss_fn = AsymmetricFocalLoss(gamma_pos=1.0, gamma_neg=4.0, clip=0.05)
    loss_a = loss_fn(logits, targets)
    loss_b = loss_fn(logits + shift, targets)

    torch.testing.assert_close(loss_a, loss_b, atol=1e-5, rtol=1e-5)


def test_asymmetric_focal_loss_gradient_flows_to_both_logits():
    logits = torch.tensor([[1.2, -0.4], [-0.8, 1.5]], dtype=torch.float32, requires_grad=True)
    targets = torch.tensor([1, 0])

    loss_fn = AsymmetricFocalLoss(gamma_pos=1.0, gamma_neg=4.0, clip=0.05)
    loss = loss_fn(logits, targets)
    loss.backward()

    assert logits.grad is not None
    # Opposite-sign gradients on logit 0 and logit 1 (sum to ~0 per sample)
    torch.testing.assert_close(logits.grad[:, 0], -logits.grad[:, 1], atol=1e-6, rtol=1e-6)
