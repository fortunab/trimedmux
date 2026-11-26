import torch
import numpy as np
import pandas as pd
import pytest
from torch import nn

from trimed_mux.attacks import attack
from trimed_mux.data import grouped_split
from trimed_mux.federated import weighted_average, dirichlet_partition, iid_partition, state_bytes
from trimed_mux.models import RoutedBank
from trimed_mux.objectives import classification_metrics, distillation_loss


def test_macro_metrics_use_one_vs_rest_and_count_wrong_domain_as_error():
    result = classification_metrics([0, 0, 1, 1], [0, -1, 1, 0], 2)
    assert result["accuracy"] == 0.5
    assert result["sensitivity"] == 0.5
    assert result["specificity"] == 0.75
    assert np.isclose(result["macro_f1"], (0.5 + 2/3)/2)


def test_group_split_never_separates_related_crops():
    frame = pd.DataFrame([{"group": f"{label}:{g}", "label": label}
                          for label in range(3) for g in range(20) for _ in range(3)])
    frame["split"] = grouped_split(frame, seed=2027)
    assert frame.groupby("group").split.nunique().max() == 1
    assert frame.groupby(["label", "split"]).size().min() > 0
    assert grouped_split(frame, seed=2027).equals(frame.split)


def test_fedavg_uses_sample_counts_and_exact_payload_accounting():
    states = [{"w": torch.tensor([1., 3.])}, {"w": torch.tensor([5., 7.])}]
    result = weighted_average(states, [1, 3])
    torch.testing.assert_close(result["w"], torch.tensor([4., 6.]))
    assert state_bytes(result) == 8
    with pytest.raises(ValueError):
        weighted_average(states, [0, 3])


def test_dirichlet_partition_is_complete_disjoint_and_group_preserving():
    labels = np.repeat(np.arange(3), 60)
    groups = np.repeat(np.arange(90), 2)
    parts = dirichlet_partition(labels, groups, 5, 0.3, 2027)
    assert sorted(np.concatenate(parts).tolist()) == list(range(180))
    owners = {}
    for client, part in enumerate(parts):
        for group in groups[part]:
            assert owners.setdefault(group, client) == client


def test_iid_control_balances_class_groups_without_changing_the_examples():
    labels = np.repeat(np.arange(3), 100)
    groups = np.arange(300)
    parts = iid_partition(labels, groups, 5, 2027)
    assert sorted(np.concatenate(parts).tolist()) == list(range(300))
    assert all(np.bincount(labels[p]).tolist() == [20, 20, 20] for p in parts)


def test_distillation_has_teacher_to_student_direction_and_no_teacher_gradient():
    teacher = torch.tensor([[3., -1., 0.]], requires_grad=True)
    student = torch.tensor([[-1., 2., 1.]], requires_grad=True)
    temperature = 3.
    target = (teacher.detach()/temperature).softmax(1)
    expected = (target * (target.log() - (student/temperature).log_softmax(1))).sum() * temperature**2
    actual = distillation_loss(student, teacher, temperature)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert teacher.grad is None and student.grad is not None


@pytest.mark.parametrize("steps", [1, 10])
def test_attack_obeys_pixel_box_and_linf_constraint_and_raises_linear_loss(steps):
    x = torch.full((4, 3, 4, 4), 0.5)
    fn = lambda value: torch.stack((value.flatten(1).sum(1), -value.flatten(1).sum(1)), 1)
    y = torch.zeros(4, dtype=torch.long)
    adv = attack(fn, x, y, 0.03, steps, 0.0075, torch.Generator().manual_seed(7))
    assert adv.min() >= 0 and adv.max() <= 1
    assert float((adv-x).abs().max()) <= 0.030001
    assert torch.nn.functional.cross_entropy(fn(adv), y) >= torch.nn.functional.cross_entropy(fn(x), y)


class FixedRouter(nn.Module):
    def forward(self, x):
        return torch.tensor([[0., 10., 0.]]).expand(len(x), -1)


class CountingExpert(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.classes, self.calls = classes, 0

    def forward(self, x):
        self.calls += len(x)
        return torch.zeros(len(x), self.classes)


def test_hard_routing_skips_unselected_experts_and_dense_distribution_normalizes():
    experts = [CountingExpert(c) for c in (8, 5, 4)]
    bank = RoutedBank(FixedRouter(), experts)
    x = torch.rand(3, 3, 8, 8)
    domain, label = bank(x)
    assert [e.calls for e in experts] == [0, 3, 0]
    assert domain.tolist() == [1, 1, 1]
    assert label.tolist() == [0, 0, 0]
    joint = bank.joint_log_probs(x)
    assert joint.shape == (3, 17)
    torch.testing.assert_close(joint.exp().sum(1), torch.ones(3))
