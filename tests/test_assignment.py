from adrank.assignment import assign_arm


def test_assignment_is_stable():
    assert all(assign_arm(u) == assign_arm(u) for u in range(100))


def test_split_is_close_to_even():
    share = sum(assign_arm(u) == "treatment" for u in range(20_000)) / 20_000
    assert 0.48 < share < 0.52


def test_experiments_are_independent():
    a = [assign_arm(u, "exp_a") for u in range(5_000)]
    b = [assign_arm(u, "exp_b") for u in range(5_000)]
    agree = sum(x == y for x, y in zip(a, b)) / 5_000
    assert 0.45 < agree < 0.55
