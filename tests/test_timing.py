from t4det.timing import rotated, tflops, time_ms


def test_rotation_visits_every_position():
    names = ["a", "b", "c"]
    firsts = [rotated(names, r)[0] for r in range(3)]
    assert sorted(firsts) == names
    assert rotated(names, 3) == names


def test_rotation_of_empty_list():
    assert rotated([], 2) == []


def test_tflops():
    assert tflops(1000, 1000, 1000, 1.0) == 2.0


def test_time_ms_on_cpu():
    ms = time_ms(lambda: sum(range(1000)), iters=5, warmup=1, cuda=False)
    assert ms >= 0
