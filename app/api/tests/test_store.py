from breakhis_api.store import ResultStore


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_results_expire_after_the_ttl():
    clock = Clock()
    store = ResultStore(ttl_seconds=1800, max_items=10, clock=clock)
    store.put({"id": "a"})
    clock.now = 1799
    assert store.get("a") == {"id": "a"}
    clock.now = 1800
    assert store.get("a") is None


def test_oldest_results_are_evicted_beyond_the_cap():
    store = ResultStore(ttl_seconds=1800, max_items=2, clock=Clock())
    for key in "abc":
        store.put({"id": key})
    assert store.get("a") is None and store.get("b") and store.get("c")


def test_keep_dir_receives_json_only_when_configured(tmp_path):
    ResultStore(1800, 2, keep_dir=None).put({"id": "x"})
    assert list(tmp_path.iterdir()) == []
    ResultStore(1800, 2, keep_dir=tmp_path / "kept").put({"id": "y"})
    assert (tmp_path / "kept/y.json").read_text() == '{"id": "y"}'
