from bridgegnn import config


def test_load_has_required_sections():
    cfg = config.load()
    assert cfg["task"]["horizon_months"] == 12
    assert cfg["windows"]["primary_lookback"] == 1095
    assert set(cfg["task"]["primary_targets"]) == {"cardiometabolic", "cancer_hematologic", "mental_health"}


def test_p1_outputs_path_is_absolute():
    assert config.p1_outputs(config.load()).is_absolute()


def test_post_hoc_runs_are_listed_experiments():
    import yaml

    cfg = config.load()
    ids = {e["id"] for e in yaml.safe_load((config.REPO_ROOT / "config" / "experiments.yaml").read_text())["experiments"]}
    post_hoc = cfg["eval"]["post_hoc_runs"]
    assert {"D1-empty-gat", "D1-empty-gcn"} <= set(post_hoc) <= ids
    pairs = [tuple(p) for p in cfg["eval"]["paired_runs"]]
    assert ("D1-empty-gat", "G-gat") in pairs and ("D1-empty-gcn", "G-gcn") in pairs
