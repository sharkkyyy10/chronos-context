import json
import re
from pathlib import Path

from chronos_context import report

RESULTS = Path("results")
README = Path("README.md").read_text(encoding="utf-8")


def test_the_readme_shows_the_committed_numbers() -> None:
    assert report.fill(README, RESULTS) == README, "run: chronos-context report"
    assert set(re.findall(r"<!-- table:([a-z-]+) -->", README)) == set(report.TABLES)


def test_duels_count_every_task_and_cache_size() -> None:
    for line in report.duels(RESULTS).splitlines()[2:]:
        assert sum(int(n) for n in line.split("|")[2:5]) == 4 * 5


def test_the_benchmark_has_the_required_baseline_and_ablations_at_every_size() -> None:
    doc = json.loads((RESULTS / "mbb.json").read_text(encoding="utf-8"))
    sizes = {run["method"]: [p["budget"] for p in run["points"]] for run in doc["runs"]}
    needed = [
        "ours",
        "baseline:merge_cam_style",
        "baseline:merge_naive",
        "ablation:no_protection",
        "ablation:no_restore",
    ]
    assert all(sizes[method] == [15, 25, 35, 50, 75, 100] for method in needed)


def test_the_prior_art_of_the_plan_is_linked_in_readme_and_site() -> None:
    site = Path("site/index.html").read_text(encoding="utf-8")
    plan = Path("docs/BUILD_PLAN.md").read_text(encoding="utf-8")
    listed = plan.split("**Closest existing work:**")[1].split("**Positioning:**")[0]
    for name in ("CaM", "KVMerger", "WeightedKV", "ZSMerge", "D2O", "H2O", "StreamingLLM", "ChatCLI"):
        assert name in listed
        assert re.search(rf'<a href="https://[^"]+">{name}</a>', site), name
        assert re.search(rf"\[{name}\]\(https://", README), name
    for page in (site, README):
        assert "docs.litellm.ai/docs/completion/prompt_compression" in page
        assert "no defensible new technique" in page
