"""Run the documented targeted follow-ups after the primary Phase 2 screen."""

import json

from threadpoolctl import threadpool_limits

from src.clustering.experiments import _path, _write
from src.clustering.kmeans_batch import CONFIG2, Study
from src.clustering.phase2_figures import render
from src.clustering.phase2_stability import stability
from src.preprocessing.clustering.population import fingerprint


CONFIG = CONFIG2.with_name("phase2_followup.json")


def main():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    detailed = {tuple(pair) for pair in config["detailed"]}
    with threadpool_limits(limits=2):
        study = Study()
        study.versions["file_sha256"][_path(CONFIG)] = fingerprint(CONFIG)
        runs = {}
        for name, counts in config["comparisons"].items():
            for k in counts:
                runs[name, k] = study.run(name, k, stage="shared_5000_confirmation", n=5000, detailed=(name, k) in detailed)
        summaries = [stability(study, name, k, runs[name, k]) for name, k in config["stability"]]
        study.summary()
        candidates = [runs[tuple(pair)] for pair in config["stability"]]
        baseline = runs["mixed", 4]
        render(study.output, baseline, candidates)
        shortlist = study.output / "followup_results.json"
        if not shortlist.exists():
            _write(shortlist, {"rationale": config["rationale"], "detailed": [runs[tuple(pair)] for pair in config["detailed"]],
                               "stability": summaries})


if __name__ == "__main__":
    main()
