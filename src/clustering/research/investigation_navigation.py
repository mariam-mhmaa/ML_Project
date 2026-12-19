"""Add the supplementary link without rebuilding approved charts or payloads."""
from src.clustering.common import write_result
from src.preprocessing.clustering.population import ROOT


def add_supplementary_navigation(dashboard):
    marker = 'id="supplementary-review"'
    if marker in dashboard:
        return dashboard
    if "</nav>" not in dashboard:
        raise ValueError("The approved dashboard has no navigation block")
    link = (' · <a id="supplementary-review" href="../final_investigation/index.html">'
            'Supplementary investigation</a></nav>')
    return dashboard.replace("</nav>", link, 1)


def main():
    path = ROOT / "outputs/clustering/completion/index.html"
    # Preserve the existing HTML line endings as well as its embedded payload.
    dashboard = add_supplementary_navigation(path.read_bytes().decode("utf-8"))
    write_result(path, lambda output: output.write(dashboard))


if __name__ == "__main__":
    main()
