"""Plot styling and readable HTML tables for the clustering explorer."""

COLORS = ["#007b79", "#bd4f2d", "#345aaa", "#9850a0", "#6f791d", "#a76816", "#237389", "#705e5a"]
SIZING = {"figure.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False,
          "axes.titleweight": "bold", "axes.labelcolor": "#27404c", "xtick.color": "#334f5c",
          "ytick.color": "#334f5c", "font.family": "DejaVu Sans", "grid.alpha": .18}

def table(rows, *, index=False):
    return '<div class="table-scroll">' + rows.to_html(index=index, escape=True, border=0,
                                                      float_format=lambda x: f"{x:.4g}", na_rep="—") + '</div>'
