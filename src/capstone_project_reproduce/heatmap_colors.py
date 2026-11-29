"""Shared numeric heatmap colors."""

from matplotlib.colors import LinearSegmentedColormap


BLUE = "#285799"
LIGHT_PURPLE = "#e8dcfa"
RED = "#d7191c"

SIGNED_HEATMAP = LinearSegmentedColormap.from_list(
    "blue_lavender_red", [BLUE, LIGHT_PURPLE, RED], N=257
)
NONNEGATIVE_HEATMAP = LinearSegmentedColormap.from_list(
    "lavender_red", [LIGHT_PURPLE, RED], N=257
)


def profile_heatmap(limit: float) -> LinearSegmentedColormap:
    """Keep the colors at -1, 0 and +1 while displaying a wider scale."""
    anchors = [
        (-limit, "#152c59"), (-1, BLUE), (0, LIGHT_PURPLE),
        (1, RED), (limit, "#790015"),
    ]
    return LinearSegmentedColormap.from_list(
        "extended_blue_lavender_red",
        [((value + limit) / (2 * limit), color) for value, color in anchors],
        N=4097,
    )
