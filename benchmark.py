"""
Benchmark helpers: runs the team's lulc_change_multiprocessing.py
(sequential vs parallel timing) and parses its printed report.
extract_results() is the original parser from the first version of main.py.
"""
import re

PIXEL_KM2 = 0.0001


def extract_results(output):

    # Extract image dimensions

    scene = re.search(
        r"Scene\s+(\d+)\s+x\s+(\d+)\s*=\s*([\d,]+)\s+pixels",
        output
    )

    if not scene:
        raise ValueError("Could not extract scene dimensions")

    width = int(scene.group(1))
    height = int(scene.group(2))

    total_pixels = width * height

    # Land-cover classes

    classes = {
        "Water": "water",
        "Vegetation": "vegetation",
        "Built-up": "built_up",
        "Bare soil": "bare_soil"
    }

    before = {}
    after = {}
    changes = {}

    for line in output.splitlines():

        match = re.match(
            r"^\s*(Water|Vegetation|Built-up|Bare soil)"
            r"\s+([\d,]+)\s*->\s*([\d,]+)\s*px"
            r"\s*\(\s*([+-]?[\d.]+)\s*km\^2,"
            r"\s*([+-]?[\d.]+)\s*%\s*\)",
            line,
            re.IGNORECASE
        )

        if match:

            name = match.group(1)

            key = classes[name]

            before[key] = int(
                match.group(2).replace(",", "")
            )

            after[key] = int(
                match.group(3).replace(",", "")
            )

            changes[key] = {
                "area_change_km2": float(match.group(4)),
                "growth_percent": float(match.group(5))
            }

    if len(after) != 4:

        raise ValueError(
            "Could not extract all four land-cover classes"
        )

    # Extract filtered land change percentage

    changed = re.search(
        r"after 3x3 filter:\s*([\d,]+)\s*\(([\d.]+)\s*%\)",
        output
    )

    if not changed:

        raise ValueError(
            "Could not extract land change percentage"
        )

    changed_pixels = int(
        changed.group(1).replace(",", "")
    )

    change_percent = float(changed.group(2))

    # Extract mean NDVI change

    ndvi = re.search(
        r"Mean dNDVI:\s*([+-]?[\d.]+)",
        output
    )

    # Extract performance metrics

    def get_number(pattern):

        match = re.search(pattern, output)

        return float(match.group(1)) if match else None

    sequential = get_number(
        r"Sequential\s*:\s*([\d.]+)\s*s"
    )

    parallel = get_number(
        r"Parallel\s*:\s*([\d.]+)\s*s"
    )

    speedup = get_number(
        r"Speedup\s*:\s*([\d.]+)\s*x"
    )

    efficiency = get_number(
        r"Efficiency:\s*([\d.]+)\s*%"
    )

    throughput = get_number(
        r"Throughput\s*:\s*([\d.]+)\s*Mpixel/s"
    )

    # Calculate total area

    total_area = total_pixels * PIXEL_KM2

    # Calculate land-cover distribution

    distribution = {
        key: round(
            after[key] / total_pixels * 100, 2
        )
        for key in after
    }

    return {

        "metrics": {

            "total_area_km2": round(total_area, 4),

            "vegetation_coverage": distribution["vegetation"],

            "built_up_growth": changes["built_up"]["growth_percent"],

            "land_change_detected": change_percent
        },

        "distribution": distribution,

        "land_cover": {

            "before": before,

            "after": after,

            "changes": changes
        },

        "performance": {

            "sequential_seconds": sequential,

            "parallel_seconds": parallel,

            "speedup": speedup,

            "efficiency_percent": efficiency,

            "throughput_mpixel_s": throughput
        },

        "verification": {

            "mean_dndvi": float(ndvi.group(1)) if ndvi else None,

            "changed_pixels": changed_pixels,

            "total_pixels": total_pixels
        }
    }
