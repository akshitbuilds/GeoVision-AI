
import numpy as np

from verification import verify_change

# Create a small test satellite image
shape = (10, 10)

old_bands = {
    "B03": np.full(shape, 2000, dtype=np.float32),
    "B04": np.full(shape, 1000, dtype=np.float32),
    "B08": np.full(shape, 5000, dtype=np.float32),
    "B11": np.full(shape, 1500, dtype=np.float32),
}

# Present image initially identical to old image
new_bands = {
    name: arr.copy()
    for name, arr in old_bands.items()
}

# Simulate vegetation loss in a few pixels
new_bands["B04"][2:5, 2:5] = 3000
new_bands["B08"][2:5, 2:5] = 3500

# Run verification
result = verify_change(old_bands, new_bands)

print("\n===== GEOVISION AI TEST =====")

print("\nAnalysis Summary:")
for key, value in result["summary"].items():
    print(f"{key}: {value}")

print("\nTransition Matrix:")
print(result["transition_matrix"])

print("\nConfidence Map:")
print(result["confidence_map"])

print("\nTest completed successfully!")
