import os
import sys
import numpy as np
import pytest

# Add brainweb_sim to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from brainweb_sim.preprocessor import Preprocessor
from brainweb_sim import settings

@pytest.fixture
def dummy_raw_vol():
    """Returns a dummy raw volume of size (181, 217, 181) with discrete classes."""
    # Create a volume with a gradient of classes 0-10
    vol = np.zeros((181, 217, 181), dtype=np.uint8)
    vol[0:50, :, :] = 1
    vol[50:100, :, :] = 2
    vol[100:150, :, :] = 3
    vol[150:, :, :] = 4
    return vol

def test_final_axis_correction(dummy_raw_vol):
    """Test that final_axis_correction flips the volume up/down correctly."""
    print("\n--- TEST: Axis Correction ---")
    print("Description: Verifies that the Preprocessor correctly flips the raw volume upside down.")
    print(f"Input: Raw volume of shape {dummy_raw_vol.shape} with values [1, 2, 3, 4] on the Z axis.")
    preprocessor = Preprocessor()
    corrected = preprocessor.final_axis_correction(dummy_raw_vol)
    
    # np.flipud flips along axis 0. 
    # The original has 1s at the beginning (index 0) and 4s at the end (index 180).
    # The flipped one should have 4s at the beginning and 1s at the end.
    assert corrected[0, 0, 0] == 4
    assert corrected[-1, 0, 0] == 1
    print("Output: Volume successfully flipped (np.flipud). Axes verified.")

def test_resize_volume_preserves_classes(dummy_raw_vol):
    """Test that resize_volume properly scales H and W and preserves integer classes."""
    print("\n--- TEST: Resize Volume (Class Preservation) ---")
    print("Description: Ensures that resizing spatial dimensions strictly uses order=0 interpolation to prevent float corruption of tissue classes.")
    preprocessor = Preprocessor()
    
    # Target is (181, 320, 320) since Z is unchanged by resize_volume natively
    target_h, target_w = settings.TARGET_SHAPE[1], settings.TARGET_SHAPE[2]
    print(f"Input: Volume shape {dummy_raw_vol.shape}, target H={target_h}, W={target_w}")
    
    resized = preprocessor.resize_volume(dummy_raw_vol, target_h=target_h, target_w=target_w, order=0)
    
    assert resized.shape == (181, target_h, target_w)
    
    # Assert that all unique values are exactly the discrete classes from the original
    unique_vals = np.unique(resized)
    expected_vals = np.unique(dummy_raw_vol)
    np.testing.assert_array_equal(unique_vals, expected_vals)
    print(f"Output: Resized to {resized.shape}. Tissue classes precisely preserved: {unique_vals}")

def test_process_mask_full_pipeline(dummy_raw_vol):
    """Test the full mask processing pipeline yields the precise TARGET_SHAPE."""
    print("\n--- TEST: Full Mask Pipeline ---")
    print("Description: Verifies that the entire Preprocessor pipeline executes correctly, yielding the final 3D shape with valid data.")
    preprocessor = Preprocessor()
    print(f"Input: Raw volume shape {dummy_raw_vol.shape}")
    
    final_vol = preprocessor.process_mask(dummy_raw_vol)
    
    # Assert shape is exactly the TARGET_SHAPE
    assert final_vol.shape == settings.TARGET_SHAPE
    
    # Assert it contains only valid integer classes
    unique_vals = np.unique(final_vol)
    assert all(isinstance(v, (int, np.integer)) for v in unique_vals)
    assert max(unique_vals) <= 10
    print(f"Output: Final volume shape is {final_vol.shape}. Max tissue class is {max(unique_vals)}.")
