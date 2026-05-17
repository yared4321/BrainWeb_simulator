import os
import sys
import numpy as np
import pytest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from brainweb_sim.pipeline_utils import PipelineUtils
from brainweb_sim import settings

@pytest.fixture
def dummy_320_slice():
    """Generates a dummy (8, 320, 320) multi-coil slice."""
    return np.ones((8, 320, 320), dtype=np.complex64)

def test_pad_to_fastmri_size_symmetry(dummy_320_slice):
    """Verifies that the padding strictly centers the 320 array within the 640 matrix."""
    print("\n--- TEST: Symmetric Spatial Padding ---")
    print(f"Description: Ensures the input slice ({dummy_320_slice.shape}) is correctly padded to the fastMRI ({settings.FASTMRI_PADDING_SHAPE}) standard symmetrically.")
    
    padded = PipelineUtils.pad_to_fastmri_size(dummy_320_slice)
    
    print(f"Output Shape: {padded.shape}")
    assert padded.shape == (8, 640, 320)
    
    # 640 - 320 = 320. Symmetric means 160 top, 160 bottom.
    # The image data should strictly be between index 160 and 480.
    
    # Check top pad (0 to 159) is entirely zeros
    assert np.all(padded[:, 0:160, :] == 0)
    
    # Check bottom pad (480 to 639) is entirely zeros
    assert np.all(padded[:, 480:, :] == 0)
    
    # Check center (160 to 479) contains the image data (ones)
    assert np.all(padded[:, 160:480, :] == 1)
    
    print("Verification: Symmetric padding successful. Zero artifacts detected.")

def test_generate_coil_maps():
    """Verifies the multi-channel synthetic coil expansion logic."""
    print("\n--- TEST: Multi-Coil Map Generation ---")
    print("Description: Evaluates the creation of birdcage synthetic sensitivity maps.")
    shape = (320, 320)
    n_coils = 8
    maps = PipelineUtils.generate_coil_maps(shape, n_coils)
    
    print(f"Output Maps Shape: {maps.shape}")
    assert maps.shape == (n_coils, *shape)
    assert np.iscomplexobj(maps)
    print("Verification: 8 distinct complex coil sensitivity profiles generated.")

def test_compute_multi_coil_kspace_reversibility(dummy_320_slice):
    """Verifies that the 2D FFT math is perfectly reversible (IFFT returns image)."""
    print("\n--- TEST: K-Space FFT Math Reversibility ---")
    print("Description: Evaluates the mathematical integrity of the 2D FFT and fftshift logic. Ensures an Inverse FFT brings the k-space perfectly back to the spatial domain.")
    
    # We pad the slice so we test the full 640x320 matrix
    padded_slice = PipelineUtils.pad_to_fastmri_size(dummy_320_slice)
    
    # Convert to K-space using our utility
    kspace = PipelineUtils.compute_multi_coil_kspace(padded_slice)
    
    # To reverse it: ifftshift -> ifft2 -> ifftshift
    # (Since we used norm='ortho' on the forward, we must use it on the inverse)
    kspace_shifted = np.fft.ifftshift(kspace, axes=(-2, -1))
    image_recon = np.fft.ifft2(kspace_shifted, axes=(-2, -1), norm="ortho")
    image_final = np.fft.ifftshift(image_recon, axes=(-2, -1))
    
    print(f"Original Shape: {padded_slice.shape}, K-Space Shape: {kspace.shape}, Reconstructed Shape: {image_final.shape}")
    
    # Use isclose due to floating point math during FFT
    np.testing.assert_allclose(padded_slice, image_final, atol=1e-5)
    print("Verification: FFT math is perfectly reversible. Frequency domain mapping holds true.")

def test_add_complex_noise(dummy_320_slice):
    """Verifies that the injected noise changes the original array mathematically."""
    print("\n--- TEST: Complex Noise Injection ---")
    print("Description: Ensures the Gaussian SNR noise logic introduces variance into the signal without crashing.")
    
    noisy = PipelineUtils.add_complex_noise_to_slice(dummy_320_slice, snr=20.0)
    
    assert noisy.shape == dummy_320_slice.shape
    assert np.iscomplexobj(noisy)
    
    # Assert noise actually changed the array (it is no longer exactly 1.0)
    assert not np.array_equal(noisy, dummy_320_slice)
    print("Verification: Noise injected successfully.")
