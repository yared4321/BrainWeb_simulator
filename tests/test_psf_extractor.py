import os
import sys
import numpy as np
import pytest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from brainweb_sim.psf_extractor import PSFExtractor
from brainweb_sim import settings

@pytest.fixture
def dummy_2d_images():
    """Generates dummy 2D images for testing the FFT deconvolution math."""
    h, w = 320, 320
    # Create a simple bright square for sim_img
    sim_img = np.zeros((h, w), dtype=np.float32)
    sim_img[100:200, 100:200] = 1.0
    
    # Create a slightly blurred version for real_img
    real_img = np.zeros((h, w), dtype=np.float32)
    # Simulate a blur by making the square slightly wider and softer
    real_img[98:202, 98:202] = 0.8
    real_img[100:200, 100:200] = 1.0
    
    return sim_img, real_img

def test_extract_psf_kernel_math(dummy_2d_images):
    """Verifies that the FFT Deconvolution returns a normalized valid kernel."""
    print("\n--- TEST: PSF Kernel FFT Math ---")
    print("Description: Evaluates the 2D FFT Deconvolution mathematics. Asserts the kernel is correctly cropped, has no negative energy, and sums to exactly 1.0.")
    sim_img, real_img = dummy_2d_images
    kernel_size = 5
    
    extractor = PSFExtractor()
    psf = extractor.extract_psf_kernel(sim_img, real_img, kernel_size=kernel_size)
    
    print(f"Output Kernel Shape: {psf.shape}")
    print(f"Output Kernel Sum: {np.sum(psf):.4f}")
    
    # Assert shape is exactly (kernel_size, kernel_size)
    assert psf.shape == (kernel_size, kernel_size)
    
    # Assert no negative values
    assert np.all(psf >= 0)
    
    # Assert sums to 1.0 (with floating point tolerance)
    assert np.isclose(np.sum(psf), 1.0, atol=1e-5)
    print("Verification: PSF Mathematics are stable and correctly normalized.")

def test_generate_and_save_psf_workflow(mocker, tmpdir):
    """Verifies the end-to-end Subject 00 extraction workflow with mocked network calls."""
    print("\n--- TEST: PSF Workflow Orchestration ---")
    print("Description: Evaluates the complete PSF extraction flow. Mocks the brainweb download to prevent CI bloat, simulates the physics, and ensures the .npy is saved to disk.")
    
    # Override settings to use a temporary directory
    mocker.patch.object(settings, 'PSF_KERNEL_DIR', str(tmpdir))
    
    # Mock brainweb_dl to return a small dummy (181, 217, 181) array
    dummy_vol = np.zeros(settings.INITIAL_SHAPE, dtype=np.uint16)
    dummy_vol[50:100, 50:100, 50:100] = 3 # Some White Matter
    mock_get_mri = mocker.patch('brainweb_sim.psf_extractor.brainweb_dl.get_mri', return_value=dummy_vol)
    
    extractor = PSFExtractor()
    psf = extractor.generate_and_save_psf()
    
    # Verify network was mocked and called for Subject 00
    assert mock_get_mri.call_count == 2 # Crisp and T1
    mock_get_mri.assert_any_call(sub_id=0, contrast="crisp")
    mock_get_mri.assert_any_call(sub_id=0, contrast="T1")
    print("Network mocked successfully. Subject 00 downloaded.")
    
    # Verify file was saved
    expected_path = os.path.join(str(tmpdir), "psf_kernel.npy")
    assert os.path.exists(expected_path)
    print(f"Verified kernel saved at: {expected_path}")
    
    # Verify loading existing skips network
    mock_get_mri.reset_mock()
    psf_loaded = extractor.generate_and_save_psf()
    mock_get_mri.assert_not_called()
    print("Verified that pre-existing kernel triggers cache skip.")
    
    np.testing.assert_array_equal(psf, psf_loaded)
