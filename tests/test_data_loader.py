import os
import sys
import numpy as np
import pytest

# Add brainweb_sim to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from brainweb_sim.data_loader import BrainWebDownloader

@pytest.fixture
def temp_masks_dir(tmp_path):
    """Provides a temporary directory for raw masks."""
    return str(tmp_path / "raw_masks")

def test_downloader_creates_directory(temp_masks_dir):
    """Test that the downloader creates the target directory if it doesn't exist."""
    print("\n--- TEST: Downloader Creates Directory ---")
    print("Description: Ensures the BrainWebDownloader initializes its storage directory if it is missing.")
    print(f"Input: Target directory path = {temp_masks_dir}")
    assert not os.path.exists(temp_masks_dir)
    BrainWebDownloader(raw_masks_dir=temp_masks_dir)
    assert os.path.exists(temp_masks_dir)
    print("Output: Directory successfully created.")

def test_downloader_fetches_and_saves(mocker, temp_masks_dir):
    """
    Test that if the .npy file does not exist, the downloader calls 
    brainweb_dl, saves the .npy, and returns the array.
    """
    print("\n--- TEST: Downloader Fetches and Saves ---")
    print("Description: Verifies that if a mask is not cached locally, it is downloaded and saved as a .npy file.")
    downloader = BrainWebDownloader(raw_masks_dir=temp_masks_dir)
    sub_id = 4
    print(f"Input: Subject ID = {sub_id}, Directory = {temp_masks_dir}")
    
    # Mock brainweb_dl.get_mri to prevent actual internet download
    dummy_array = np.zeros((10, 10, 10), dtype=np.uint16)
    mock_get_mri = mocker.patch('brainweb_sim.data_loader.brainweb_dl.get_mri', return_value=dummy_array)
    
    # Call load_subject
    result = downloader.load_subject(sub_id)
    
    # Verify mock was called correctly
    mock_get_mri.assert_called_once_with(sub_id=sub_id, contrast="crisp")
    print("Mock brainweb_dl called successfully.")
    
    # Verify the array is correct
    np.testing.assert_array_equal(result, dummy_array)
    
    # Verify the file was actually saved
    file_path = os.path.join(temp_masks_dir, f"subject_{sub_id:02d}_mask.npy")
    assert os.path.exists(file_path)
    loaded_array = np.load(file_path)
    np.testing.assert_array_equal(loaded_array, dummy_array)
    print(f"Output: File successfully saved to {file_path} and data integrity verified.")

def test_downloader_loads_from_cache(mocker, temp_masks_dir):
    """
    Test that if the .npy file exists, the downloader skips brainweb_dl 
    and loads directly from the local cache.
    """
    print("\n--- TEST: Downloader Loads From Cache ---")
    print("Description: Verifies that if a mask exists locally, the downloader bypasses the network completely and loads from disk.")
    downloader = BrainWebDownloader(raw_masks_dir=temp_masks_dir)
    sub_id = 5
    print(f"Input: Subject ID = {sub_id}, Cache Check Enabled.")
    
    # Pre-populate the cache with a dummy array
    file_path = os.path.join(temp_masks_dir, f"subject_{sub_id:02d}_mask.npy")
    dummy_array = np.ones((10, 10, 10), dtype=np.uint16)
    np.save(file_path, dummy_array)
    print(f"Pre-populated mock cache at: {file_path}")
    
    # Mock brainweb_dl.get_mri to ensure it is NOT called
    mock_get_mri = mocker.patch('brainweb_sim.data_loader.brainweb_dl.get_mri')
    
    # Call load_subject
    result = downloader.load_subject(sub_id)
    
    # Verify mock was never called
    mock_get_mri.assert_not_called()
    print("Network download successfully bypassed.")
    
    # Verify the array returned matches the cached one
    np.testing.assert_array_equal(result, dummy_array)
    print("Output: Cached data loaded successfully with perfect integrity.")
