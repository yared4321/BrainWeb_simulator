import os
import sys
import numpy as np
import pytest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from main import run_synthetic_factory
from brainweb_sim import settings

def test_run_synthetic_factory_integration(mocker, tmpdir):
    """Verifies the mass-production factory integration logic."""
    print("\n--- TEST: Factory Orchestrator Integration ---")
    print("Description: Evaluates the main pipeline loop. Mocks HDF5 disk writes to prevent CI bloat. Asserts that the orchestrator loops over all contrasts, logs metadata, and aborts correctly if a file already exists.")
    
    # 1. Setup mock directories
    mock_raw_dir = tmpdir.mkdir("raw_masks")
    mock_final_dir = tmpdir.mkdir("final_brains")
    
    mocker.patch.object(settings, 'RAW_MASKS_DIR', str(mock_raw_dir))
    mocker.patch.object(settings, 'FINAL_BRAINS_DIR', str(mock_final_dir))
    
    # 2. Create a dummy mask file so the glob finds something
    dummy_mask = np.zeros(settings.INITIAL_SHAPE, dtype=np.uint16)
    np.save(os.path.join(str(mock_raw_dir), "04.npy"), dummy_mask)
    
    # 3. Mock the heavy operations so the test runs instantly
    # We do NOT want to actually run the physics sim or write HDF5s
    mocker.patch('main.get_fastmri_parameters', side_effect=lambda forced_contrast: {
        'acquisition': forced_contrast,
        'tr': 1000.0, 'te': 10.0, 'alpha': 90.0,
        'n_coils': 8, 'snr': 25.0, 'softening': 0.1, 'radius': 1.0
    })
    mocker.patch('main.PhysicsSimulator.generate_physical_maps', return_value=(
        np.zeros(settings.TARGET_SHAPE), np.zeros(settings.TARGET_SHAPE), np.zeros(settings.TARGET_SHAPE)
    ))
    mocker.patch('main.PhysicsSimulator.simulate_mri_signal', return_value=np.zeros(settings.TARGET_SHAPE))
    mocker.patch('main.PSFExtractor.generate_and_save_psf', return_value=None)
    mocker.patch('main.PipelineUtils.compute_multi_coil_kspace', return_value=np.zeros((8, 640, 320), dtype=np.complex64))
    mocker.patch('main.PipelineUtils.add_complex_noise_to_slice', return_value=np.zeros((8, 320, 320), dtype=np.complex64))
    mocker.patch('main.PipelineUtils.generate_coil_maps', return_value=np.zeros((8, 320, 320), dtype=np.complex64))
    mock_save = mocker.patch('main.Exporter.save_as_fastmri_h5')
    
    # Run pipeline
    run_synthetic_factory()
    
    # Assert save was called exactly 4 times (for the 4 contrasts)
    assert mock_save.call_count == 4
    
    # Verify JSON log was created
    log_path = os.path.join(os.path.dirname(str(mock_final_dir)), "generation_metadata.jsonl")
    assert os.path.exists(log_path)
    
    with open(log_path, 'r') as f:
        lines = f.readlines()
        assert len(lines) == 4
        assert "FLAIR" in lines[0] or "FLAIR" in lines[1] or "FLAIR" in lines[2] or "FLAIR" in lines[3]
    
    print("Verification: Factory looped over 4 contrasts and wrote JSON logs successfully.")
    
    # 4. Test Skip Logic
    # We will create fake empty files to pretend the files already exist
    for contrast in ['T1', 'T1PRE', 'T2', 'FLAIR']:
        file_name = f"file_brain_{contrast}_04_{contrast}.h5"
        open(os.path.join(str(mock_final_dir), file_name), 'w').close()
        
    mock_save.reset_mock()
    
    # Rerun pipeline
    run_synthetic_factory()
    
    # Since files exist, save should NOT be called
    assert mock_save.call_count == 0
    print("Verification: Redundant execution prevention (skip logic) works flawlessly.")
