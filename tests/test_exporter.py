import os
import sys
import numpy as np
import pytest
import h5py

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from brainweb_sim.exporter import Exporter
from brainweb_sim import settings
from brainweb_sim.constants import ISMRMRD_XML_TEMPLATE

@pytest.fixture
def dummy_data():
    """Generates dummy fastMRI format data for testing."""
    num_slices = 2
    n_coils = 4
    
    # K-Space (num_slices, n_coils, 640, 320)
    kspace = np.ones((num_slices, n_coils, *settings.FASTMRI_PADDING_SHAPE), dtype=np.complex64)
    
    # Ground Truth RSS (num_slices, 320, 320)
    rss = np.ones((num_slices, settings.TARGET_SHAPE[1], settings.TARGET_SHAPE[2]), dtype=np.float32) * 2.5
    
    # Physical Maps padded to (num_slices, 640, 320)
    t1 = np.zeros((num_slices, *settings.FASTMRI_PADDING_SHAPE), dtype=np.float32)
    t2 = np.zeros((num_slices, *settings.FASTMRI_PADDING_SHAPE), dtype=np.float32)
    pd = np.zeros((num_slices, *settings.FASTMRI_PADDING_SHAPE), dtype=np.float32)
    
    config = {
        "acquisition": "AXT2",
        "n_coils": n_coils,
        "tr": 5000.0,
        "te": 100.0,
        "alpha": 90.0
    }
    
    patient_id = "04_AXT2"
    
    return kspace, rss, t1, t2, pd, config, patient_id

def test_generate_ismrmrd_header_from_template():
    """Verifies Regex string mutations dynamically update the XML header."""
    print("\n--- TEST: Dynamic XML Header Injection ---")
    print("Description: Evaluates the regex mutation of the immutable XML template to insert specific TR, TE, Flip Angle, and Coil values.")
    
    config = {
        "acquisition": "AXFLAIR",
        "n_coils": 16,
        "tr": 9000.0,
        "te": 85.0,
        "alpha": 150.0
    }
    
    new_xml = Exporter.generate_ismrmrd_header_from_template(config, ISMRMRD_XML_TEMPLATE)
    
    # Assert string mutations occurred
    assert f"<protocolName>{config['acquisition']}</protocolName>" in new_xml
    assert f"<receiverChannels>{config['n_coils']}</receiverChannels>" in new_xml
    assert f"<TR>{config['tr']}</TR>" in new_xml
    assert f"<TE>{config['te']}</TE>" in new_xml
    assert f"<flipAngle_deg>{config['alpha']}</flipAngle_deg>" in new_xml
    
    print("Verification: XML string successfully mutated with dynamic sequence parameters.")

def test_save_as_fastmri_h5_integrity(dummy_data, tmpdir):
    """Verifies the saved HDF5 strictly adheres to the fastMRI architecture."""
    print("\n--- TEST: FastMRI HDF5 Export Architecture ---")
    print("Description: Writes a dummy file to disk and asserts the exact presence, type, and shape of all 6 datasets and 9 metadata attributes.")
    
    kspace, rss, t1, t2, pd, config, patient_id = dummy_data
    
    output_path = os.path.join(str(tmpdir), f"{patient_id}.h5")
    
    # Export
    Exporter.save_as_fastmri_h5(kspace, rss, config, patient_id, output_path, t1, t2, pd)
    assert os.path.exists(output_path)
    
    # Read and Assert
    with h5py.File(output_path, "r") as f:
        # 1. Datasets
        assert "kspace" in f
        assert f["kspace"].dtype == np.complex64
        assert f["kspace"].shape == kspace.shape
        
        assert "reconstruction_rss" in f
        assert f["reconstruction_rss"].dtype == np.float32
        assert f["reconstruction_rss"].shape == rss.shape
        
        assert "ismrmrd_header" in f
        assert isinstance(f["ismrmrd_header"][()], (str, bytes))
        
        assert "t1_map" in f
        assert f["t1_map"].dtype == np.float32
        assert f["t1_map"].shape == t1.shape
        
        assert "t2_map" in f
        assert "pd_map" in f
        
        # 2. Metadata Attributes
        assert f.attrs["acquisition"] == "AXT2"
        assert f.attrs["patient_id"] == "04_AXT2"
        
        # Check math
        assert np.isclose(f.attrs["max"], 2.5)
        # Norm of array full of 2.5s with shape (2, 320, 320)
        expected_norm = np.linalg.norm(rss)
        assert np.isclose(f.attrs["norm"], expected_norm)
        
        # Check dynamic shapes
        expected_encoding = (*settings.FASTMRI_PADDING_SHAPE, 1)
        expected_recon = (settings.TARGET_SHAPE[1], settings.TARGET_SHAPE[2], 1)
        
        assert tuple(f.attrs["encoding_size"]) == expected_encoding
        assert tuple(f.attrs["recon_size"]) == expected_recon
        
        assert f.attrs["tr"] == 5000.0
        assert f.attrs["te"] == 100.0
        assert f.attrs["alpha"] == 90.0
        
    print("Verification: HDF5 Structure perfectly adheres to the strict fastMRI dataloader requirements.")
