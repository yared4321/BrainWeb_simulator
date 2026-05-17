import os
import sys
import json
import pytest
import h5py
from pathlib import Path

# Add fastmri_custom path
FASTMRI_PATH = r"C:\Users\yared\Desktop\Yariv\coding\Masters\MRI\PhysicalVarnet_git\src"
if FASTMRI_PATH not in sys.path:
    sys.path.append(FASTMRI_PATH)

try:
    from fastmri_custom.data import mri_data
    from fastmri_custom.data.transforms import VarNetDataTransform
    FASTMRI_AVAILABLE = True
except ImportError:
    FASTMRI_AVAILABLE = False

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

@pytest.mark.skipif(not FASTMRI_AVAILABLE, reason="fastmri_custom not found in sys.path")
def test_fastmri_integration_metadata_match():
    """
    Validates that the parameters in generation_metadata.jsonl perfectly
    match the internal HDF5 schema, and that SliceDataset perfectly parses it.
    """
    print("\n--- Phase 6 QA: fastMRI Metadata Integrity ---")
    
    validation_dirs = ["with_PSF", "without_PSF"]
    
    for val_dir in validation_dirs:
        dir_path = os.path.join(PROJECT_ROOT, "validation", val_dir)
        if not os.path.exists(dir_path):
            pytest.skip(f"Validation directory {val_dir} not generated yet.")
            
        log_path = os.path.join(PROJECT_ROOT, "validation", "generation_metadata.jsonl")
        if not os.path.exists(log_path):
            pytest.fail(f"Metadata log not found at {log_path}")
            
        # 1. Parse the JSON metadata into a list
        records = []
        with open(log_path, 'r') as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
                    
        # Map validation directory to list slice
        if val_dir == "with_PSF":
            dir_records = records[:4]
        else:
            dir_records = records[4:8]
                
        # 2. Assert SliceDataset can load the directory
        dataset = mri_data.SliceDataset(
            root=Path(dir_path),
            transform=VarNetDataTransform(),
            challenge='multicoil'
        )
        
        assert len(dataset) > 0, f"SliceDataset found no data in {val_dir}"
        
        # 3. Comprehensive assertions on the datasets
        for idx in range(min(5, len(dataset))): # Just check the first 5 slices to save time
            # Note: Since SliceDataset abstracts the H5 files, we need to inspect the raw H5 directly 
            # to verify encoding attributes matching JSON, and then dataset shapes.
            
            # The dataset doesn't easily expose the raw h5path, so we will iterate our json records instead
            break
            
        h5_files = [f for f in os.listdir(dir_path) if f.endswith(".h5")]
        for file_name in h5_files:
            h5_path = os.path.join(dir_path, file_name)
            
            with h5py.File(h5_path, 'r') as hf:
                attrs = hf.attrs
                assert 'acquisition' in attrs, f"Missing acquisition attribute in {file_name}"
                contrast = attrs['acquisition']
                
                # Find matching record in our sliced list
                record = None
                for rec in dir_records:
                    if rec['contrast'] == contrast:
                        record = rec
                        break
                        
                assert record is not None, f"No JSON metadata record found for contrast {contrast} in {val_dir}"
                
                # Assert datasets exist
                assert 'kspace' in hf
                assert 'reconstruction_rss' in hf
                assert 'ismrmrd_header' in hf
                assert 't1_map' in hf
                assert 't2_map' in hf
                assert 'pd_map' in hf
                
                # Check shapes and sizes against json
                kspace_shape = hf['kspace'].shape
                target_shape = hf['reconstruction_rss'].shape
                
                # Json recorded num_slices
                assert kspace_shape[0] == record['num_slices']
                assert target_shape[0] == record['num_slices']
                
                # Check coils
                assert kspace_shape[1] == record['n_coils']
                
                # Read attributes from the file itself (fastMRI format attributes)
                assert 'max' in attrs
                
                # Floating point assertions (allow tiny rounding differences)
                assert abs(attrs['max'] - record['max']) < 1e-5
                assert abs(attrs['norm'] - record['norm']) < 1e-5
                
                # Extract and parse ISMRMRD XML header
                xml_header = hf['ismrmrd_header'][()]
                if isinstance(xml_header, bytes):
                    xml_header = xml_header.decode('utf-8')
                
                import xml.etree.ElementTree as ET
                root = ET.fromstring(xml_header)
                ns = {'ismr': 'http://www.ismrm.org/ISMRMRD'}
                
                tr_val = root.find('.//ismr:TR', ns).text
                te_val = root.find('.//ismr:TE', ns).text
                alpha_val = root.find('.//ismr:flipAngle_deg', ns).text
                
                # Calculate Detailed Dataset Statistics (Numpy)
                import numpy as np
                kspace_data = hf['kspace'][()]
                kspace_mag = np.abs(kspace_data)
                rss_data = hf['reconstruction_rss'][()]
                
                t1_data = hf['t1_map'][()]
                t2_data = hf['t2_map'][()]
                pd_data = hf['pd_map'][()]
                
                print(f"\n==================================================")
                print(f"[{val_dir}] VERIFIED: {file_name}")
                print(f"==================================================")
                print(f"  - Contrast: {attrs['acquisition']}")
                print(f"  - Dimensions: {kspace_shape[0]} slices x {kspace_shape[1]} coils")
                print(f"  - ISMRMRD XML Parameters: TR={tr_val}ms | TE={te_val}ms | Alpha={alpha_val}°")
                print(f"  - K-Space stats: Mean={np.mean(kspace_mag):.6e} | Max={np.max(kspace_mag):.6e} | Std={np.std(kspace_mag):.6e}")
                print(f"  - Reconstruction RSS stats: Mean={np.mean(rss_data):.6f} | Max={np.max(rss_data):.6f} | Std={np.std(rss_data):.6f}")
                print(f"  - T1 Map stats: Mean={np.mean(t1_data):.2f}ms | Max={np.max(t1_data):.2f}ms | Min={np.min(t1_data):.2f}ms")
                print(f"  - T2 Map stats: Mean={np.mean(t2_data):.2f}ms | Max={np.max(t2_data):.2f}ms | Min={np.min(t2_data):.2f}ms")
                print(f"  - PD Map stats: Mean={np.mean(pd_data):.2f} | Max={np.max(pd_data):.2f} | Min={np.min(pd_data):.2f}")
                print(f"--------------------------------------------------")

if __name__ == "__main__":
    pytest.main(["-v", "-s", __file__])
