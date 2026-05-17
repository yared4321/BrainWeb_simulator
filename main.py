import os
import json
import random
import numpy as np
from pathlib import Path
from scipy.ndimage import convolve

from brainweb_sim import settings
from brainweb_sim.constants import BW_LOOKUP_TABLE
from brainweb_sim.preprocessor import Preprocessor
from brainweb_sim.physics_simulator import PhysicsSimulator
from brainweb_sim.psf_extractor import PSFExtractor
from brainweb_sim.pipeline_utils import PipelineUtils
from brainweb_sim.exporter import Exporter

def get_fastmri_parameters(forced_contrast: str) -> dict:
    """
    Generates stochastic simulation parameters bounded by the defined protocol limits.
    """
    if forced_contrast not in settings.PROTOCOLS:
        raise ValueError(f"Unknown contrast: {forced_contrast}")
        
    ranges = settings.PROTOCOLS[forced_contrast]
    
    tr = random.uniform(*ranges["TR_RANGE"])
    te = random.uniform(*ranges["TE_RANGE"])
    alpha = random.uniform(*ranges["ALPHA_RANGE"])
    
    return {
        'acquisition': forced_contrast,
        'tr': float(tr),
        'te': float(te),
        'alpha': float(alpha),
        'n_coils': random.choice([8, 16, 20]),
        'snr': random.uniform(22.0, 30.0),
        'softening': random.uniform(0.08, 0.12),
        'radius': random.uniform(1.0, 1.3)
    }

def run_synthetic_factory(subject_id_filter: str = None):
    """
    Orchestrates the conversion of masks to full H5 volumes.
    If subject_id_filter is provided, it only processes that specific subject ID.
    """
    input_path = Path(settings.RAW_MASKS_DIR)
    output_path = Path(settings.FINAL_BRAINS_DIR)
    output_path.mkdir(parents=True, exist_ok=True)

    log_file = output_path.parent / "generation_metadata.jsonl"
    
    # 1. Fetch PSF Kernel
    psf_kernel = None
    if settings.EXTRACT_PSF_KERNEL:
        psf_extractor = PSFExtractor()
        psf_kernel = psf_extractor.generate_and_save_psf()

    mask_paths = list(input_path.glob('*.npy'))
    if subject_id_filter:
        mask_paths = [p for p in mask_paths if p.stem == subject_id_filter]
        
    print(f"Found {len(mask_paths)} masks. Starting production...")

    target_contrasts = settings.TARGET_CONTRASTS
    simulator = PhysicsSimulator()

    for mask_file in mask_paths:
        subject_id_from_mask = mask_file.stem
        
        # Check if all contrasts already exist for this subject
        all_contrasts_exist = True
        for contrast in target_contrasts:
            file_name = f"file_brain_{contrast}_{subject_id_from_mask}_{contrast}.h5"
            if not (output_path / file_name).exists():
                all_contrasts_exist = False
                break
                
        if all_contrasts_exist:
            print(f"   [SKIP] All contrasts for {subject_id_from_mask} already exist.")
            continue

        print(f"--- Processing Subject: {subject_id_from_mask} ---")

        # 1. Load and Orient Mask
        mask_data = np.load(mask_file)
        mask_data = Preprocessor.final_axis_correction(mask_data)

        # 2. Extract Tissue Maps
        t1_p, t2_p, pd_p = simulator.generate_physical_maps(mask_data)

        for contrast in target_contrasts:
            patient_id = f"{subject_id_from_mask}_{contrast}"
            file_name = f"file_brain_{contrast}_{patient_id}.h5"
            file_path = output_path / file_name

            if file_path.exists():
                print(f"   [SKIP] {file_name} already exists.")
                continue
            
            # 3. Randomized Scan Configuration
            config = get_fastmri_parameters(forced_contrast=contrast)
            
            # Generate coil maps for this session
            shape_2d = (t1_p.shape[1], t1_p.shape[2])
            coil_maps = PipelineUtils.generate_coil_maps(
                shape=shape_2d, 
                n_coils=config['n_coils'], 
                radius=config['radius'], 
                softening=config['softening']
            )
            
            # Normalize coils
            coil_rss = np.sqrt(np.sum(np.abs(coil_maps)**2, axis=0))
            coil_maps = coil_maps / (coil_rss + 1e-9)

            # 4. Volume Physics Simulation
            full_volume_img = simulator.simulate_mri_signal(
                t1_p, t2_p, pd_p, 
                config['tr'], config['te'], config['alpha'], contrast
            )
            
            # Normalize Bloch output globally across the volume
            v_max = np.percentile(full_volume_img, 99.9)
            full_volume_img = full_volume_img.astype(np.float32) / (v_max + 1e-9)

            num_slices = full_volume_img.shape[0]
            
            # Pre-allocate volume buffers
            volume_kspace = np.zeros((num_slices, config['n_coils'], *settings.FASTMRI_PADDING_SHAPE), dtype=np.complex64)
            volume_target = np.zeros((num_slices, settings.TARGET_SHAPE[1], settings.TARGET_SHAPE[2]), dtype=np.float32)
            volume_t1 = np.zeros((num_slices, *settings.FASTMRI_PADDING_SHAPE), dtype=np.float32)
            volume_t2 = np.zeros((num_slices, *settings.FASTMRI_PADDING_SHAPE), dtype=np.float32)
            volume_pd = np.zeros((num_slices, *settings.FASTMRI_PADDING_SHAPE), dtype=np.float32)
            
            # 5. Slice-by-Slice Processing
            for i in range(num_slices):
                # Apply PSF system blur
                clean_slice = full_volume_img[i]
                if psf_kernel is not None:
                    clean_blurred = convolve(clean_slice, psf_kernel, mode='constant')
                else:
                    clean_blurred = clean_slice

                # Pad Maps
                volume_t1[i] = PipelineUtils.pad_to_fastmri_size(t1_p[i])
                volume_t2[i] = PipelineUtils.pad_to_fastmri_size(t2_p[i])
                volume_pd[i] = PipelineUtils.pad_to_fastmri_size(pd_p[i])

                # Ground Truth (Magnitude of clean blurred image)
                volume_target[i] = np.abs(clean_blurred)
                
                # Encode with Coils and inject Complex Noise
                multi_coil = clean_blurred * coil_maps
                noisy_slice = PipelineUtils.add_complex_noise_to_slice(multi_coil, snr=config['snr'])

                # Final Formatting: Pad -> FFT -> K-space
                padded_noisy = PipelineUtils.pad_to_fastmri_size(noisy_slice)
                volume_kspace[i] = PipelineUtils.compute_multi_coil_kspace(padded_noisy)
            
            # 6. Save to disk
            Exporter.save_as_fastmri_h5(
                volume_kspace=volume_kspace,
                volume_target_rss=volume_target,
                config=config,
                patient_id=patient_id,
                output_path=str(file_path),
                t1_map=volume_t1, 
                t2_map=volume_t2, 
                pd_map=volume_pd
            )
            
            # 7. Log entry
            log_entry = {
                "file_name": file_name,
                "patient_id": patient_id,
                "contrast": contrast,
                "num_slices": int(num_slices),
                "max": float(np.max(volume_target)),
                "norm": float(np.linalg.norm(volume_target)),
                "snr": float(config['snr']),
                "n_coils": int(config['n_coils']),
                "coil_radius": float(config['radius']),
                "coil_softening": float(config['softening']),
                "tr": float(config['tr']),
                "te": float(config['te']),
                "alpha": float(config['alpha']),
            }
            
            with open(log_file, 'a') as f:
                f.write(json.dumps(log_entry) + '\n')

    print("\nProduction complete.")

if __name__ == "__main__":
    run_synthetic_factory()
