import numpy as np
from scipy.ndimage import zoom
from . import settings
from .constants import BW_LOOKUP_TABLE

class PhysicsSimulator:
    """
    Handles the physical mapping of tissues and Bloch equation simulations.
    """

    @staticmethod
    def generate_physical_maps(mask_vol: np.ndarray) -> tuple:
        """
        Generates continuous T1, T2, and PD physical parameter maps using a 
        Partial Volume approach for sub-voxel accuracy.
        
        Args:
            mask_vol: The raw discrete 3D mask.
            
        Returns:
            Tuple of (T1 map, T2 map, PD map) arrays with settings.TARGET_SHAPE.
        """
        # 1. Standardize the BrainWeb scaling artifact (the '455 fix')
        unique_vals = np.unique(mask_vol)
        nonzero_vals = unique_vals[unique_vals > 0]
        scale = nonzero_vals[0] if len(nonzero_vals) > 0 else 1
        std_mask = np.round(mask_vol / scale).astype(int)

        # 2. Extract configuration
        target_z, target_h, target_w = settings.TARGET_SHAPE
        slice_avg = settings.SLICE_AVERAGING
        curr_z, curr_h, curr_w = std_mask.shape

        # We will store the final physical maps here
        final_t1 = np.zeros(settings.TARGET_SHAPE, dtype=np.float32)
        final_t2 = np.zeros(settings.TARGET_SHAPE, dtype=np.float32)
        final_pd = np.zeros(settings.TARGET_SHAPE, dtype=np.float32)

        # Calculate spatial zoom factors (ignoring Z for now)
        zoom_factors = (1.0, target_h / curr_h, target_w / curr_w)

        labels = sorted(BW_LOOKUP_TABLE.keys())
        for lab in labels:
            if lab == 0: 
                continue # Skip background
            
            # Binary mask for this specific tissue class
            tissue_mask = (std_mask == lab).astype(np.float32)
            
            # Resample X-Y continuously to create partial volume fractions
            resampled = zoom(tissue_mask, zoom_factors, order=1)
            
            # Aggregate slices along Z-axis dynamically
            thick_slices = []
            # Step through the Z-axis by SLICE_AVERAGING, ensuring we don't exceed target_z slices
            for i in range(0, resampled.shape[0] - slice_avg + 1, slice_avg):
                if len(thick_slices) >= target_z:
                    break
                slice_avg_vol = np.mean(resampled[i:i + slice_avg], axis=0)
                thick_slices.append(slice_avg_vol)
                
            prob_map = np.array(thick_slices) # Final Partial Volume map for this tissue
            
            # If the generated Z slices are less than target_z due to source shape limitations, pad it
            if prob_map.shape[0] < target_z:
                pad_width = ((0, target_z - prob_map.shape[0]), (0, 0), (0, 0))
                prob_map = np.pad(prob_map, pad_width, mode='constant', constant_values=0)
            
            # Add this tissue's physical contribution (Linear Superposition)
            final_t1 += prob_map * BW_LOOKUP_TABLE[lab]['t1']
            final_t2 += prob_map * BW_LOOKUP_TABLE[lab]['t2']
            final_pd += prob_map * BW_LOOKUP_TABLE[lab]['pd']

        return final_t1, final_t2, final_pd

    @staticmethod
    def simulate_mri_signal(t1_map: np.ndarray, t2_map: np.ndarray, pd_map: np.ndarray, 
                            tr: float, te: float, alpha_deg: float, contrast_flag: str) -> np.ndarray:
        """
        Applies direct Bloch equations to the physical maps to simulate MRI signals.
        
        Args:
            t1_map, t2_map, pd_map: Continuous physical parameter maps.
            tr: Repetition Time (ms)
            te: Echo Time (ms)
            alpha_deg: Flip angle (degrees)
            contrast_flag: "T1", "T2", "PD", or "FLAIR" to select physics logic.
            
        Returns:
            Normalized 12-bit uint16 simulated MRI signal.
        """
        # 1. Standardize inputs to high precision
        T1 = t1_map.astype(np.float64)
        T2 = t2_map.astype(np.float64)
        PD = pd_map.astype(np.float64)
        alpha_rad = np.radians(alpha_deg)
        
        # 2. Define Tissue Mask (Prevents 'Zero Division' math errors on background)
        mask = T1 > 0
        signal = np.zeros_like(T1, dtype=np.float64)
        
        # 3. Contrast-Specific Physics Logic
        with np.errstate(divide='ignore', invalid='ignore'):
            E1 = np.exp(-tr / T1[mask])
            E2 = np.exp(-te / T2[mask])
            
            flag = contrast_flag.upper()
            
            if "T1" in flag:
                # Spoiled Gradient Echo (FLASH) logic
                num = (1 - E1) * np.sin(alpha_rad)
                den = 1 - (np.cos(alpha_rad) * E1)
                signal[mask] = PD[mask] * (num / (den + 1e-10)) * E2
                
            elif any(c in flag for c in ["T2", "PD", "FLAIR"]):
                # Spin Echo logic
                alpha_effect = np.power(np.sin(alpha_rad / 2), 3)
                signal[mask] = PD[mask] * (1 - E1) * E2 ** alpha_effect

        # 4. Robust Normalization (12-bit dynamic range clamp)
        final_image = np.nan_to_num(signal)
        
        if np.max(final_image) > 0:
            # Scale to 12-bit (0-4095) using the 99.9th percentile for robust contrast
            norm_val = np.percentile(final_image[mask], 99.9)
            # Add epsilon to prevent division by zero edge cases
            final_image = (final_image / (norm_val + 1e-12)) * 4095
            final_image = np.clip(final_image, 0, 4095)
            
        return final_image.astype(np.uint16)
