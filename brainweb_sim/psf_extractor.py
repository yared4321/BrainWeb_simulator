import os
import numpy as np
from scipy.fft import fft2, ifft2, fftshift
from scipy.ndimage import zoom

from . import settings
from .data_loader import brainweb_dl
from .preprocessor import Preprocessor
from .physics_simulator import PhysicsSimulator

class PSFExtractor:
    """
    Handles the calculation and extraction of the Point Spread Function (PSF) kernel
    by comparing a pristine simulated Subject 00 to the original fastMRI Ground Truth Subject 00.
    """
    
    @staticmethod
    def resize_subject_0_to_match(real_vol: np.ndarray) -> np.ndarray:
        """
        Compresses the original BrainWeb T1 volume to match our target spatial shape.
        """
        curr_z, curr_h, curr_w = real_vol.shape
        target_z, target_h, target_w = settings.TARGET_SHAPE
        slice_avg = settings.SLICE_AVERAGING
        
        zoom_factors = (1.0, target_h / curr_h, target_w / curr_w)
        resampled_xy = zoom(real_vol.astype(np.float32), zoom_factors, order=1)
        
        thick_slices = []
        for i in range(0, resampled_xy.shape[0] - slice_avg + 1, slice_avg):
            if len(thick_slices) >= target_z:
                break
            slice_avg_vol = np.mean(resampled_xy[i:i + slice_avg], axis=0)
            thick_slices.append(slice_avg_vol)
            
        final_vol = np.array(thick_slices)
        
        # Pad Z if necessary
        if final_vol.shape[0] < target_z:
            pad_width = ((0, target_z - final_vol.shape[0]), (0, 0), (0, 0))
            final_vol = np.pad(final_vol, pad_width, mode='constant', constant_values=0)
            
        return final_vol

    @staticmethod
    def extract_psf_kernel(sim_img: np.ndarray, real_img: np.ndarray, 
                           kernel_size: int = 5, epsilon: float = 1e-4) -> np.ndarray:
        """
        Uses 2D Deconvolution to extract the blurring PSF kernel.
        """
        # Normalize
        sim_img = sim_img / (np.max(sim_img) + 1e-8)
        real_img = real_img / (np.max(real_img) + 1e-8)
        
        # Frequency domain
        F_sim = fft2(sim_img)
        F_real = fft2(real_img)
        
        # Deconvolution with stabilization epsilon
        F_kernel = F_real * np.conj(F_sim) / (np.abs(F_sim)**2 + epsilon)
        full_kernel = np.real(fftshift(ifft2(F_kernel)))
        
        # Cropping the center
        h, w = full_kernel.shape
        center_h, center_w = h // 2, w // 2
        half_k = kernel_size // 2
        
        kernel_crop = full_kernel[center_h - half_k : center_h + half_k + 1,
                                  center_w - half_k : center_w + half_k + 1]
        
        # Ensure physical reality (no negative blur energy) and sum to 1
        kernel_crop = np.maximum(kernel_crop, 0)
        kernel_sum = np.sum(kernel_crop)
        if kernel_sum > 0:
            kernel_crop /= kernel_sum
            
        return kernel_crop

    def generate_and_save_psf(self):
        """
        The full workflow: Downloads Subject 00, simulates it, extracts the PSF, and saves it.
        """
        os.makedirs(settings.PSF_KERNEL_DIR, exist_ok=True)
        psf_path = os.path.join(settings.PSF_KERNEL_DIR, "psf_kernel.npy")
        
        # Avoid redundant extraction
        if os.path.exists(psf_path):
            print(f"PSF Kernel already exists at {psf_path}. Skipping extraction.")
            return np.load(psf_path)
            
        print("--- Extracting PSF Kernel from Subject 00 ---")
        
        # 1. Download data (Subject 00 Crisp Mask & T1 Reference)
        mask_00 = brainweb_dl.get_mri(sub_id=0, contrast="crisp")
        gt_t1 = brainweb_dl.get_mri(sub_id=0, contrast="T1")
        
        # 2. Correct Axes
        mask_00 = Preprocessor.final_axis_correction(mask_00)
        gt_t1 = Preprocessor.final_axis_correction(gt_t1)
        
        # 3. Simulate pristine T1 maps directly to TARGET_SHAPE
        simulator = PhysicsSimulator()
        t1_map, t2_map, pd_map = simulator.generate_physical_maps(mask_00)
        
        # Exact Subject 00 parameters from notebook
        t1_tr = 18.0
        t1_te = 10.0
        t1_alpha = 30.0
        sim_image = simulator.simulate_mri_signal(t1_map, t2_map, pd_map, t1_tr, t1_te, t1_alpha, "T1")
        
        # 4. Resize Ground Truth to match target shape
        gt_resized = self.resize_subject_0_to_match(gt_t1)
        
        # 5. Extract kernel from the middle slice
        mid_z = settings.TARGET_SHAPE[0] // 2
        psf_kernel = self.extract_psf_kernel(
            sim_img=sim_image[mid_z],
            real_img=gt_resized[mid_z],
            kernel_size=settings.PSF_KERNEL_SIZE,
            epsilon=settings.PSF_EPSILON
        )
        
        # Save to disk
        np.save(psf_path, psf_kernel)
        print(f"PSF Kernel (Size: {psf_kernel.shape}) generated and saved to {psf_path}.")
        
        return psf_kernel
