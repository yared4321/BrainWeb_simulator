import numpy as np
from . import settings

class PipelineUtils:
    """
    Utilities for formatting MRI spatial signals into the fastMRI standard format:
    Coil application, Noise injection, Spatial Padding, and K-space transform.
    """

    @staticmethod
    def pad_to_fastmri_size(multi_coil_image: np.ndarray) -> np.ndarray:
        """
        Pads the complex image to the fastMRI standard size dynamically based on settings.
        Symmetric padding is applied to the height (Readout direction).
        """
        target_h, target_w = settings.FASTMRI_PADDING_SHAPE
        
        if len(multi_coil_image.shape) == 3:
            n_coils, h, w = multi_coil_image.shape
        elif len(multi_coil_image.shape) == 2:
            h, w = multi_coil_image.shape
        else:
            raise ValueError("Input must be 2D or 3D")
            
        pad_h = target_h - h
        if pad_h < 0:
            raise ValueError(f"Image height {h} exceeds target padding height {target_h}.")
            
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        
        if len(multi_coil_image.shape) == 3:
            padding_config = ((0, 0), (pad_top, pad_bottom), (0, 0))
        else:
            padding_config = ((pad_top, pad_bottom), (0, 0))

        padded_image = np.pad(multi_coil_image, padding_config, mode='constant', constant_values=0)
        return padded_image

    @staticmethod
    def compute_multi_coil_kspace(multi_coil_data: np.ndarray) -> np.ndarray:
        """
        Converts complex image-space data to k-space using 2D FFT.
        Applies ortho normalization to adhere to fastMRI energy scaling logic.
        """
        data_shifted = np.fft.ifftshift(multi_coil_data, axes=(-2, -1))
        kspace = np.fft.fft2(data_shifted, axes=(-2, -1), norm="ortho")
        kspace_final = np.fft.fftshift(kspace, axes=(-2, -1))
        
        return kspace_final.astype(np.complex64)

    @staticmethod
    def generate_coil_maps(shape: tuple, n_coils: int = 8, radius: float = 0.9, softening: float = 0.1) -> np.ndarray:
        """
        Generates synthetic birdcage coil sensitivity profiles.
        """
        rows, cols = shape
        y, x = np.ogrid[-1:1:rows*1j, -1:1:cols*1j]
        coil_maps = []
        
        for i in range(n_coils):
            theta = 2 * np.pi * i / n_coils
            coil_y = radius * np.sin(theta)
            coil_x = radius * np.cos(theta)
            
            # Euclidean distance
            dist = np.sqrt((x - coil_x)**2 + (y - coil_y)**2)
            
            # Sensitivity drop-off
            sensitivity = 1 / (dist + softening)**2
            
            # Spatial phase variance
            phase = np.exp(1j * (coil_x * x + coil_y * y))
            
            coil_maps.append(sensitivity * phase)
            
        return np.array(coil_maps, dtype=np.complex64)

    @staticmethod
    def add_complex_noise_to_slice(multi_coil_slice: np.ndarray, snr: float = 25.0) -> np.ndarray:
        """
        Adds independent complex Gaussian noise to each coil channel of a single slice
        based on a target Signal-to-Noise Ratio (SNR).
        """
        magnitude = np.abs(multi_coil_slice)
        threshold = np.max(magnitude) * 0.1
        mask = magnitude > threshold
        
        if np.any(mask):
            avg_signal = np.mean(magnitude[mask])
        else:
            avg_signal = np.mean(magnitude)
            
        # Noise power split between Real and Imaginary
        sigma = avg_signal / (snr * np.sqrt(2))
        
        noise_shape = multi_coil_slice.shape
        noise = (np.random.normal(scale=sigma, size=noise_shape) + 
                 1j * np.random.normal(scale=sigma, size=noise_shape))
        
        return (multi_coil_slice + noise).astype(np.complex64)
