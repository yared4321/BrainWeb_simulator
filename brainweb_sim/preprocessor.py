import numpy as np
from scipy.ndimage import zoom
from . import settings

class Preprocessor:
    """
    Handles spatial manipulation of the BrainWeb volume:
    1. Axis correction
    2. Resizing (Zooming)
    """

    @staticmethod
    def final_axis_correction(raw_vol: np.ndarray) -> np.ndarray:
        """
        Corrects the axis orientation.
        RAW STATE: Axial-Down, Coronal-Down, Sagittal-UpsideDown/Nose-Right
        """
        vol = raw_vol
        vol = np.flipud(vol)
        return vol

    @staticmethod
    def resize_volume(vol: np.ndarray, target_h: int = 320, target_w: int = 320, order: int = 0) -> np.ndarray:
        """
        Resizes the volume to the target height and width using scipy.ndimage.zoom.
        Uses order=0 (nearest neighbor) by default to preserve discrete integer mask values.
        """
        curr_z, curr_h, curr_w = vol.shape
        zoom_factors = (1.0, target_h / curr_h, target_w / curr_w)
        
        # We use order=0 for discrete masks so we don't introduce fractional tissue classes.
        # If this is used on continuous parameter maps later, order=3 can be passed.
        resized_vol = zoom(vol, zoom_factors, order=order)
        return resized_vol

    def process_mask(self, raw_vol: np.ndarray) -> np.ndarray:
        """
        Full pipeline to process the discrete crisp mask.
        Note: Z-axis slice selection/averaging must be handled carefully. 
        For now, this applies the exact requested axis correction and resizing.
        """
        vol = self.final_axis_correction(raw_vol)
        vol = self.resize_volume(vol, target_h=settings.TARGET_SHAPE[1], target_w=settings.TARGET_SHAPE[2], order=0)
        
        # Assuming we need to truncate or select exactly TARGET_SHAPE[0] (36) slices.
        # If the volume has 181 slices, we'll take the middle 36 slices, or step through them.
        # Based on the user's feedback, we are applying the zoom, but Z was left at 1.0.
        # We will truncate Z to match TARGET_SHAPE[0] strictly for the mask.
        # (Averaging 5 slices of a discrete mask would corrupt the integer classes).
        
        curr_z = vol.shape[0]
        target_z = settings.TARGET_SHAPE[0]
        
        if curr_z > target_z:
            # Take the center target_z slices
            start_z = (curr_z - target_z) // 2
            vol = vol[start_z:start_z + target_z]
            
        return vol
