import os
import numpy as np
import brainweb_dl
from . import settings

class BrainWebDownloader:
    """
    Handles downloading and caching of BrainWeb MRI discrete tissue masks.
    Adheres strictly to the single-copy caching policy defined in Phase 1.
    """
    def __init__(self, raw_masks_dir: str = settings.RAW_MASKS_DIR):
        self.raw_masks_dir = raw_masks_dir
        if not os.path.exists(self.raw_masks_dir):
            os.makedirs(self.raw_masks_dir)

    def load_subject(self, sub_id: int) -> np.ndarray:
        """
        Loads the crisp mask for a given subject.
        If the file exists locally as a .npy, it is loaded directly.
        Otherwise, it is downloaded via brainweb_dl, saved as .npy, and returned.
        
        Args:
            sub_id (int): The subject ID (e.g., 4, 5, 20).
            
        Returns:
            np.ndarray: The discrete tissue mask.
        """
        file_path = os.path.join(self.raw_masks_dir, f"subject_{sub_id:02d}_mask.npy")
        
        if os.path.exists(file_path):
            print(f"[BrainWebDownloader] Loading subject {sub_id} from local cache: {file_path}")
            return np.load(file_path)
            
        print(f"[BrainWebDownloader] Downloading subject {sub_id} via brainweb_dl...")
        # Download the mask
        mask = brainweb_dl.get_mri(sub_id=sub_id, contrast="crisp")
        
        # Save explicitly as .npy
        np.save(file_path, mask)
        print(f"[BrainWebDownloader] Saved subject {sub_id} to local cache: {file_path}")
        
        return mask
