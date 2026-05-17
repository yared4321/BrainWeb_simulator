import os
import sys
from pathlib import Path

# Add brainweb_sim root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from brainweb_sim import settings
from brainweb_sim.data_loader import BrainWebDownloader
from main import run_synthetic_factory

def ensure_subject_downloaded(sub_id: int):
    print(f"Ensuring Subject {sub_id:02d} is downloaded...")
    downloader = BrainWebDownloader()
    downloader.load_subject(sub_id)

def generate_data(psf_enabled: bool, output_dir: str):
    print(f"\n{'='*50}\nStarting Generation (PSF Enabled: {psf_enabled})\n{'='*50}")
    
    # Dynamically override settings
    settings.EXTRACT_PSF_KERNEL = psf_enabled
    settings.FINAL_BRAINS_DIR = output_dir
    
    # Create the output dir and the dedicated images sub-directory
    os.makedirs(output_dir, exist_ok=True)
    images_dir = os.path.join(output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    
    # 1. Run Pipeline
    run_synthetic_factory(subject_id_filter="subject_05_mask")

if __name__ == "__main__":
    subject_id = 5
    ensure_subject_downloaded(subject_id)
    
    # Run With PSF
    generate_data(psf_enabled=True, output_dir=os.path.join(PROJECT_ROOT, "validation", "with_PSF"))
    
    # Run Without PSF
    generate_data(psf_enabled=False, output_dir=os.path.join(PROJECT_ROOT, "validation", "without_PSF"))
    
    print("\nPhase 6 Validation Data Generation Completed!")
