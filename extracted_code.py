import brainweb_dl
from brainweb_dl import get_mri
import os
import pathlib
import numpy as np
import glob
import matplotlib.pyplot as plt
from scipy.ndimage import zoom

from scipy.fft import fft2, ifft2, fftshift
from scipy.ndimage import convolve
import random

import h5py
import re




=====

import psutil
print(f"Memory available: {psutil.virtual_memory().available / 1e9:.2f} GB")

=====

# Create a local directory for your sorted data
DATA_DIR = "./brainweb_raw"
os.makedirs(DATA_DIR, exist_ok=True)

# The specific 20 subjects provided by BrainWeb
SUBJECTS = [4, 5, 6, 18, 20, 38, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54]

def download_data():
    print("--- Starting BrainWeb Download ---")

    # 1. Download Subject 00 (Sanity Check Data)
    print("Downloading Subject 00 (Atlas)...")
    # 'crisp' is the tissue label mask (0-11)
    get_mri(sub_id=0, contrast="crisp") 
    # Standard pre-simulated volumes for verification
    get_mri(sub_id=0, contrast="T1")
    get_mri(sub_id=0, contrast="T2")
    get_mri(sub_id=0, contrast="PD")

    # 2. Download the 20 Subjects (Training Data)
    for sub in SUBJECTS:
        print(f"Downloading Subject {sub:02d} Discrete Mask...")
        # This downloads the 3D tissue label map
        # brainweb-dl automatically caches files in ~/.cache/brainweb
        mask = get_mri(sub_id=sub, contrast="crisp")
        
        # Save a copy as a .npy file in our local folder for easy access
        save_path = os.path.join(DATA_DIR, f"subject_{sub:02d}_mask.npy")
        np.save(save_path, mask)

    print(f"\nSUCCESS: All files downloaded and cached.")
    print(f"Discrete masks for training are saved as .npy files in: {DATA_DIR}")




=====

download_data()

=====

import numpy as np
import matplotlib.pyplot as plt
import os

=====

def final_axis_correction(raw_vol):
    vol = raw_vol
    # 1. RAW STATE: Axial-Down, Coronal-Down, Sagittal-UpsideDown/Nose-Right
    # vol = np.flip(raw_vol,axis =(2))
    vol = np.flipud(vol)

    return vol


=====


# Load and processe(v
raw_data = np.load("./brainweb_raw/subject_04_mask.npy")
mask = final_axis_correction(raw_data)
# mask = raw_data
# --- DIRECT VISUALIZATION (No extra code) ---
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
mid_z, mid_y, mid_x = np.array(mask.shape) // 2

# AXIAL: Slice through Dimension 0
axes[0].imshow(mask[150, :, :], cmap='tab20')
axes[0].set_title("Axial (Nose Up)")

# SAGITTAL: Slice through Dimension 2
axes[2].imshow(mask[:, :, mid_x], cmap='tab20')
axes[2].set_title("Sagittal (Top Up)")

# CORONAL: Slice through Dimension 1
axes[1].imshow(mask[:, 100, :], cmap='tab20')
axes[1].set_title("Coronal (Top Up)")


plt.tight_layout()
plt.show()

print(f"Standardized Shape: {mask.shape}")

=====

# T1, T2 in milliseconds | PD as relative percentage (0.0 to 1.0)
# Values based on BrainWeb standard 1.5T simulation parameters
BW_LOOKUP_TABLE = {
    0:  {'name': 'Background',      't1': 0,    't2': 0,   'pd': 0.0},
    1:  {'name': 'CSF',             't1': 2569, 't2': 329, 'pd': 1.0},
    2:  {'name': 'Grey Matter',     't1': 833,  't2': 83,  'pd': 0.86},
    3:  {'name': 'White Matter',    't1': 500,  't2': 70,  'pd': 0.77},
    4:  {'name': 'Fat',             't1': 350,  't2': 70,  'pd': 1.0},
    5:  {'name': 'Muscle/Skin',     't1': 900,  't2': 47,  'pd': 1.0},
    6:  {'name': 'Skin',            't1': 2569, 't2': 329, 'pd': 1.0},
    7:  {'name': 'Skull',           't1': 0,    't2': 0,   'pd': 0.0},
    8:  {'name': 'Blood Vessels',   't1': 1350, 't2': 285, 'pd': 1.0},
    9:  {'name': 'Connective/Dura', 't1': 2569, 't2': 329, 'pd': 1.0},
    10: {'name': 'Bone Marrow',     't1': 500,  't2': 70,  'pd': 1.0},
}

=====

def generate_physical_maps(mask, lut):

    unique_vals = np.unique(mask)
    nonzero_vals = unique_vals[unique_vals > 0]
    
    if len(nonzero_vals) > 0:
        scale = nonzero_vals[0] # Usually 455
        standardized_mask = np.round(mask / scale).astype(int)
    else:
        standardized_mask = mask.astype(int)
    # Initialize empty 3D arrays with the same shape as the mask
    t1_map = np.zeros(mask.shape, dtype=np.float32)
    t2_map = np.zeros(mask.shape, dtype=np.float32)
    pd_map = np.zeros(mask.shape, dtype=np.float32)
    
    for label, params in lut.items():
        # Find everywhere the mask matches the label
        indices = (standardized_mask == label)
        
        # Assign the physical values
        t1_map[indices] = params['t1']
        t2_map[indices] = params['t2']
        pd_map[indices] = params['pd']
        
    return t1_map, t2_map, pd_map

=====

##  T1 T2 PD PHYSICAL MAPS USING LOOKUP TABLE
raw_data = np.load("./brainweb_raw/subject_04_mask.npy")
mask = final_axis_correction(raw_data)
final_mask = generate_physical_maps(mask,BW_LOOKUP_TABLE)
final_mask = [ final_mask[i]/np.max(final_mask[i]) for i in range(len(final_mask)) ]
# --- DIRECT VISUALIZATION (No extra code) ---
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
mid_z, mid_y, mid_x = np.array(mask.shape) // 2
cmap_choice = 'viridis'
# AXIAL: Slice through Dimension 0
axes[0].imshow(final_mask[0][mid_z, :, :], cmap=cmap_choice)
axes[0].set_title("Axial (Nose Up)")

# SAGITTAL: Slice through Dimension 2
axes[2].imshow(final_mask[1][:, :, mid_x], cmap=cmap_choice)
axes[2].set_title("Sagittal (Top Up)")

# CORONAL: Slice through Dimension 1
axes[1].imshow(final_mask[2][:, mid_y, :], cmap=cmap_choice)
axes[1].set_title("Coronal (Top Up)")


plt.tight_layout()
plt.show()

print(f"Standardized Shape: {mask.shape}")


=====

def simulate_mri_signal(t1_map, t2_map, pd_map, tr, te, alpha_deg, contrast_flag):
    """
    Direct Bloch simulation where the Flag determines the math and normalization.
    """
    # 1. Standardize inputs to high precision
    T1 = t1_map.astype(np.float64)
    T2 = t2_map.astype(np.float64)
    PD = pd_map.astype(np.float64)
    alpha_rad = np.radians(alpha_deg)
    
    # 2. THE TISSUE MASK (Prevents the 'Zero Image' error)
    mask = T1 > 0
    signal = np.zeros_like(T1, dtype=np.float64)
    
    # 3. CONTRAST-SPECIFIC PHYSICS LOGIC
    # Depending on the flag, we use the specific signal equation behavior
    with np.errstate(divide='ignore', invalid='ignore'):
        E1 = np.exp(-tr / T1[mask])
        E2 = np.exp(-te / T2[mask])
        
        flag = contrast_flag.upper()
        
        if "T1" in flag :
            # Spoiled Gradient Echo (FLASH) logic
            num = (1 - E1) * np.sin(alpha_rad)
            den = 1 - (np.cos(alpha_rad) * E1)
            signal[mask] = PD[mask] * (num / (den + 1e-10)) * E2
            
        elif "T2" in flag or "PD" in flag or "FLAIR" in flag:
            # Spin Echo logic
            # PD and T2 use the same base equation, 
            # but the input TR/TE (passed from outside) defines the result.
            alpha_effect = np.power(np.sin(alpha_rad / 2), 3)
            signal[mask] = PD[mask] * (1 - E1) * E2 ** alpha_effect

    # 4. ROBUST NORMALIZATION (Ensures visible 12-bit dynamic range)
    final_image = np.nan_to_num(signal)
    
    if np.max(final_image) > 0:
        # Scale to 12-bit (0-4095)
        # We normalize by the 99.9th percentile to make it bright and clean
        norm_val = np.percentile(final_image[mask], 99.9)
        final_image = (final_image / norm_val) * 4095
        final_image = np.clip(final_image, 0, 4095)
        
    return final_image.astype(np.uint16)

=====

# BrainWeb Subject 00 T1 Parameters
t1_tr = 18.0
t1_te = 10.0
t1_alpha = 30 

t2_tr = 3300.0
t2_te = 120.0
t2_alpha = 90 

pd_tr = 3300.0
pd_te = 35.0
pd_alpha = 90 
# 1. Get Data
mask_00 = get_mri(sub_id=0, contrast="crisp")
ground_truth_t1 = get_mri(sub_id=0, contrast="t1")

# 2. Fix Orientations (Apply correction to BOTH so they match)
subj0_mask = final_axis_correction(mask_00)
subj0_t1_real = final_axis_correction(ground_truth_t1)

# 3. Generate Physical Maps from the CORRECTED mask
t1_m, t2_m, pd_m = generate_physical_maps(subj0_mask, BW_LOOKUP_TABLE)

# 4. Run Simulation (using the FLASH/GRE formula for Subject 00)
# Note: Ensure your simulate_brainweb_t1 function accepts tr, te, alpha
final_image = simulate_mri_signal(t1_m, t2_m, pd_m, t1_tr, t1_te, t1_alpha,"T1")

# 5. Visualization
fig, axes = plt.subplots(1, 2, figsize=(12, 6))
mid_z = subj0_mask.shape[0] // 2

# Compare Real BrainWeb T1 vs Your Simulated T1
axes[0].imshow(subj0_t1_real[mid_z, :, :], cmap='gray')
axes[0].set_title("Original BrainWeb selected scan (Ground Truth)")

axes[1].imshow(final_image[mid_z, :, :], cmap='gray')
axes[1].set_title("Your Bloch Simulation (Reconstructed)")

print(f'shape of subject 0: {subj0_t1_real.shape}')
plt.show()

=====

def resize_subject_0_to_match(real_vol):
    """
    מבצעת התאמה של Subject 00 האמיתי לפורמט המפות הסינתטיות.
    קלט: ווליום בגודל (181, 217, 181)
    פלט: ווליום בגודל (36, 320, 320)
    """
    
    # 1. הגדרת פקטורי ה-Zoom (לא נוגעים בציר ה-Z כרגע, רק ב-H ו-W)
    curr_z, curr_h, curr_w = real_vol.shape
    # אנחנו רוצים להגיע מ-(181, 217, 181) ל-(181, 320, 320)
    zoom_factors = (1.0, 320/curr_h, 320/curr_w)
    
    print(f"Resizing XY from ({curr_h}, {curr_w}) to (320, 320)...")
    
    # ביצוע ה-Zoom (order=1 תואם למה שעשית במפות)
    resampled_xy = zoom(real_vol.astype(np.float32), zoom_factors, order=1)
    
    thick_slices = []
    
    for i in range(0, resampled_xy.shape[0] - 5, 5):
        slice_5mm = np.mean(resampled_xy[i:i+5], axis=0)
        thick_slices.append(slice_5mm)
    
    final_resampled_vol = np.array(thick_slices)
    
    print(f"Final shape: {final_resampled_vol.shape}") # אמור להיות (36, 320, 320)
    return final_resampled_vol

# הרצה:
# real_subject_0_320 = resize_subject_0_to_match(your_original_subject_0_data)

=====

subj0_t1_real_resized = resize_subject_0_to_match(subj0_t1_real)
final_image_resized = resize_subject_0_to_match(final_image)

=====

fig, axes = plt.subplots(2, 17, figsize=(25, 15))
for i in range(17):
    axes[0,i].imshow(subj0_t1_real_resized[i,:,:], cmap='grey')
    axes[1, i].set_title(f'Slice {i}')
    axes[1,i].imshow(subj0_t1_real_resized[-(i+1),:,:], cmap='grey')
    axes[1, i].set_title(f'Slice {-(i+1)}')
plt.tight_layout()
plt.show()

=====


def extract_psf_kernel(sim_img, real_img, kernel_size=15, epsilon=1e-3):
    """
    מחלצת את קרנל הטשטוש (PSF) מתוך השוואה בין תמונה סינתטית לאמיתית.
    
    Parameters:
    sim_img: התמונה הנקייה מהסימולציה (2D)
    real_img: התמונה האמיתית (Subject 00) (2D)
    kernel_size: גודל המטריצה הסופית שרוצים לחתוך (חייב להיות אי-זוגי)
    epsilon: מקדם יציבות לחילוק בתדר
    """
    # 1. נרמול ראשוני
    sim_img = sim_img / (np.max(sim_img) + 1e-8)
    real_img = real_img / (np.max(real_img) + 1e-8)
    
    # 2. מעבר לתד"ר
    F_sim = fft2(sim_img)
    F_real = fft2(real_img)
    
    # 3. חילוץ הקרנל בתדר (Deconvolution)
    # שימוש ב-Conjugate כדי למצוא את ההפרש בין התמונות
    F_kernel = F_real * np.conj(F_sim) / (np.abs(F_sim)**2 + epsilon)
    
    # 4. חזרה למרחב התמונה ומרכז
    full_kernel = np.real(fftshift(ifft2(F_kernel)))
    
    # 5. חיתוך המרכז (Cropping)
    h, w = full_kernel.shape
    center_h, center_w = h // 2, w // 2
    half_k = kernel_size // 2
    
    kernel_crop = full_kernel[center_h - half_k : center_h + half_k + 1,
                              center_w - half_k : center_w + half_k + 1]
    
    # 6. ניקוי ונירמול סופי
    # מוודאים שאין ערכים שליליים (לא פיזיקלי בטשטוש) ושהסכום הוא 1
    kernel_crop = np.maximum(kernel_crop, 0)
    kernel_crop /= np.sum(kernel_crop)
    
    return kernel_crop

# דוגמה לשימוש:
# psf = extract_psf_kernel(t1_sim_00, t1_real_00, kernel_size=11)

# הצגה ויזואלית לבדיקה:
# plt.imshow(psf, cmap='hot')
# plt.colorbar()
# plt.title("Extracted PSF Kernel")

=====


# החל על כל סלייס חדש בסימולציה
mid_z = subj0_t1_real_resized.shape[0]//2
psf = extract_psf_kernel(subj0_t1_real_resized[mid_z],final_image_resized[mid_z],kernel_size = 5, epsilon= 1e-4)
blurred_slice = convolve(final_image_resized[mid_z], psf)


plt.figure(figsize=(5,5))
plt.imshow(psf, cmap='hot')
plt.title(f"Extracted PSF {psf.shape}")
plt.colorbar()
plt.show()

# בדיקה: כמה מהאנרגיה נמצאת במרכז?
print(f"Sum of kernel (should be 1.0): {np.sum(psf)}")

# 5. Visualization
fig, axes = plt.subplots(1, 3, figsize=(12, 6))
mid_y= subj0_t1_real_resized.shape[1]//2

# Compare Real BrainWeb T1 vs Your Simulated T1
axes[0].imshow(subj0_t1_real_resized[mid_z, :, :], cmap='gray')
axes[0].set_title("Original BrainWeb selected scan (Ground Truth)")

axes[1].imshow(blurred_slice, cmap='gray')
axes[1].set_title("Your Bloch Simulation blurred (Reconstructed)")

axes[2].imshow(final_image_resized[mid_z, :, :], cmap='gray')
axes[2].set_title("Your Bloch Simulation (Reconstructed)")

print(f'shape of subject 0: {subj0_t1_real_resized.shape}')
plt.show()

=====

# BrainWeb Subject 00 T1 Parameters
t1_tr = 18.0
t1_te = 10.0
t1_alpha = 30 

t2_tr = 3300.0
t2_te = 120.0
t2_alpha = 90 

pd_tr = 3300.0
pd_te = 35.0
pd_alpha = 90 

#
raw_data = np.load("./brainweb_raw/subject_04_mask.npy")
mask = final_axis_correction(raw_data)
print(f'size of the mask: {mask.shape}')
t1_m, t2_m, pd_m = generate_physical_maps(mask,BW_LOOKUP_TABLE)
print(f'size of the physical maps:{t1_m.shape}')
t1_final_image = simulate_mri_signal(t1_m, t2_m, pd_m, t1_tr, t1_te, t1_alpha,"T1")
mid_z = t1_final_image.shape[0] // 2
t1_final_image_slice = convolve(t1_final_image[mid_z], psf)
t2_final_image = simulate_mri_signal(t1_m, t2_m, pd_m, t2_tr, t2_te, t2_alpha,"T2")
t2_final_image_slice= convolve(t2_final_image[mid_z], psf)
pd_final_image = simulate_mri_signal(t1_m, t2_m, pd_m, pd_tr, pd_te, pd_alpha,"PD")
pd_final_image_slice = convolve(pd_final_image[mid_z], psf)

# 5. Visualization
fig, axes = plt.subplots(1, 3, figsize=(12, 6))
mid_z = t1_final_image.shape[0] // 2

# Compare Real BrainWeb T1 vs Your Simulated T1
axes[0].imshow(t1_final_image[mid_z,:,:], cmap='gray')
axes[0].set_title("Simulation T1")

axes[1].imshow(t2_final_image[mid_z,:,:], cmap='gray')
axes[1].set_title("Simulation T2")

axes[2].imshow(pd_final_image[mid_z,:,:], cmap='gray')
axes[2].set_title("Simulation PD")

print(f'shape of the images:{pd_final_image.shape}')
plt.show()

# 5. Visualization
fig, axes = plt.subplots(1, 3, figsize=(12, 6))
mid_z = t1_final_image.shape[0] // 2

# Compare Real BrainWeb T1 vs Your Simulated T1
axes[0].imshow(t1_final_image_slice, cmap='gray')
axes[0].set_title("Simulation T1 blurred")

axes[1].imshow(t2_final_image_slice, cmap='gray')
axes[1].set_title("Simulation T2 blurred")

axes[2].imshow(pd_final_image_slice, cmap='gray')
axes[2].set_title("Simulation PD blurred")

print(f'shape of the images:{pd_final_image.shape}')
plt.show()

=====

def prepare_05mm_brainweb_multi_channel(mask, lut):
    # 1. Standardize (The 455 fix)
    unique_vals = np.unique(mask)
    nonzero_vals = unique_vals[unique_vals > 0]
    scale = nonzero_vals[0] if len(nonzero_vals) > 0 else 1
    std_mask = np.round(mask / scale).astype(int)

    # 2. Create tissue maps (One-hot)
    labels = sorted(lut.keys()) # [0, 1, 2, 3...]
    
    # We will store the final physical maps here
    final_t1 = np.zeros((36, 320, 320))
    final_t2 = np.zeros((36, 320, 320))
    final_pd = np.zeros((36, 320, 320))

    # Calculate zoom factors
    curr_z, curr_h, curr_w = std_mask.shape
    zoom_factors = (1.0, 320/curr_h, 320/curr_w)

    for lab in labels:
        if lab == 0: continue # Skip background
        
        # Binary mask for this specific tissue
        tissue_mask = (std_mask == lab).astype(np.float32)
        
        # Zoom X-Y and Average Z for THIS tissue only
        resampled = zoom(tissue_mask, zoom_factors, order=1)
        
        # Average every 10 slices for 5mm thickness
        thick_slices = []
        for i in range(0, resampled.shape[0] - 10, 10):
            thick_slices.append(np.mean(resampled[i:i+10], axis=0))
        prob_map = np.array(thick_slices) # This is the "Partial Volume" map for this tissue

        # Add this tissue's contribution to the physics maps
        final_t1 += prob_map * lut[lab]['t1']
        final_t2 += prob_map * lut[lab]['t2']
        final_pd += prob_map * lut[lab]['pd']

    return final_t1, final_t2, final_pd

=====

# --- Directory Setup ---
RAW_DIR = "/home/nosatzki/shared/varnet/brainweb/brainweb_raw/"
OUTPUT_DIR = "/home/nosatzki/shared/varnet/brainweb/prepared_volumes/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Find all mask files
mask_files = glob.glob(os.path.join(RAW_DIR, "subject_*_mask.npy"))

print(f"Found {len(mask_files)} subjects. Starting processing...")

# BrainWeb Subject 00 T1 Parameters
t1_tr = 18.0
t1_te = 10.0
t1_alpha = 30 

t2_tr = 3300.0
t2_te = 120.0
t2_alpha = 90 

pd_tr = 3300.0
pd_te = 35.0
pd_alpha = 90 


for file_path in mask_files:
    # Extract subject ID from filename
    filename = os.path.basename(file_path)
    subject_id = filename.split('_')[1]
    
    # Load raw mask
    mask = np.load(file_path)
    mask = final_axis_correction(mask)
    
    #make resized masks
    t1_p, t2_p, pd_p = prepare_05mm_brainweb_multi_channel(mask,BW_LOOKUP_TABLE)

    t1_m, t2_m, pd_m  = generate_physical_maps(mask,BW_LOOKUP_TABLE)


    # 3. STACK into (3, 36, 320, 320)
    # Axis 0 will correspond to: [0]: T1, [1]: T2, [2]: PD
    
    processed_volume = np.stack([t1_p, t2_p, pd_p], axis=0).astype(np.float32)


    #masks
    t1_im_m = simulate_mri_signal(t1_m, t2_m, pd_m, t1_tr, t1_te, t1_alpha,"T1")
    t2_im_m = simulate_mri_signal(t1_m, t2_m, pd_m, t2_tr, t2_te, t2_alpha,"T2")
    pd_im_m = simulate_mri_signal(t1_m, t2_m, pd_m, pd_tr, pd_te, pd_alpha,"PD")

    # Process
    t1_im_p = simulate_mri_signal(t1_p, t2_p, pd_p, t1_tr, t1_te, t1_alpha,"T1")
    t2_im_p = simulate_mri_signal(t1_p, t2_p, pd_p, t2_tr, t2_te, t2_alpha,"T2")
    pd_im_p = simulate_mri_signal(t1_p, t2_p, pd_p, pd_tr, pd_te, pd_alpha,"PD")

    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    mid_z_mask = mask.shape[0] // 2
    mid_z_processed = t1_im_p.shape[0] // 2
    
    t1_im_p_psf = convolve(t1_im_p[mid_z_processed], psf)
    t2_im_p_psf = convolve(t2_im_p[mid_z_processed], psf)
    pd_im_p_psf = convolve(pd_im_p[mid_z_processed], psf)

    axes[0,0].imshow(t1_im_p_psf, cmap='gray')
    axes[0,0].set_title(f"t1 processed : shape {t1_im_p.shape}")
    axes[0,1].imshow(t2_im_p_psf, cmap='gray')
    axes[0,1].set_title(f"t2 processed : shape {t2_im_p.shape}")
    axes[0,2].imshow(pd_im_p_psf, cmap='gray')
    axes[0,2].set_title(f"pd processed : shape {pd_im_p.shape}")

    axes[1,0].imshow(t1_im_m[mid_z_mask, :, :], cmap='gray')
    axes[1,0].set_title(f"t1 mask: shape {t1_im_m.shape}")
    axes[1,1].imshow(t2_im_m[mid_z_mask, :, :], cmap='gray')
    axes[1,1].set_title(f"t2 mask: shape {t2_im_m.shape}")
    axes[1,2].imshow(pd_im_m[mid_z_mask, :, :], cmap='gray')
    axes[1,2].set_title(f"pd mask: shape {pd_im_m.shape}")
    
    plt.show()


    # Save
    save_name = f"subject_{subject_id}_standardized_320x320.npy"
    np.save(os.path.join(OUTPUT_DIR, save_name), processed_volume)
    
    print(f"Finished Subject {subject_id}: Final Shape {t1_p.shape}")

print(f"\nAll subjects processed and saved to {OUTPUT_DIR}")

=====

def generate_coil_maps(shape, n_coils=8, radius=0.9, softening=0.1):
    rows, cols = shape
    y, x = np.ogrid[-1:1:rows*1j, -1:1:cols*1j]
    coil_maps = []
    
    for i in range(n_coils):
        theta = 2 * np.pi * i / n_coils
        coil_y = radius * np.sin(theta)
        coil_x = radius * np.cos(theta)
        
        # חישוב מרחק אוקלידי
        dist = np.sqrt((x - coil_x)**2 + (y - coil_y)**2)
        
        # דעיכה לפי 1/r^2 (חזקה מאוד)
        # ככל ש-softening קטן יותר, הדעיכה בקרבת הסליל תהיה חריפה יותר
        sensitivity = 1 / (dist + softening)**2
        
        # הוספת הפאזה (נשאר כפי שהיה)
        phase = np.exp(1j * (coil_x * x + coil_y * y))
        
        coil_maps.append(sensitivity * phase)
        
    return np.array(coil_maps)

# שימוש:
# מפות_סלילים = generate_coil_maps((256, 256), n_coils=8)
# תמונות_סלילים = brain_mri_image * מפות_סלילים

=====

# OUTPUT_DIR = "/home/nosatzki/shared/varnet/brainweb/brainweb_raw/"
file_path = "/home/nosatzki/shared/varnet/brainweb/brainweb_raw/subject_04_mask.npy"

# BrainWeb Subject 00 T1 Parameters
t1_tr = 18.0
t1_te = 10.0
t1_alpha = 30 

mask = np.load(file_path)
print(mask.shape)

t1_m, t2_m, pd_m = prepare_05mm_brainweb_multi_channel(mask,BW_LOOKUP_TABLE)
t1_im = simulate_mri_signal(t1_m, t2_m, pd_m, t1_tr, t1_te, t1_alpha,"T1")
# נניח ש-brain_slice הוא המוח שיצרת (2D Array)
coil_maps = generate_coil_maps(t1_im[0].shape, n_coils=8, radius=0.9, softening=0.5)

brain_slice = convolve(t1_im[15], psf)
# יצירת תמונות לכל סליל (זה יהיה במימדים של 8, H, W)
multi_channel_data = brain_slice * coil_maps

# אם אתה רוצה לראות את התמונה הסופית המשולבת (כמו שרופא רואה)
final_image = np.sqrt(np.sum(np.abs(multi_channel_data)**2, axis=0))
# נניח ש-multi_channel_data הוא (8, H, W) ו-final_image הוא (H, W)

num_coils = multi_channel_data.shape[0]

# יצירת גריד של 3 שורות (Mag, Real, Imag) ו-9 עמודות (8 סלילים + סיכום)
fig, axes = plt.subplots(3, num_coils + 1, figsize=(22, 10))

for i in range(num_coils):
    # שורה 0: Magnitude (עוצמה) של כל סליל
    axes[0, i].imshow(np.abs(multi_channel_data[i])/(final_image+ 1e-9), cmap='gray')
    axes[0, i].set_title(f"Coil {i} Mag")
    axes[0, i].axis('off')

    # שורה 1: Real (חלק ממשי)
    axes[1, i].imshow(np.real(multi_channel_data[i])/(final_image+ 1e-9), cmap='gray')
    axes[1, i].set_title(f"Coil {i} Real")
    axes[1, i].axis('off')

    # שורה 2: Imag (חלק מדומה)
    # הערה: עדיף gray או RdBu למדומה, twilight נשמור לפאזה
    axes[2, i].imshow(np.imag(multi_channel_data[i])/(final_image+ 1e-9), cmap='gray')
    axes[2, i].set_title(f"Coil {i} Imag")
    axes[2, i].axis('off')

# עמודה אחרונה (אינדקס 8) - סיכומים
# ------------------------------
# 1. RSS המקורי שלך
axes[0, num_coils].imshow(final_image, cmap='gray')
axes[0, num_coils].set_title("RSS Combined")
axes[0, num_coils].axis('off')

# 2. Magnitude (זהה ל-RSS במקרה הזה)
axes[1, num_coils].imshow(np.abs(final_image), cmap='gray')
axes[1, num_coils].set_title("Final Mag")
axes[1, num_coils].axis('off')

# 3. Phase של סליל 0 (כדי לראות את הפאזה המרחבית הסינתטית)
final_phase = np.angle(multi_channel_data[0])
axes[2, num_coils].imshow(final_phase, cmap='twilight')
axes[2, num_coils].set_title("Coil 0 Phase")
axes[2, num_coils].axis('off')

plt.tight_layout()
plt.show()

=====

def add_complex_noise_to_slice(multi_coil_slice, snr=25):
    """
    Adds independent complex Gaussian noise to each coil channel of a single slice.
    
    Parameters:
    multi_coil_slice: complex np.ndarray of shape (n_coils, H, W)
    snr: Target Signal-to-Noise Ratio (e.g., 25)
    
    Returns:
    Noisy multi-coil slice (complex np.ndarray)
    """
    
    # 1. Calculate the average signal intensity for noise scaling.
    # We use a threshold (10% of max) to ignore background pixels, 
    # ensuring the SNR calculation is based on actual brain tissue.
    magnitude = np.abs(multi_coil_slice)
    threshold = np.max(magnitude) * 0.1
    mask = magnitude > threshold
    
    if np.any(mask):
        avg_signal = np.mean(magnitude[mask])
    else:
        avg_signal = np.mean(magnitude) # Fallback for empty slices
    
    # 2. Calculate noise standard deviation (Sigma).
    # In complex MRI, noise power is split equally between Real and Imaginary channels.
    # Therefore, we divide by sqrt(2) to maintain the total target SNR.
    sigma = avg_signal / (snr * np.sqrt(2))
    
    # 3. Generate independent complex white Gaussian noise.
    # This ensures a unique noise realization for every pixel, coil, and slice.
    noise_shape = multi_coil_slice.shape
    noise = (np.random.normal(scale=sigma, size=noise_shape) + 
             1j * np.random.normal(scale=sigma, size=noise_shape))
    
    # 4. Add the generated noise to the original multi-coil signal.
    return multi_coil_slice + noise

=====

multi_coil_data_noisy = add_complex_noise_to_slice(multi_channel_data, snr=25)

final_image = np.sqrt(np.sum(np.abs(multi_coil_data_noisy)**2, axis=0))

fig, axes = plt.subplots(3, num_coils + 1, figsize=(22, 10))

for i in range(num_coils):
    # שורה 0: Magnitude (עוצמה) של כל סליל
    # axes[0, i].imshow(np.abs(multi_coil_data_noisi[i])/(final_image+ 1e-9), cmap='gray')
    axes[0, i].imshow(np.abs(multi_coil_data_noisy[i]), cmap='gray')
    axes[0, i].set_title(f"Coil {i} Mag")
    axes[0, i].axis('off')

    # שורה 1: Real (חלק ממשי)
    axes[1, i].imshow(np.real(multi_coil_data_noisy[i]), cmap='gray')
    axes[1, i].set_title(f"Coil {i} Real")
    axes[1, i].axis('off')

    # שורה 2: Imag (חלק מדומה)
    # הערה: עדיף gray או RdBu למדומה, twilight נשמור לפאזה
    axes[2, i].imshow(np.imag(multi_coil_data_noisy[i]), cmap='gray')
    axes[2, i].set_title(f"Coil {i} Imag")
    axes[2, i].axis('off')

# עמודה אחרונה (אינדקס 8) - סיכומים
# ------------------------------
# 1. RSS המקורי שלך
axes[0, num_coils].imshow(final_image, cmap='gray')
axes[0, num_coils].set_title("RSS Combined")
axes[0, num_coils].axis('off')

# 2. Magnitude (זהה ל-RSS במקרה הזה)
axes[1, num_coils].imshow(np.abs(final_image), cmap='gray')
axes[1, num_coils].set_title("Final Mag")
axes[1, num_coils].axis('off')

# 3. Phase של סליל 0 (כדי לראות את הפאזה המרחבית הסינתטית)
final_phase = np.angle(multi_coil_data_noisy[0])
axes[2, num_coils].imshow(final_phase, cmap='twilight')
axes[2, num_coils].set_title("Coil 0 Phase")
axes[2, num_coils].axis('off')

plt.tight_layout()
plt.show()

=====

def pad_to_fastmri_size(multi_coil_image, target_shape=(640, 320)):
    """
    Pads the complex image to the fastMRI standard size (640, 320).
    The padding is applied to the height (Readout direction).
    
    Parameters:
    multi_coil_image: complex np.ndarray of shape (n_coils, 320, 320)
    
    Returns:
    Padded complex image of shape (n_coils, 640, 320)
    """
    
    if len(multi_coil_image.shape) == 3:
        n_coils, h, w = multi_coil_image.shape
    if len(multi_coil_image.shape) == 2:
        h, w = multi_coil_image.shape
        
    target_h, target_w = target_shape
    
    # Calculate how much padding is needed for the height
    pad_h = target_h - h  # 640 - 320 = 320
    
    # Symmetric padding: half top, half bottom
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    
    # Padding configuration: (coils, height, width)
    # No padding for coils (0,0), Height padding (pad_top, pad_bottom), No padding for width (0,0)
    if len(multi_coil_image.shape) == 3:
        padding_config = ((0, 0), (pad_top, pad_bottom), (0, 0))
    if len(multi_coil_image.shape) == 2:
        padding_config = ((pad_top, pad_bottom), (0, 0))

    
    padded_image = np.pad(multi_coil_image, padding_config, mode='constant', constant_values=0)
    
    return padded_image

=====

def compute_multi_coil_kspace(multi_coil_data):
    """
    Converts complex image-space data to k-space.
    
    Parameters:
    multi_coil_data: complex np.ndarray of shape (n_coils, H, W) 
                     or (slices, n_coils, H, W)
    
    Returns:
    complex k-space np.ndarray in the same shape.
    """
    # Standard MRI FFT: 
    # 1. Apply 2D FFT on the last two dimensions (Height, Width)
    # 2. Use fftshift to center the low frequencies (DC component)
    data_shifted = np.fft.ifftshift(multi_coil_data, axes=(-2, -1))
    kspace = np.fft.fft2(data_shifted, axes=(-2, -1), norm="ortho")
    kspace_final = np.fft.fftshift(kspace,axes=(-2, -1))
    
    return kspace_final.astype(np.complex64)

=====

multi_coil_data_noisy_padded = pad_to_fastmri_size(multi_coil_data_noisy)
print(multi_coil_data_noisy.shape)
kspace_coils = compute_multi_coil_kspace(multi_coil_data_noisy_padded)

print(f' padded Kspace shape: {kspace_coils.shape}')

k_mag = np.log(np.abs(kspace_coils) + 1e-9)

n_coils = kspace_coils.shape[0]

fig, axes = plt.subplots(1, n_coils, figsize=(20, 5))
for i in range(num_coils):
    axes[i].imshow(k_mag[i], cmap='viridis')
    axes[i].set_title(f"Coil {i} K-Space\n(Log Mag)")
    axes[i].axis('off')
        
plt.tight_layout()
plt.show()


=====

import random

def get_fastmri_parameters(forced_contrast=None):
    """
    Returns exact physics parameter ranges based on real protocols.
    Keeping the original structure and variable names strictly.
    """
    # מאגר הפרוטוקולים - שמות מקוריים
    protocols = ['AXT1', 'AXT1PRE', 'AXT2', 'AXFLAIR']

    # בחירת הקונטרסט
    if forced_contrast and forced_contrast in protocols:
        contrast_key = forced_contrast
    else:
        contrast_key = random.choice(protocols)

    # הגרלת הפרמטרים במנעד (Range) לפי הערכים בטבלה
    if contrast_key == 'AXT1':
        # לפי הטבלה: TR סביב 400-500, TE סביב 9.4-9.7, FA סביב 140-145
        tr = random.uniform(400, 500)
        te = random.uniform(9.3, 9.8)
        alpha = random.uniform(140, 145)
        
    elif contrast_key == 'AXT1PRE':
        # לפי הטבלה: TR סביב 250-419, TE סביב 2.6-9.4, FA סביב 70-140
        tr = random.uniform(250, 420)
        te = random.uniform(2.6, 9.5)
        alpha = random.uniform(70, 140)
        
    elif contrast_key == 'AXT2':
        # לפי הטבלה: TR ארוך (5120-7560), TE גבוה (102-113), FA (120-180)
        tr = random.uniform(5120, 7560)
        te = random.uniform(102.0, 114.0)
        alpha = random.uniform(140,180)
        
    elif contrast_key == 'AXFLAIR':
        # לפי הטבלה: TR קבוע 9000, TE (78-90), FA 150
        tr = random.uniform(8950, 9050)
        te = random.uniform(78.0, 91.0)
        alpha = random.uniform(148, 152)

    return {
        'acquisition': contrast_key,
        'tr': float(tr),
        'te': float(te),
        'alpha': float(alpha),
        'n_coils': random.choice([8, 16, 20]),
        'snr': random.uniform(22, 30),
        'softening': random.uniform(0.08, 0.12),
        'radius': random.uniform(1.0, 1.3)
    }

=====



=====

# תבחר קובץ מקורי אחד מהדאטהסט של fastMRI
original_file = '/home/nosatzki/shared/data/multicoil_test_full/file_brain_AXFLAIR_200_6002527.h5'

with h5py.File(original_file, 'r') as f:
    # חילוץ ה-XML כ-string
    original_xml = f['ismrmrd_header'][()]
    
    # אם זה מגיע כ-bytes, נהפוך ל-string
    if isinstance(original_xml, bytes):
        original_xml = original_xml.decode('utf-8')
        
XML_template = original_xml

print(XML_template)

def generate_ismrmrd_header_from_template(config, template_xml):
    """
    Updates the provided XML template with current simulation parameters.
    Ensures consistency between k-space data and XML metadata.
    """
    new_xml = template_xml
    
    # 1. עדכון שם הפרוטוקול וה-ID
    new_xml = re.sub(r'<protocolName>.*?</protocolName>', 
                     f'<protocolName>{config["acquisition"]}</protocolName>', new_xml)
    
    # 2. עדכון מספר הסלילים (חיוני עבור חלק מה-Calculators)
    new_xml = re.sub(r'<receiverChannels>.*?</receiverChannels>', 
                     f'<receiverChannels>{config["n_coils"]}</receiverChannels>', new_xml)
    
    # 3. עדכון פרמטרי הרצף (TR/TE) מהסימולציה שלנו
    new_xml = re.sub(r'<TR>.*?</TR>', f'<TR>{config["tr"]}</TR>', new_xml)
    new_xml = re.sub(r'<TE>.*?</TE>', f'<TE>{config["te"]}</TE>', new_xml)
    new_xml = re.sub(r'<flipAngle_deg>.*?</flipAngle_deg>', 
                     f'<flipAngle_deg>{config["alpha"]}</flipAngle_deg>', new_xml)
    
    return new_xml

=====

def save_as_fastmri_h5(volume_kspace, volume_target_rss, config, patient_id, output_path,t1_map, t2_map, pd_map):
    """
    Saves k-space, target, and dynamic XML header to H5.
    """
    # Header with GLOBAL VARIABLE XML_template!!!
    header_xml = generate_ismrmrd_header_from_template(config, XML_template)    
    
    with h5py.File(output_path, "w") as f:
        # Datasets
        f.create_dataset("kspace", data=volume_kspace.astype(np.complex64))
        f.create_dataset("reconstruction_rss", data=volume_target_rss.astype(np.float32))
        f.create_dataset("ismrmrd_header", data=header_xml)
        f.create_dataset("t1_map", data=t1_map.astype(np.float32))
        f.create_dataset("t2_map", data=t2_map.astype(np.float32))
        f.create_dataset("pd_map", data=pd_map.astype(np.float32))
        
        # Metadata Attributes
        f.attrs["acquisition"] = config["acquisition"]
        f.attrs["patient_id"] = patient_id
        f.attrs["max"] = np.max(volume_target_rss)
        f.attrs["norm"] = np.linalg.norm(volume_target_rss)
        f.attrs["encoding_size"] = (640, 320, 1)
        f.attrs["recon_size"] = (320, 320, 1)
        f.attrs["tr"] = config["tr"]
        f.attrs["te"] = config["te"]
        f.attrs["alpha"] = config["alpha"]
        
    print(f"   [SAVED] {patient_id}")

=====

import json

def run_synthetic_factory(input_folder, output_folder, psf_kernel):
    """
    Orchestrates the conversion of masks to full H5 volumes.
    """
    input_path = pathlib.Path(input_folder)
    output_path = pathlib.Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)

    existing_files = {f.name for f in output_path.glob('*.h5')}

    log_file = output_path.parent / "generation_metadata.jsonl"

    # Find all .npy masks in the source directory
    mask_paths = list(input_path.glob('*.npy'))
    print(f"Found {len(mask_paths)} masks. Starting production...")

    # Define the 4 standard fastMRI brain contrasts
    target_contrasts = ['AXT1', 'AXT1PRE', 'AXT2', 'AXFLAIR']

    for mask_file in mask_paths:
        subject_id_from_mask = mask_file.stem
        files_exists=[]
        # 1. הגדרת הרשימה מחוץ ללולאת הקונטרסטים כדי שתאסוף את כולם
        all_contrasts_exist = True 

        for contrast in target_contrasts:
            patient_id = f"{subject_id_from_mask}_{contrast}"
            file_name = f"file_brain_{contrast}_{patient_id}.h5"
            
            if file_name not in existing_files:
                all_contrasts_exist = False
                break # ברגע שחסר אחד, אין טעם להמשיך לבדוק את השאר
            else:
                print(f"   [SKIP] {file_name} already exists.")

        # 2. אם כולם קיימים, דלג לסאבג'קט הבא
        if all_contrasts_exist:
            continue
        print(f"DEBUG: start mask file: {mask_file}")  
       

        # 1. Load and Orient Mask
        mask_data = np.load(mask_file)
        mask_data = final_axis_correction(mask_data) # Using your correction function

        # 2. Extract Tissue Maps (36 Slices)
        t1_p, t2_p, pd_p = prepare_05mm_brainweb_multi_channel(mask_data, BW_LOOKUP_TABLE)
        t1_p = t1_p[6:-10,:,:]
        t2_p = t2_p[6:-10,:,:]
        pd_p = pd_p[6:-10,:,:]
        print(f'size of volume :{t1_p.shape[0]}')

        for contrast in target_contrasts:
            patient_id = f"{subject_id_from_mask}_{contrast}"
            file_name = f"file_brain_{contrast}_{patient_id}.h5"

            if file_name in existing_files:
                # הוספתי הדפסה קטנה שתראה לך שזה עובד
                print(f"   [SKIP] {file_name} already exists.")
                continue
            
            # 3. Randomized Scan Configuration
            config = get_fastmri_parameters(forced_contrast=contrast)
            print(f"DEBUG: chosen parameters: {config}")   
            patient_id = f"{mask_file.stem}_{contrast}"
            file_name = f"file_brain_{contrast}_{patient_id}.h5"
            
            # Generate coil maps for this specific "session"
            coil_maps = generate_coil_maps(
                shape=t1_p[0].shape, 
                n_coils=config['n_coils'], 
                radius=config['radius'], 
                softening=config['softening']
            )
            coil_rss = np.sqrt(np.sum(np.abs(coil_maps)**2, axis=0))
            coil_maps = coil_maps / (coil_rss + 1e-9)

            # 4. Volume Physics Simulation
            full_volume_img = simulate_mri_signal(
                t1_p, t2_p, pd_p, 
                config['tr'], config['te'], config['alpha'], contrast
            )
            v_max = np.percentile(full_volume_img, 99.9)
            full_volume_img = full_volume_img.astype(np.float32) / (v_max + 1e-9)

            num_slices = full_volume_img.shape[0]
            
            # Pre-allocate volume buffers
            volume_kspace = np.zeros((num_slices, config['n_coils'], 640, 320), dtype=np.complex64)
            volume_target = np.zeros((num_slices, 320, 320), dtype=np.float32)
            volume_t1 = np.zeros((num_slices, 640, 320), dtype=np.float32)
            volume_t2 = np.zeros((num_slices, 640, 320), dtype=np.float32)
            volume_pd = np.zeros((num_slices, 640, 320), dtype=np.float32)
            
            # 5. Slice-by-Slice Processing
            for i in range(num_slices):
                # Apply PSF to simulate system blur
                clean_blurred = convolve(full_volume_img[i], psf_kernel, mode='constant')

                t1_slice = pad_to_fastmri_size(t1_p[i])
                t2_slice = pad_to_fastmri_size(t2_p[i])
                pd_slice = pad_to_fastmri_size(pd_p[i])

                # Store Ground Truth (Magnitude of blurred image)
                volume_target[i] = np.abs(clean_blurred)
                max_val = np.max(volume_target)
                
                #store tissue slices
                volume_t1[i] = t1_slice
                volume_t2[i] = t2_slice
                volume_pd[i] = pd_slice

                # Encode with Coils and inject Complex Noise
                multi_coil = clean_blurred * coil_maps
                noisy_slice = add_complex_noise_to_slice(multi_coil, snr=config['snr'])

                # Final Formatting: Pad to 640 -> FFT -> K-space
                padded = pad_to_fastmri_size(noisy_slice)
                
                volume_kspace[i] = compute_multi_coil_kspace(padded)
            
            # 6. Save to disk
            save_as_fastmri_h5(
                    volume_kspace,
                    volume_target,
                    config,
                    patient_id,
                    output_path / file_name,
                    t1_map=volume_t1, 
                    t2_map=volume_t2, 
                    pd_map=volume_pd)
            
            print(f"   [DONE] {file_name} | Coils: {config['n_coils']} | SNR: {config['snr']:.1f}")

            log_entry = {
                "file_name": file_name,
                "patient_id": patient_id,
                "contrast": contrast,
                "num_slices": int(num_slices),
                "max": float(max_val),
                "norm": float(np.linalg.norm(volume_target)),
                
                # config generated attr
                "snr": float(config.get('snr')),
                "n_coils": int(config.get('n_coils')),
                "coil_radius": float(config.get('radius')),
                "coil_softening": float(config.get('softening')),
                "tr": float(config.get('tr')),
                "te": float(config.get('te')),
                "alpha": float(config.get('alpha')),
        
            }
            
            with open(log_file, 'a') as f:
                f.write(json.dumps(log_entry) + '\n')

    print("\n All synthetic data generated and saved to:", output_folder)

# --- Execution Call ---
# RAW_DIR = '/home/nosatzki/shared/varnet/brainweb/brainweb_raw/'
# OUT_DIR = '/home/nosatzki/shared/data/synthetic_h5_data'
# run_synthetic_factory(RAW_DIR, OUT_DIR, psf)

=====

raw_mask_dir = '/home/nosatzki/shared/varnet/brainweb/brainweb_raw/'
output_h5_dir = '/home/nosatzki/shared/varnet/brainweb/brainweb_final/'
run_synthetic_factory(raw_mask_dir, output_h5_dir,psf)

=====

import pandas as pd
# טעינת הלוג בשורה אחת
df = pd.read_json('/home/nosatzki/shared/varnet/brainweb/generation_metadata.jsonl', lines=True)

# סינון קבצים עם נורמה נמוכה מדי (אם היו כאלו)
bad_files = df[df['norm'] < 100]['file_name'].tolist()
print(df)

=====

import sys
sys.path.append('/home/nosatzki/shared/varnet/PhysicalVarnet')


=====

from fastmri_custom.data import subsample
from fastmri_custom.data import transforms, mri_data
from fastmri_custom.data.transforms import VarNetDataTransform
from fastmri_custom import fftc

=====

raw_mask_dir = '/home/nosatzki/shared/varnet/brainweb/brainweb_raw/'
output_h5_dir = '/home/nosatzki/shared/varnet/brainweb/brainweb_final/val'
# Create a mask function
mask_func = subsample.RandomMaskFunc(
    center_fractions=[0.08, 0.04],
    accelerations=[4, 8]
)

physics_transform = VarNetDataTransform(mask_func=mask_func)

def data_transform(kspace, mask, target, data_attributes, filename, slice_num,t1_map=None, t2_map=None, pd_map=None, tr=0.0, te=0.0, alpha=0.0):
    # Transform the data into appropriate format
    # Here we simply mask the k-space and return the result
    kspace = transforms.to_tensor(kspace)
    masked_kspace = transforms.apply_mask(kspace, mask_func)
    return masked_kspace


dataset_full_kspace = mri_data.SliceDataset(
    root=pathlib.Path(output_h5_dir),
    transform=None,
    challenge='multicoil'   
)

dataset_subsampled_kspace = mri_data.SliceDataset(
    root=pathlib.Path(output_h5_dir),
    transform=physics_transform,
    challenge='multicoil'
)

=====

sample = dataset_subsampled_kspace[-1]
print(f'number of slices in dataSet {len(dataset_subsampled_kspace)}')
print(len(sample))
[print(f'type of each object in dataset: {type(sample[i])}') for i in range(len(sample))]
# print(f"File: {sample.fname}")
# print(f"TR: {sample.tr}, TE: {sample.te}, Alpha: {sample.alpha}")

print(sample[0].shape)
print(sample[1].shape)
print(sample[2])
print(sample[3].shape)
print(sample[4])
print(sample[5])
print(sample[6].shape)
print(sample[8])
print(sample[9])
print(sample[10])
print(sample[11].shape)
print(sample[12].shape)
print(sample[13].shape)

=====

import torch

# FULLY SAMPLED DATA #
kspace = sample[0]       # [num_coils, H, W], complex
recon_image = sample[3]  # [H, W], real

num_coils = kspace.shape[0]

# Plot k-space magnitude for each coil
plt.figure(figsize=(30, 3))
for i in range(num_coils):
    plt.subplot(1, num_coils+1, i+1)
    kspace_mag = torch.log(torch.abs(torch.tensor(kspace[i,:,:,0])) + 1e-9)
    plt.imshow(kspace_mag, cmap='gray')
    plt.title(f'Coil {i} k-space')
    plt.axis('off')

# Plot the reconstructed image
plt.subplot(1, num_coils+1, num_coils+1)
plt.imshow(recon_image, cmap='gray')
plt.title('Reconstructed Image')
plt.axis('off')

plt.show()

=====

# mask = raw_data
# --- DIRECT VISUALIZATION (No extra code) ---
slice1 = dataset_full_kspace[60][2]
slice2 = dataset_full_kspace[50][2]
slice3 = dataset_full_kspace[10][2]
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
# mid_z, mid_y, mid_x = np.array(recon_image.shape) // 2

# AXIAL: Slice through Dimension 0
axes[0].imshow(slice1)
axes[0].set_title("Axial (Nose Up)")

# SAGITTAL: Slice through Dimension 2
axes[2].imshow(slice2)
axes[2].set_title("Sagittal (Top Up)")

# CORONAL: Slice through Dimension 1
axes[1].imshow(slice3)
axes[1].set_title("Coronal (Top Up)")


plt.tight_layout()
plt.show()

print(f"Standardized Shape: {slice3.shape}")

=====

# slice0 = dataset_subsampled_kspace[0]
# print(type(slice0))
# print(len(slice0))
# [ print(type(slice0[i])) for i in range(len(slice0)) ]  
# print(slice0[0].shape)
# print(slice0[1].shape)



slice0 = dataset_subsampled_kspace[160]
kspace = slice0[0]       # [num_coils, H, W,2], real, complex
recon_image = slice0[2]  # placeholder [1,1,320,1] zeros.... not the actual image

num_coils = kspace.shape[0]
print(f' number of coils : {num_coils}')

# Plot k-space magnitude for each coil
plt.figure(figsize=(10, 3))
for i in range(num_coils):
    plt.subplot(1, num_coils+1, i+1)
    kspace_mag = torch.log(torch.abs(torch.tensor(kspace[i,:,:,0])) + 1e-9)
    plt.imshow(kspace_mag, cmap='gray')
    plt.title(f'Coil {i} k-space')
    plt.axis('off')

# Plot the reconstructed image
# plt.subplot(1, num_coils+1, num_coils+1)
# plt.imshow(recon_image, cmap='gray')
# plt.title('Reconstructed Image')
# plt.axis('off')

plt.show()


=====

#### sensitivity ######
kspace_complex = torch.complex(kspace[..., 0], kspace[..., 1])
print("Complex k-space shape:", kspace_complex.shape)

# kspace_centered = torch.fft.fftshift(kspace_complex, dim=(-2, -1))

# # invert along last two axes
# coil_images = torch.fft.ifftn(
#     kspace_centered, s=None, dim=(-2, -1), norm="ortho")

# Alternatively, if you do IFFT first, shift the image after:
coil_images = torch.fft.ifftn(kspace_complex, dim=(-2,-1), norm='ortho')
# coil_images = torch.fft.fftshift(coil_images, dim=(-2,-1))
print("Coil images shape:", coil_images.shape)


# Combined RSS image
rss = torch.sqrt(torch.sum(torch.abs(coil_images)**2, dim=0))

# Plot
plt.imshow(rss.detach().cpu().numpy(), cmap='gray')
plt.title("RSS image from k-space")
plt.axis('off')
plt.show()

=====

###SENSITIVITY MAPS ###
sensitivity_maps = coil_images / (rss.unsqueeze(0) + 1e-9)
num_coils = sensitivity_maps.shape[0]
print(f'sensitivity coils shape :{sensitivity_maps.shape}')

plt.figure(figsize=(15,3))
for i in range(num_coils):
    plt.subplot(1, num_coils, i+1)
    plt.imshow(torch.abs(sensitivity_maps[i]), cmap='gray')
    plt.title(f'Coil {i} S-map magnitude')
    plt.axis('off')
plt.show()

plt.imshow(torch.angle(sensitivity_maps[0]), cmap='twilight')
plt.title('Coil 0 phase')
plt.axis('off')
plt.show()



=====

coil_images = torch.fft.ifftn(kspace_complex, dim=(-2,-1), norm='ortho')
# coil_images = torch.fft.fftshift(coil_images, dim=(-2,-1))
print("Coil images shape:", coil_images.shape)


# Combined RSS image
rss = torch.sqrt(torch.sum(torch.abs(coil_images)**2, dim=0))

# Plot
plt.imshow(rss.detach().cpu().numpy(), cmap='gray')
plt.title("RSS image from k-space")
plt.axis('off')
plt.show()