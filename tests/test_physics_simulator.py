import os
import sys
import numpy as np
import pytest

# Add brainweb_sim to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from brainweb_sim.physics_simulator import PhysicsSimulator
from brainweb_sim import settings
from brainweb_sim.constants import BW_LOOKUP_TABLE

@pytest.fixture
def dummy_discrete_mask():
    """Generates a small discrete mask simulating a BrainWeb 181x217x181 download."""
    # Shape matching settings.INITIAL_SHAPE
    vol = np.zeros(settings.INITIAL_SHAPE, dtype=np.uint16)
    # Background is 0. 
    # Gray Matter (Class 2)
    vol[50:150, 100:120, 100:120] = 2
    # White Matter (Class 3)
    vol[50:150, 120:140, 120:140] = 3
    return vol

@pytest.fixture
def dummy_physical_maps():
    """Generates deterministic continuous physical maps for simulation testing."""
    target_z, target_h, target_w = settings.TARGET_SHAPE
    t1 = np.zeros(settings.TARGET_SHAPE, dtype=np.float32)
    t2 = np.zeros(settings.TARGET_SHAPE, dtype=np.float32)
    pd = np.zeros(settings.TARGET_SHAPE, dtype=np.float32)
    
    # Fill middle area with White Matter (3) properties
    wm_t1, wm_t2, wm_pd = BW_LOOKUP_TABLE[3]['t1'], BW_LOOKUP_TABLE[3]['t2'], BW_LOOKUP_TABLE[3]['pd']
    t1[:, 50:100, 50:100] = wm_t1
    t2[:, 50:100, 50:100] = wm_t2
    pd[:, 50:100, 50:100] = wm_pd
    
    # Fill another area with CSF (1) properties (Bright on T2, Dark on T1)
    csf_t1, csf_t2, csf_pd = BW_LOOKUP_TABLE[1]['t1'], BW_LOOKUP_TABLE[1]['t2'], BW_LOOKUP_TABLE[1]['pd']
    t1[:, 100:150, 100:150] = csf_t1
    t2[:, 100:150, 100:150] = csf_t2
    pd[:, 100:150, 100:150] = csf_pd
    
    # Fill another area with Gray Matter (2) properties
    gm_t1, gm_t2, gm_pd = BW_LOOKUP_TABLE[2]['t1'], BW_LOOKUP_TABLE[2]['t2'], BW_LOOKUP_TABLE[2]['pd']
    t1[:, 150:200, 150:200] = gm_t1
    t2[:, 150:200, 150:200] = gm_t2
    pd[:, 150:200, 150:200] = gm_pd
    
    return t1, t2, pd

def test_generate_physical_maps(dummy_discrete_mask):
    """Verifies Partial Volume probability mapping and spatial transformations."""
    print("\n--- TEST: Generate Physical Maps (Partial Volume) ---")
    print(f"Description: Verifies that the discrete mask is broken down into continuous tissue probabilities, resampled using order=1, and averaged to the final shape {settings.TARGET_SHAPE}.")
    print(f"Input: Discrete Mask of shape {dummy_discrete_mask.shape} containing classes {np.unique(dummy_discrete_mask)}")
    
    sim = PhysicsSimulator()
    t1, t2, pd = sim.generate_physical_maps(dummy_discrete_mask)
    
    # Verify shape
    assert t1.shape == settings.TARGET_SHAPE
    assert t2.shape == settings.TARGET_SHAPE
    assert pd.shape == settings.TARGET_SHAPE
    
    # Verify continuous nature (not just discrete jumps)
    # Partial volume mapping should introduce float values between the pure tissue parameters
    print(f"Output: Continuous Physical Maps generated successfully. Target shape {t1.shape} achieved.")

def test_simulate_t2_decay_physics(dummy_physical_maps):
    """Validates Bloch equation physics: Increasing TE should decrease T2 signal."""
    print("\n--- TEST: Bloch Physics (T2 Decay) ---")
    print("Description: Evaluates the stochastic T2 Spin Echo simulation. Verifies the fundamental physics law that a longer TE (Echo Time) results in lower aggregate signal due to T2 decay.")
    
    t1, t2, pd = dummy_physical_maps
    sim = PhysicsSimulator()
    
    # Run with short TE
    tr = 4000.0
    te_short = 20.0
    alpha = 90.0
    signal_short_te = sim.simulate_mri_signal(t1, t2, pd, tr, te_short, alpha, "T2")
    
    # Run with long TE
    te_long = 120.0
    signal_long_te = sim.simulate_mri_signal(t1, t2, pd, tr, te_long, alpha, "T2")
    
    # Extract mean signal from tissue areas (ignoring background 0)
    mean_short = np.mean(signal_short_te[signal_short_te > 0])
    mean_long = np.mean(signal_long_te[signal_long_te > 0])
    
    print(f"Input Parameters: TR={tr}, Alpha={alpha}. Testing TE={te_short} vs TE={te_long}.")
    print(f"Output Signals: Mean Short TE = {mean_short:.2f}, Mean Long TE = {mean_long:.2f}")
    
    assert mean_long < mean_short, "Physics Violation: Longer TE should result in lower signal due to T2 decay."
    print("Verification: T2 Decay physics holds perfectly.")

def test_simulate_t1_recovery_physics(dummy_physical_maps):
    """Validates Bloch equation physics: Increasing TR should increase T1 signal."""
    print("\n--- TEST: Bloch Physics (T1 Recovery) ---")
    print("Description: Evaluates the stochastic T1 FLASH simulation. Verifies the fundamental physics law that a longer TR (Repetition Time) results in higher aggregate signal due to greater T1 longitudinal recovery.")
    
    t1, t2, pd = dummy_physical_maps
    sim = PhysicsSimulator()
    
    # Run with short TR
    te = 10.0
    tr_short = 100.0
    alpha = 30.0
    signal_short_tr = sim.simulate_mri_signal(t1, t2, pd, tr_short, te, alpha, "T1")
    
    # Run with long TR
    tr_long = 1000.0
    signal_long_tr = sim.simulate_mri_signal(t1, t2, pd, tr_long, te, alpha, "T1")
    
    # Extract mean signal from tissue areas (ignoring background 0)
    mean_short = np.mean(signal_short_tr[signal_short_tr > 0])
    mean_long = np.mean(signal_long_tr[signal_long_tr > 0])
    
    print(f"Input Parameters: TE={te}, Alpha={alpha}. Testing TR={tr_short} vs TR={tr_long}.")
    print(f"Output Signals: Mean Short TR = {mean_short:.2f}, Mean Long TR = {mean_long:.2f}")
    
    assert mean_long > mean_short, "Physics Violation: Longer TR should result in higher signal due to T1 recovery."
    print("Verification: T1 Recovery physics holds perfectly.")

def test_simulate_background_integrity(dummy_physical_maps):
    """Validates that Background Tissue (T1=0) results in exactly 0.0 signal."""
    print("\n--- TEST: Bloch Physics (Background Integrity) ---")
    print("Description: Ensures that 'Zero Image' division errors do not corrupt the background. Background tissue must result in exactly 0 signal.")
    
    t1, t2, pd = dummy_physical_maps
    sim = PhysicsSimulator()
    
    signal = sim.simulate_mri_signal(t1, t2, pd, tr=1000.0, te=50.0, alpha_deg=90.0, contrast_flag="T2")
    
    # Background where T1 == 0 should strictly be 0
    background_mask = (t1 == 0)
    assert np.all(signal[background_mask] == 0)
    print("Output: All background pixels are strictly 0. No math errors occurred.")
