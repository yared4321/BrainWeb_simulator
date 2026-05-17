import pytest
import xml.etree.ElementTree as ET
import sys
import os

# Add brainweb_sim to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'brainweb_sim')))

from constants import BW_LOOKUP_TABLE, ISMRMRD_XML_TEMPLATE
import settings

def test_lookup_table_structure():
    """Verify the lookup table is present and has the required structure."""
    print("\n--- TEST: BW_LOOKUP_TABLE Structure ---")
    print("Description: Verifies that the predefined tissue lookup table has exactly 11 valid integer classes (0-10) with necessary physical properties (T1, T2, PD).")
    print(f"Input: BW_LOOKUP_TABLE dictionary (Length: {len(BW_LOOKUP_TABLE)})")
    
    assert isinstance(BW_LOOKUP_TABLE, dict)
    assert len(BW_LOOKUP_TABLE) == 11
    
    for key, value in BW_LOOKUP_TABLE.items():
        assert isinstance(key, int)
        assert 'name' in value
        assert 't1' in value
        assert 't2' in value
        assert 'pd' in value
    print("Output: All 11 tissue classes verified successfully.")

def test_ismrmrd_xml_template_parsing():
    """Verify that the XML template is valid XML and can be parsed."""
    print("\n--- TEST: XML Template Parsing ---")
    print("Description: Ensures that the raw ISMRMRD XML string from constants.py is strictly valid XML.")
    print("Input: ISMRMRD_XML_TEMPLATE string")
    try:
        root = ET.fromstring(ISMRMRD_XML_TEMPLATE)
        # Check for expected root tag
        assert "ismrmrdHeader" in root.tag
        print("Output: XML parsed successfully. Root tag is <ismrmrdHeader>.")
    except ET.ParseError as e:
        pytest.fail(f"XML parsing failed: {e}")

def test_ismrmrd_xml_template_lines():
    """Verify that the XML template has the precise number of expected lines."""
    print("\n--- TEST: XML Template Line Count ---")
    print("Description: Counts the exact number of lines in the XML template to ensure integrity.")
    lines = ISMRMRD_XML_TEMPLATE.strip().split('\n')
    print(f"Input: ISMRMRD_XML_TEMPLATE (parsed into list of strings)")
    assert len(lines) == 242, f"Expected 242 lines, got {len(lines)}"
    print(f"Output: Exact line count confirmed ({len(lines)} lines).")

def test_settings_shapes():
    """Test that target shapes and sizes are properly configured in settings."""
    print("\n--- TEST: Settings Target Shapes ---")
    print("Description: Verifies that the initial shape, target shape, and slice averaging variables are configured in settings.py.")
    print(f"Input: settings.INITIAL_SHAPE={settings.INITIAL_SHAPE}, settings.TARGET_SHAPE={settings.TARGET_SHAPE}, SLICE_AVERAGING={settings.SLICE_AVERAGING}")
    
    assert isinstance(settings.INITIAL_SHAPE, tuple)
    assert len(settings.INITIAL_SHAPE) == 3
    
    assert isinstance(settings.TARGET_SHAPE, tuple)
    assert len(settings.TARGET_SHAPE) == 3
    
    assert isinstance(settings.SLICE_AVERAGING, int)
    assert settings.SLICE_AVERAGING > 0
    print("Output: Shape settings validated successfully.")

def test_settings_protocols():
    """Test that the acquisition protocols are defined as valid ranges."""
    print("\n--- TEST: Protocol Ranges ---")
    print("Description: Ensures that T1, T2, and FLAIR protocol ranges are valid tuples representing min and max stochastic boundaries.")
    
    assert "T1" in settings.PROTOCOLS
    assert "T2" in settings.PROTOCOLS
    assert "FLAIR" in settings.PROTOCOLS
    
    for protocol, ranges in settings.PROTOCOLS.items():
        print(f"Validating Protocol: {protocol} with TR {ranges['TR_RANGE']}, TE {ranges['TE_RANGE']}, ALPHA {ranges['ALPHA_RANGE']}")
        assert isinstance(ranges["TR_RANGE"], tuple)
        assert len(ranges["TR_RANGE"]) == 2
        assert ranges["TR_RANGE"][0] <= ranges["TR_RANGE"][1]
        
        assert isinstance(ranges["TE_RANGE"], tuple)
        assert len(ranges["TE_RANGE"]) == 2
        assert ranges["TE_RANGE"][0] <= ranges["TE_RANGE"][1]
        
        assert isinstance(ranges["ALPHA_RANGE"], tuple)
        assert len(ranges["ALPHA_RANGE"]) == 2
        assert ranges["ALPHA_RANGE"][0] <= ranges["ALPHA_RANGE"][1]
    print("Output: All simulation protocols have valid mathematical ranges.")

def test_settings_directories():
    """Test that default directory paths are strings."""
    print("\n--- TEST: Directory Settings ---")
    print("Description: Validates that critical directory paths (RAW_MASKS, FINAL_BRAINS, PSF) are set.")
    print(f"Paths Found: RAW={settings.RAW_MASKS_DIR}, FINAL={settings.FINAL_BRAINS_DIR}, PSF={settings.PSF_KERNEL_DIR}")
    assert isinstance(settings.RAW_MASKS_DIR, str)
    assert isinstance(settings.FINAL_BRAINS_DIR, str)
    assert isinstance(settings.PSF_KERNEL_DIR, str)
    print("Output: Directories are valid strings.")
