import re
import h5py
import numpy as np
from . import settings
from .constants import ISMRMRD_XML_TEMPLATE

class Exporter:
    """
    Handles the formatting and disk I/O for saving simulated MRI data
    into the strict fastMRI HDF5 standard, including ISMRMRD XML headers.
    """

    @staticmethod
    def generate_ismrmrd_header_from_template(config: dict, template_xml: str) -> str:
        """
        Updates the provided XML template with current simulation parameters.
        Ensures consistency between k-space data and XML metadata.
        """
        new_xml = template_xml
        
        # 1. Update Protocol Name
        new_xml = re.sub(r'<protocolName>.*?</protocolName>', 
                         f'<protocolName>{config["acquisition"]}</protocolName>', new_xml)
        
        # 2. Update Receiver Channels (Coils)
        new_xml = re.sub(r'<receiverChannels>.*?</receiverChannels>', 
                         f'<receiverChannels>{config["n_coils"]}</receiverChannels>', new_xml)
        
        # 3. Update Sequence Parameters (TR, TE, FA)
        new_xml = re.sub(r'<TR>.*?</TR>', f'<TR>{config["tr"]}</TR>', new_xml)
        new_xml = re.sub(r'<TE>.*?</TE>', f'<TE>{config["te"]}</TE>', new_xml)
        new_xml = re.sub(r'<flipAngle_deg>.*?</flipAngle_deg>', 
                         f'<flipAngle_deg>{config["alpha"]}</flipAngle_deg>', new_xml)
                         
        return new_xml

    @staticmethod
    def save_as_fastmri_h5(volume_kspace: np.ndarray, 
                           volume_target_rss: np.ndarray, 
                           config: dict, 
                           patient_id: str, 
                           output_path: str,
                           t1_map: np.ndarray, 
                           t2_map: np.ndarray, 
                           pd_map: np.ndarray):
        """
        Saves k-space, target, physical maps, and dynamic XML header to a FastMRI compatible .h5 file.
        """
        # Generate the dynamic XML header
        header_xml = Exporter.generate_ismrmrd_header_from_template(config, ISMRMRD_XML_TEMPLATE)
        
        with h5py.File(output_path, "w") as f:
            # --- Datasets ---
            f.create_dataset("kspace", data=volume_kspace.astype(np.complex64))
            f.create_dataset("reconstruction_rss", data=volume_target_rss.astype(np.float32))
            f.create_dataset("ismrmrd_header", data=header_xml)
            f.create_dataset("t1_map", data=t1_map.astype(np.float32))
            f.create_dataset("t2_map", data=t2_map.astype(np.float32))
            f.create_dataset("pd_map", data=pd_map.astype(np.float32))
            
            # --- Metadata Attributes ---
            f.attrs["acquisition"] = config["acquisition"]
            f.attrs["patient_id"] = patient_id
            f.attrs["max"] = np.max(volume_target_rss)
            f.attrs["norm"] = np.linalg.norm(volume_target_rss)
            
            # fastMRI requires the 3rd dimension to be 1 for 2D slices stacked
            f.attrs["encoding_size"] = (*settings.FASTMRI_PADDING_SHAPE, 1)
            # Recon size is the original unpadded size
            f.attrs["recon_size"] = (settings.TARGET_SHAPE[1], settings.TARGET_SHAPE[2], 1)
            
            f.attrs["tr"] = config["tr"]
            f.attrs["te"] = config["te"]
            f.attrs["alpha"] = config["alpha"]
            
        print(f"   [SAVED] {patient_id} -> {output_path}")
