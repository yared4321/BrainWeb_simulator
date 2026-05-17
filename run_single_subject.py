import argparse
from main import run_synthetic_factory

def parse_args():
    parser = argparse.ArgumentParser(description="Run the BrainWeb FastMRI Simulation Pipeline for a single subject.")
    parser.add_argument(
        "--subject_id", 
        type=str, 
        required=True, 
        help="The subject ID to process (e.g. '04', '18', '54'). Must exactly match the basename of the .npy mask."
    )
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    print(f"Starting single-subject isolation run for Subject ID: {args.subject_id}")
    run_synthetic_factory(subject_id_filter=args.subject_id)
