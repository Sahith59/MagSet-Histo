"""Local research inference service for one BreakHis microscope photo. Not a medical device."""
import os

# Must be set before torch is imported anywhere in the process: unsupported MPS ops run on the CPU.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
