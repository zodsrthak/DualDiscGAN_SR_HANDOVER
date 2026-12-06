=====================================================================
  MODELS AND CHECKPOINTS - what is available (and what is not)
=====================================================================

A "checkpoint" / "weights file" stores the numbers (parameters) of a
trained network. SHA-256 is a fingerprint of a file: if even one byte
changes, the fingerprint changes completely.

AVAILABLE (both verified against the SHA-256 recorded in
pretrained/INIT_RECORD.json, see EXPECTED_SHA256.txt):

  pretrained/init/RRDB_PSNR_x4.pth
     - The STARTING weights of our generator for every arm.
     - Official ESRGAN authors' file, trained for pixel accuracy only
       (NOT a GAN). Size 66,929,193 bytes.
     - SHA-256 f372b59f22929e1bc83fa58d78215c96f976de3b2eaeee736da1b348913da6cc
     - Must never be modified. The code checks this fingerprint.

  pretrained/external/RRDB_ESRGAN_x4.pth
     - The official GAN-trained ESRGAN. Used ONLY as an external
       comparison row in the final evaluation. NEVER used to start training.
     - SHA-256 65fece06e1ccb48853242aa972bdf00ad07a7dd8938d2dcbdf4221b59f6372ce

  INIT_RECORD.json
     - Where the starting weights came from, the strict-loading report,
       and the measured DIV2K validation numbers for bicubic and for the
       starting weights.

Where to put them: inside the code folder, at exactly
  DualDiscGAN_SR/pretrained/init/RRDB_PSNR_x4.pth
  DualDiscGAN_SR/pretrained/external/RRDB_ESRGAN_x4.pth
(.pth files are excluded from Git on purpose, so they are not in the code
folder itself.) Commands: 02_Setup_Guide/INSTALLATION.txt step 3.

NOT AVAILABLE - because they have NOT been produced yet:
  - No pilot Stage-1 snapshot.
  - No pilot Stage-2 checkpoints (baseline, dual, spectral_loss).
  - No smoke-test checkpoints.
  - No main-training checkpoints for any arm.
  The runs/ folder of the project is empty. No trained GAN checkpoint
  exists anywhere in this project at the time of handover.

Also needed when the code runs (not included here; handled by
utils/pretrained.py): VGG-19 and AlexNet ImageNet weights (downloaded
once from download.pytorch.org into the torch cache) and the LPIPS
alex.pth file (inside the installed lpips package). Each is pinned by
SHA-256; a file with a wrong fingerprint is refused.
