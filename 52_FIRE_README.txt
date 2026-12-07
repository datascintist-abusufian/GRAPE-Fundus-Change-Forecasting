STEP 52: full FIRE mirror preparation

Put 52_prepare_fire_dataset.py in E:\Sadia Project beside the completed
Step 51 outputs. Run:

Set-Location -LiteralPath 'E:\Sadia Project' -ErrorAction Stop
python '.\52_prepare_fire_dataset.py'

This downloads approximately 457 MiB (479 MB) and extracts a complete FIRE
mirror into FIRE_full_mirror. It checks 134 pairs, 268 image filenames,
native 2912 x 2912 dimensions and ten reference correspondences per pair.
It records source hashes and exact shared-image components.

The source is Kaggle's andrewmvd/fundus-image-registration, version 1.
The authors-hosted old archive address did not return the archive during
preparation. The mirror is labelled explicitly and is not claimed to be
byte-identical to the unavailable authors' archive. Its independently
downloaded and checked archive SHA-256 is:
1dbeac908b2f4d1c3928e179c9181db90b0bc3d89180afddf5533080ff333a7a

Preparation checks found 124 distinct encoded/decoded photographs among
268 filenames. The original article reported 129 retinal images. These
quantities are retained separately; their correspondence is unresolved.
P37 is retained and flagged for its reported reference-annotation concern.

The source archive, extraction and every image/reference pair were checked
in the preparation environment. Synthetic checks also verified resumable
downloads, ZIP path safety and shared-image exposure propagation.

If the network download is interrupted, run the identical command again.
Keep the .part file and 52_fire_download_checkpoint.json. Earlier files,
the 28-pair derivative subset, forecasting environment and manuscripts are
preserved. No packages are installed and no model is fitted in this step.

The script also prints GPU/Python details from Step 51 and checks the
Windows Python launcher without installing another interpreter. Share
52_fire_report.txt after it finishes. Those details determine the isolated
model environment and the next segmentation/registration run.

Main outputs beside the script:
52_FIRE_full_mirror_v1.zip
52_fire_report.txt and .json
52_fire_pairs.csv
52_fire_photographs.csv
52_fire_image_components.csv
52_fire_source_files.csv

Source dataset paper: Hernandez-Matas et al., FIRE: Fundus Image
Registration dataset, Journal for Modeling in Ophthalmology 2017.
DOI: 10.35119/maio.v1i4.42
