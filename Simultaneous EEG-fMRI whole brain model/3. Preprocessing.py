import gc
import glob
import json
import numpy as np
import mne
from nilearn import datasets, maskers
from scipy.signal import resample

DURATION_SEC = 60.0
TARGET_SAMPLES = int(DURATION_SEC * 100)  # 6,000 samples at dt = 0.01s

# 1. Locate downloaded files for sub-001 / ses-001 / run-001
bold_path = sorted(glob.glob('./ds007216/sub-001/ses-001/func/*run-001*bold.nii.gz'))[0]
json_path = sorted(glob.glob('./ds007216/sub-001/ses-001/func/*run-001*bold.json'))[0]

with open(json_path, 'r') as f:
    tr = json.load(f)['RepetitionTime']
print(f"Detected fMRI Repetition Time (TR): {tr} s")

# 2. Extract 4-ROI fMRI BOLD signals and immediately free memory
atlas = datasets.fetch_atlas_harvard_oxford('cort-maxprob-thr25-2mm')
masker = maskers.NiftiLabelsMasker(labels_img=atlas.maps, standardize=True)
bold_all = masker.fit_transform(bold_path).T
bold_4 = bold_all[[28, 29, 30, 31], :]
bold_crop = bold_4[:, int(10.0 / tr) : int((10.0 + DURATION_SEC) / tr)]
del bold_all, bold_4, masker
gc.collect()
print("fMRI extraction complete.")

# 3. Load EEG, CROP FIRST to 75 seconds, and downsample to 200 Hz (like the paper)
vhdr_files = sorted(glob.glob('./ds007216/sub-001/ses-001/eeg/*run-001*eeg.vhdr'))
edf_files = sorted(glob.glob('./ds007216/sub-001/ses-001/eeg/*run-001*eeg.edf'))

if vhdr_files:
    raw_eeg = mne.io.read_raw_brainvision(vhdr_files[0], preload=False, verbose=False)
else:
    raw_eeg = mne.io.read_raw_edf(edf_files[0], preload=False, verbose=False)

# Crop BEFORE loading into RAM! (10s to 75s)
raw_eeg.crop(tmin=10.0, tmax=10.0 + DURATION_SEC + 5.0)
raw_eeg.load_data()
raw_eeg.pick('eeg')
raw_eeg.resample(200.0, verbose=False)  # Downsample to 200 Hz (matches Berlin dataset)
raw_eeg.set_montage('standard_1020', on_missing='ignore', verbose=False)
raw_eeg.filter(1.5, 49.0, verbose=False)
raw_eeg.set_eeg_reference('average', projection=True, verbose=False)
print("Cropped & downsampled EEG loaded cleanly.")

# 4. Lightweight Source Space (oct4) + sLORETA inverse projection
fs_dir = mne.datasets.fetch_fsaverage(verbose=False)
subjects_dir = fs_dir.parent
src = mne.setup_source_space('fsaverage', spacing='oct4', subjects_dir=subjects_dir, add_dist=False, verbose=False)
bem = mne.make_bem_model('fsaverage', ico=3, conductivity=(0.3, 0.006, 0.3), subjects_dir=subjects_dir, verbose=False)
bem_sol = mne.make_bem_solution(bem, verbose=False)
fwd = mne.make_forward_solution(raw_eeg.info, trans='fsaverage', src=src, bem=bem_sol, eeg=True, meg=False, verbose=False)

noise_cov = mne.compute_raw_covariance(raw_eeg, tmax=20.0, verbose=False)
inv = mne.minimum_norm.make_inverse_operator(raw_eeg.info, fwd, noise_cov, loose=0.2, verbose=False)
stc = mne.minimum_norm.apply_inverse_raw(raw_eeg, inv, lambda2=1.0/9.0, method='sLORETA', verbose=False)

target_dk_labels = ['isthmuscingulate-lh', 'isthmuscingulate-rh', 'precuneus-lh', 'precuneus-rh']
labels = mne.read_labels_from_annot('fsaverage', parc='aparc', subjects_dir=subjects_dir, verbose=False)
label_dict = {lbl.name: lbl for lbl in labels}
selected_labels = [label_dict[name] for name in target_dk_labels]
import numpy as np
from scipy.signal import resample

# Extract mean source time-course directly per label
eeg_4 = np.array([stc.in_label(lbl).data.mean(axis=0) for lbl in selected_labels])

eeg_crop = eeg_4[:, :int(DURATION_SEC * 200.0)]
D_bold = resample(bold_crop, TARGET_SAMPLES, axis=1)
D_eeg = resample(eeg_crop, TARGET_SAMPLES, axis=1)

# Z-score normalize each ROI
D_bold = (D_bold - D_bold.mean(axis=1, keepdims=True)) / D_bold.std(axis=1, keepdims=True)
D_eeg = (D_eeg - D_eeg.mean(axis=1, keepdims=True)) / D_eeg.std(axis=1, keepdims=True)

SC = np.array([
    [0.00, 0.85, 0.65, 0.30],
    [0.85, 0.00, 0.30, 0.65],
    [0.65, 0.30, 0.00, 0.80],
    [0.30, 0.65, 0.80, 0.00]
])

np.savez('toy_4roi_data.npz', SC=SC, D_bold=D_bold, D_eeg=D_eeg)
print("Preprocessing complete! Saved toy_4roi_data.npz:", D_bold.shape, D_eeg.shape)
