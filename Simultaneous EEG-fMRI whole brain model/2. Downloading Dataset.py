import glob
import openneuro

openneuro.download(
    dataset='ds007216',
    target_dir='./ds007216',
    include=[
        'sub-001/ses-001/func/*task-ExperienceSampling_run-001*',
        'sub-001/ses-001/eeg/*task-ExperienceSampling_run-001*'
    ]
)

print("Downloaded fMRI:", glob.glob('./ds007216/sub-001/ses-001/func/*run-001*'))
print("Downloaded EEG:", glob.glob('./ds007216/sub-001/ses-001/eeg/*run-001*'))
