import kaggle

# تحميل مجموعة بيانات ASL وفك ضغطها
kaggle.api.dataset_download_files('grassknoted/asl-alphabet', path='dataset', unzip=True)

print("✅ تم تحميل وفك ضغط بيانات ASL بنجاح!")
