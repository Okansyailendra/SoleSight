import os                                                                                                                                               
import shutil                                                                                                                                           
import pandas as pd                                                                                                                                     
from sklearn.model_selection import train_test_split                                                                                                    
from ultralytics import YOLO                                                                                                                            
                                                                                                                                                        
# 1. Tentukan path direktori                                                                                                                            
BASE_DIR = "/mnt/OS/Users/OKAN/OneDrive/Dokumen/PSD/materi/citra"                                                                                       
CSV_PATH = os.path.join(BASE_DIR, "dataset_fitur_citra.csv")                                                                                            
YOLO_DATASET_DIR = "/tmp/yolo_sandal_dataset"                                                                                                           
                                                                                                                                                        
# 2. Baca daftar file citra & label dari dataset                                                                                                        
df = pd.read_csv(CSV_PATH)                                                                                                                              
                                                                                                                                                        
# Split 80% train dan 20% test (stratified agar seimbang)                                                                                               
train_df, val_df = train_test_split(                                                                                                                    
    df,                                                                                                                                                 
    test_size=0.20,                                                                                                                                     
    random_state=42,                                                                                                                                    
    stratify=df['label']                                                                                                                                
)                                                                                                                                                       
                                                                                                                                                        
# 3. Susun struktur folder standar klasifikasi YOLOv8                                                                                                   
# Format: dataset/{train,val}/{nama_kelas}/{gambar}                                                                                                     
for split_name, split_df in [('train', train_df), ('val', val_df)]:                                                                                     
    for _, row in split_df.iterrows():                                                                                                                  
        label = row['label']                                                                                                                            
        fname = row['filename']                                                                                                                         
        src_path = os.path.join(BASE_DIR, label, fname)                                                                                                 
                                                                                                                                                        
        dest_dir = os.path.join(YOLO_DATASET_DIR, split_name, label)                                                                                    
        os.makedirs(dest_dir, exist_ok=True)                                                                                                            
        shutil.copy2(src_path, os.path.join(dest_dir, fname))                                                                                           
                                                                                                                                                        
print("Dataset YOLO berhasil disiapkan di:", YOLO_DATASET_DIR)                                                                                          
                                                                                                                                                        
# 4. Muat base model pretrained YOLOv8 Nano Classification                                                                                              
model = YOLO('yolov8n-cls.pt')                                                                                                                          
                                                                                                                                                        
# 5. Jalankan proses pelatihan (Fine-tuning)                                                                                                            
results = model.train(                                                                                                                                  
    data=YOLO_DATASET_DIR,                                                                                                                              
    epochs=15,                                                                                                                                          
    imgsz=224,                                                                                                                                          
    batch=16,                                                                                                                                           
    optimizer='AdamW',                                                                                                                                  
    device='cpu',              # ganti dengan '0' jika menggunakan GPU NVIDIA                                                                           
    project='/tmp/yolo_train',                                                                                                                          
    name='sandal_cls',                                                                                                                                  
    exist_ok=True,                                                                                                                                      
    verbose=True                                                                                                                                        
)                                                                                                                                                       
                                                                                                                                                        
# 6. Salin bobot terbaik (best.pt) menjadi model_yolov8_sandal.pt                                                                                       
best_weight = os.path.join('/tmp/yolo_train/sandal_cls/weights/best.pt')                                                                                
output_model_path = os.path.join(BASE_DIR, 'model_yolov8_sandal.pt')                                                                                    
shutil.copy2(best_weight, output_model_path)                                                                                                            
                                                                                                                                                        
print(f"Pelatihan selesai! Bobot model tersimpan di: {output_model_path}")