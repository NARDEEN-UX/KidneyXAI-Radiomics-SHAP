import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

class KidneyDatasetLoader:
    def __init__(self, data_dir="Data", csv_path="kidneyData_with_plane.csv"):
        """
        Initializes the loader and loads the plane (Axial/Coronal) from the CSV file.
        """
        self.data_dir = data_dir
        self.csv_path = csv_path
        self.classes = ['Cyst', 'Normal', 'Stone', 'Tumor']
        
        # Map text labels to integers: Cyst:0, Normal:1, Stone:2, Tumor:3
        self.label_encoder = {cls_name: idx for idx, cls_name in enumerate(self.classes)}
        self.dataset_df = pd.DataFrame()
        
        # Load the CSV and extract image_id and plane
        self.view_map = {}
        if os.path.exists(self.csv_path):
            df_csv = pd.read_csv(self.csv_path)
            
            if 'image_id' in df_csv.columns and 'plane' in df_csv.columns:
                for _, row in df_csv.iterrows():
                    img_id = str(row['image_id']).strip()
                    plane = str(row['plane']).strip().capitalize() 
                    self.view_map[img_id] = plane
                    
            print(f"Successfully loaded {len(self.view_map)} views from CSV.")
        else:
            raise FileNotFoundError(f"Cannot find CSV file at: {self.csv_path}")

    def _get_view_from_csv(self, file_name):
        """
        Extracts the image_id from the file name and looks up the 'plane' in the CSV.
        NOTE: The original CSV file has the labels swapped! This function fixes that.
        """
        img_id = os.path.splitext(file_name)[0].strip()
        
        if img_id in self.view_map:
            csv_view = self.view_map[img_id]
            
            # Fix the swapped labels in the source CSV
            if csv_view == "Axial":
                return "Coronal"
            elif csv_view == "Coronal":
                return "Axial"
            else:
                return csv_view
        else:
            print(f" Warning: {img_id} not found in CSV!")
            return "Unknown"

    def scan_dataset(self):
        """
        Scans the 'Data' folder, assigns views using the CSV, and builds a DataFrame.
        """
        data = []
        for class_name in self.classes:
            folder_path = os.path.join(self.data_dir, class_name)
            
            if not os.path.exists(folder_path):
                print(f"Warning: Folder not found -> {folder_path}")
                continue
                
            for file_name in os.listdir(folder_path):
                if file_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    file_path = os.path.join(folder_path, file_name)
                    
                    # Extract the Image ID (file name without extension)
                    img_id = os.path.splitext(file_name)[0].strip()
                    
                    view_type = self._get_view_from_csv(file_name)
                    
                    data.append({
                        'image_id': img_id,
                        'file_path': file_path,
                        'class_name': class_name,
                        'label': self.label_encoder[class_name],
                        'view': view_type 
                    })
                    
        self.dataset_df = pd.DataFrame(data)
        print(f"Scan complete. Found {len(self.dataset_df)} total images.")
        return self.dataset_df.shape

    def get_path_info(self):
        """Prints detailed information about the input paths, classes, and views."""
        if self.dataset_df.empty:
            print("Dataset is empty. Please run scan_dataset() first.")
            return

        print("="*40)
        print(" DATASET PATH INFORMATION")
        print("="*40)
        print(f"Base Directory : {os.path.abspath(self.data_dir)}")
        print(f"CSV Path       : {os.path.abspath(self.csv_path)}")
        print(f"Total Images   : {len(self.dataset_df)}")
        print("-" * 40)
        
        print("Class Breakdown:")
        class_counts = self.dataset_df['class_name'].value_counts()
        for cls_name in self.classes:
            count = class_counts.get(cls_name, 0)
            print(f"  - {cls_name:<8} : {count} images")
            
        print("-" * 40)
        print("View Breakdown (Corrected Axial vs Coronal):")
        view_counts = self.dataset_df['view'].value_counts()
        for view_name, count in view_counts.items():
            print(f"  - {view_name:<8} : {count} images")
        print("="*40)

    def visualize_classes(self):
        """Randomly selects and plots one image from each class with ID and View."""
        if self.dataset_df.empty:
            print("Dataset is empty. Please run scan_dataset() first.")
            return

        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        fig.suptitle('Kidney CT Dataset Samples', fontsize=16)

        for i, class_name in enumerate(self.classes):
            class_df = self.dataset_df[self.dataset_df['class_name'] == class_name]
            
            if not class_df.empty:
                random_row = class_df.sample(1).iloc[0]
                img = cv2.imread(random_row['file_path'], cv2.IMREAD_GRAYSCALE)
                
                view_type = random_row['view']
                img_id = random_row['image_id']
                
                axes[i].imshow(img, cmap='gray')
                # Title now includes the Image ID, Class, and View
                axes[i].set_title(f"ID: {img_id}\nClass: {class_name}\nView: {view_type}", fontsize=10)
                axes[i].axis('off')
            else:
                axes[i].set_title(f"{class_name}\n(No Data)")
                axes[i].axis('off')

        plt.tight_layout()
        plt.show()

    def get_numpy_arrays(self, target_size=(256, 256), samples_per_class=None):
        """
        Loads images and converts them to NumPy arrays.
        RETURNS: X (images), y (labels), v (views), ids (image IDs).
        """
        if self.dataset_df.empty:
            raise ValueError("Dataset is empty. Please run scan_dataset() first.")

        df_to_load = self.dataset_df
        
        if samples_per_class is not None:
            sampled_dfs = []
            print(f"Requested {samples_per_class} samples per class.")
            
            for cls_name in self.classes:
                cls_df = self.dataset_df[self.dataset_df['class_name'] == cls_name]
                available = len(cls_df)
                
                if available == 0: continue
                
                n_take = min(samples_per_class, available)
                sampled_dfs.append(cls_df.sample(n=n_take, random_state=42))
            
            df_to_load = pd.concat(sampled_dfs).sample(frac=1, random_state=42).reset_index(drop=True)
            print(f"Final sampled dataset size: {len(df_to_load)} images.")

        print(f"Loading images into NumPy arrays (Target Size: {target_size})...")
        X_list, y_list, view_list, id_list = [], [], [], []

        for index, row in df_to_load.iterrows():
            img = cv2.imread(row['file_path'], cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img_resized = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
                X_list.append(img_resized)
                y_list.append(row['label'])
                view_list.append(row['view'])
                id_list.append(row['image_id'])

        X = np.array(X_list, dtype=np.uint8)
        y = np.array(y_list, dtype=np.int32)
        v = np.array(view_list)
        ids = np.array(id_list)
        
        print(f"Success! X: {X.shape}, y: {y.shape}, views: {v.shape}, ids: {ids.shape}")
        return X, y, v, ids