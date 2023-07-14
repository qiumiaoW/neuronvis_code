import os
import shutil

def copy_files(source_folder, target_folder, file_list):
    # 确保目标文件夹存在
    os.makedirs(target_folder, exist_ok=True)
    
    for file_name in file_list:
        source_path = os.path.join(source_folder, file_name)
        target_path = os.path.join(target_folder, file_name)
        
        try:
            shutil.copy(source_path, target_path)
            print(f"复制文件 {file_name} 成功")
        except IOError as e:
            print(f"复制文件 {file_name} 失败: {e}")

def move_files_with_string(source_folder, target_folder, target_string):
    # 确保目标文件夹存在
    os.makedirs(target_folder, exist_ok=True)
    
    for file_name in os.listdir(source_folder):
        if target_string in file_name:
            source_path = os.path.join(source_folder, file_name)
            target_path = os.path.join(target_folder, file_name)
            
            try:
                shutil.move(source_path, target_path)
                print(f"移动文件 {file_name} 成功")
            except IOError as e:
                print(f"移动文件 {file_name} 失败: {e}")