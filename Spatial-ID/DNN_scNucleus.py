import torch
import torch.nn as nn
# Force CPU execution to avoid CUDA library issues
torch.cuda.is_available = lambda: False
from torch.utils.data import TensorDataset, DataLoader
import os.path as osp 
import anndata as ad
#sys.path.append('/maiziezhou_lab2/yuling/label_Transfer/spatialID/spatialID/SpatialID/spatialid')
#import transfer
import sys
import os
# Add the spatialid directory to Python path
sys.path.append('/maiziezhou_lab2/yuling/label_Transfer/spatialID/SpatialID/spatialid')
# conda activate yolov8
#from transfer import Transfer
from spatialid.transfer import Transfer
import scanpy as sc
#from transfer_st_Align import Transfer
from sklearn.model_selection import train_test_split
import pandas as pd
import time
import resource
data = sc.read_h5ad('/maiziezhou_lab2/yuling/Datasets/obj_integrated_sc_nucleus.h5ad')


import os.path as osp 
adata = sc.read_h5ad('/maiziezhou_lab2/yuling/MERFISH_spinal_cord_resolved_0718.h5ad')
st_data = adata[adata.obs['Section ID'] == '0503_F4_C',] 
st_data.layers['counts'] = st_data.X
st_data.obs['final_cluster_assignment'] = st_data.obs['MERFISH cell type annotation']
st_data.obs['tech'] = 'st'
sc_adata = data
sc_adata.layers['counts'] = sc_adata.X
sc_adata.obs['tech'] = 'sc'

query_data = st_data
output_root = '/maiziezhou_lab2/yuling/label_Transfer/spatialID/dataset/scNucleus'
os.makedirs(output_root, exist_ok=True)
query_data.write(osp.join(output_root, 'spatial_data.h5ad'))

# Start runtime + peak memory measurement (model section only)
if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()
start_time = time.perf_counter()

set_seeds = [2024, 1, 2, 3, 4, 10, 11, 12, 13, 14]
for k in set_seeds:
    total_data = sc_adata
    single_cell_dir = osp.join(output_root, str(k))
    os.makedirs(single_cell_dir, exist_ok=True) 
    #total_data.write(osp.join(single_cell_dir, "single_cell_data.h5ad"))
    single_path = osp.join(single_cell_dir, 'single_cell_data.h5ad')
    total_data.write_h5ad(single_path)
    # 创建Transfer对象
    transfer_tool = Transfer(
        spatial_data = osp.join(output_root, 'spatial_data.h5ad'),  # 你的空间转录组数据
        single_data = single_path,  # 你的单细胞数据（可选）
        output_path = single_cell_dir,  # 输出路径
        device=0  # GPU设备号，-1表示使用CPU
    )
    # 步骤1: 训练单细胞DNN模型
    transfer_tool.learn_sc(
        filter_mt = True,        # 是否过滤线粒体基因
        min_cell = 0,          # 最小细胞计数
        min_gene = 0,           # 最小基因计数
        max_cell = 98.0,         # 最大细胞百分位数
        ann_key = "final_cluster_assignment",    # 细胞类型注释的列名
        batch_size = 409,
        epoch = 200,
        lr = 3e-4
    )

    # 步骤2: 将单细胞类型转移到空间数据
    transfer_tool.sc2st()

    # 步骤3: 使用图神经网络进行最终注释
    transfer_tool.annotation(
        pca_dim=200,
        n_neigh=30,
        epochs=200,
        lr=0.01,
        show_results=True
    )
    print("Analysis completed! Check results in ./spatialID_results/")

# End runtime + peak memory measurement
elapsed_sec = time.perf_counter() - start_time
if torch.cuda.is_available():
    peak_memory_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
else:
    # ru_maxrss is KB on Linux; convert to MiB
    peak_memory_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

runtime_df = pd.DataFrame([{
    "Time": elapsed_sec,
    "Memory": peak_memory_mib,
}])
runtime_path = osp.join(output_root, "runtimeSec_memoryMiB_1.csv")
runtime_df.to_csv(runtime_path, index=False)
print(runtime_df)
print("Saved runtime/memory to:", runtime_path)