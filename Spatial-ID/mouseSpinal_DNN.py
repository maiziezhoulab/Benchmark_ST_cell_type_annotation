import torch
import torch.nn as nn
# Force CPU execution to avoid CUDA library issues
torch.cuda.is_available = lambda: False
from torch.utils.data import TensorDataset, DataLoader
import os.path as osp 
import anndata as ad
#sys.path.append('/maiziezhou_lab2/yuling/label_Transfer/spatialID/spatialID/SpatialID/spatialid')
import psutil
import sys
import os
import threading
sys.path.append('/maiziezhou_lab2/yuling/label_Transfer/spatialID/SpatialID/spatialid')
# conda activate yolov8
import time 
from spatialid.transfer import Transfer
import scanpy as sc
#from transfer_st_Align import Transfer
from sklearn.model_selection import train_test_split
import pandas as pd

rna_path = '/maiziezhou_lab2/yuling/MERFISH_spinal_cord_resolved_0718.h5ad'
rna = sc.read_h5ad(rna_path)
records = []
unique_section = rna.obs['Section ID'].unique()
selected_0503 = [s for s in unique_section if s.startswith('0503')]
selected_0503_clean = [s for s in selected_0503 if s != "0503_nan_nan"]
selected_0503_1 = [s for s in selected_0503_clean if s != "0503_F4_C"]
# Output base path
#outdir = "/maiziezhou_lab2/yuling/MouseSpinal/label_transfer/Tangram/output"
#os.makedirs(outdir, exist_ok=True)
query_data = rna[rna.obs['Section ID'] == '0503_F4_C'].copy()
query_data.write('/maiziezhou_lab2/yuling/label_Transfer/spatialID/dataset/0503_F4_C/spatial_data.h5ad')
for k in range(17, len(selected_0503_1)+1):
    subset_ids = selected_0503_1[:k]

    print(f"\n>>> Running for first {k} sections: {subset_ids}")

    # Subset total data for these slices
    total_data = rna[rna.obs['Section ID'].isin(subset_ids)].copy()
     
    single_cell_dir = osp.join('/maiziezhou_lab2/yuling/label_Transfer/spatialID/dataset/0503_F4_C', str(k))
     
    os.makedirs(single_cell_dir, exist_ok=True) 
    #total_data.write(osp.join(single_cell_dir, "single_cell_data.h5ad"))
    single_path = osp.join(single_cell_dir, 'single_cell_data.h5ad')
    total_data.write_h5ad(single_path)
# 创建Transfer对象
    transfer_tool = Transfer(
        spatial_data= '/maiziezhou_lab2/yuling/label_Transfer/spatialID/dataset/0503_F4_C/spatial_data.h5ad',  # 你的空间转录组数据
        single_data=single_path,  # 你的单细胞数据（可选）
        output_path=single_cell_dir,  # 输出路径
        device=0  # GPU设备号，-1表示使用CPU
        )
    # =============================
        # TIMED MODEL SECTION
        # =============================
    process = psutil.Process(os.getpid())
    peak_mem = [0]          # <- mutable container
    sampling = [True]

    def memory_sampler():
        while sampling[0]:
            try:
                mem = process.memory_info().rss
                peak_mem[0] = max(peak_mem[0], mem)
            except psutil.NoSuchProcess:
                break
            time.sleep(0.05)

    mem_thread = threading.Thread(target=memory_sampler)
    mem_thread.start()

    t0 = time.perf_counter()
    transfer_tool.learn_sc(
        filter_mt=True,        # 是否过滤线粒体基因
        min_cell=0,          # 最小细胞计数
        min_gene=0,           # 最小基因计数
        max_cell=98.0,         # 最大细胞百分位数
        ann_key="MERFISH cell type annotation",    # 细胞类型注释的列名
        batch_size=409,
        epoch=200,
        lr=3e-4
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
    t1 = time.perf_counter()

    sampling[0] = False
    mem_thread.join()
    records.append({
            "runtime_sec": t1 - t0,
            "peak_memory_MiB": peak_mem[0] / (1024 ** 2)
        })
df = pd.DataFrame(records)
df.to_csv(
    "/maiziezhou_lab2/yuling/label_Transfer/spatialID/dataset/0503_F4_C/dnn_time_memory.csv",
    index=False
)