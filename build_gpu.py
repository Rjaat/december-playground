"""Build a GPU five-fold CatBoost comparison without training on validation rows."""
import json
from pathlib import Path
root=Path(__file__).resolve().parent
source=(root/"improve.py").read_text()
source=source.replace('args = parser.parse_args()', 'args = parser.parse_args([])')
source=source.replace('"data/', '"/kaggle/input/competitions/playground-series-s6e12/')
source=source.replace('iterations=1800, depth=5, learning_rate=.045', 'iterations=3000, depth=6, learning_rate=.035')
source=source.replace('thread_count=4, random_seed=42, verbose=False,', 'task_type="GPU", devices="0", thread_count=4, random_seed=42, verbose=250,')
source=source.replace('sample["attrition"] = .5*np.mean(preds["cat"],axis=0)+.5*np.mean(preds["shallow"],axis=0)', 'sample["attrition"] = .75*np.mean(preds["cat"],axis=0)+.25*np.mean(preds["shallow"],axis=0)')
notebook={"nbformat":4,"nbformat_minor":5,
 "metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}},
 "cells":[{"cell_type":"code","id":"gpu-cv","metadata":{},"execution_count":None,"outputs":[],"source":source.splitlines(True)}]}
folder=root/"kaggle-gpu"
(folder/"gpu.ipynb").write_text(json.dumps(notebook,indent=1))
(folder/"kernel-metadata.json").write_text(json.dumps({
 "id":"meraaz/december-attrition-gpu-cv","title":"December Attrition GPU CV",
 "code_file":"gpu.ipynb","language":"python","kernel_type":"notebook",
 "is_private":False,"enable_gpu":True,"enable_internet":False,
 "machine_shape":"NvidiaTeslaT4",
 "competition_sources":["playground-series-s6e12"],
 "dataset_sources":[],"kernel_sources":[],"model_sources":[]},indent=2))
compile(source,"gpu-cv","exec")
print("GPU notebook compiled")
