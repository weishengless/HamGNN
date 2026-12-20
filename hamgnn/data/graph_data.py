# Copyright (c) 2021-2026 HamGNN Team
# SPDX-License-Identifier: GPL-3.0-only

"""Graph datasets, LMDB storage, and PyTorch Lightning data interfaces for HamGNN.

Provides :class:`LMDBGraphDataset`, graph collation, train/val/test splits, and
loaders built on PyTorch Geometric :class:`~torch_geometric.data.Data`.
"""

from contextlib import closing, contextmanager
from copy import copy

import lightning.pytorch as pl
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader
from typing import Union, Callable, Optional, List
import numpy as np
from torch.utils.data import random_split, Subset, Dataset
import os
import lmdb
import pickle
import torch
import math
from tqdm import tqdm
from collections import OrderedDict

from ..utils.reference_layout import derivative_rows


class LMDBGraphDataset(Dataset):
    """
    LMDB graph data loader based on regular Dataset implementation
    """
    def __init__(self, lmdb_path: str, indices: List[int] = None,
                 transform: Callable = None, preload: int = 0, cache_size: int = 0):
        super(LMDBGraphDataset, self).__init__()
        self.lmdb_path = lmdb_path
        self._close_after_read = False
        self.transform = transform
        self.preload = preload
        self.cache_size = max(int(cache_size), 0)
        self.preloaded_data = {}
        self.runtime_cache = OrderedDict()

        # Open LMDB environment to read metadata
        env = lmdb.open(lmdb_path, readonly=True, lock=False)
        with env.begin() as txn:
            self.total_length = int(txn.get('num_graphs'.encode()).decode())

        # Set indices
        self.indices = indices if indices is not None else list(range(self.total_length))

        # Optionally preload some data to improve performance
        if self.preload > 0:
            n_preload = min(self.preload, len(self.indices))
            indices_to_preload = self.indices[:n_preload]

            with env.begin() as txn:
                for idx in tqdm(indices_to_preload, desc="Preloading data"):
                    data_bytes = txn.get(f'graph_{idx}'.encode())
                    if data_bytes is not None:
                        data = pickle.loads(data_bytes)
                        # Decode and transform once so preloaded graphs are
                        # served ready-to-use.
                        if self.transform is not None:
                            data = self.transform(data)
                        self.preloaded_data[idx] = data

        env.close()

        # Maintain an environment connection to avoid repeated opening/closing
        self.env = None
        
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self[i] for i in idx]

        # Get the actual index
        real_idx = self.indices[idx]

        # Check if already preloaded (transform was applied at preload time)
        preloaded_data = self.preloaded_data.get(real_idx)
        if preloaded_data is not None:
            return preloaded_data

        # Check the LRU cache of decoded, optionally transformed graphs
        cached_data = self.runtime_cache.get(real_idx)
        if cached_data is not None:
            self.runtime_cache.move_to_end(real_idx)
            return cached_data

        # Lazy load LMDB environment
        if self.env is None:
            self.env = lmdb.open(self.lmdb_path, readonly=True, lock=False,
                                 readahead=False, meminit=False)

        try:
            with self.env.begin() as txn:
                data_bytes = txn.get(f'graph_{real_idx}'.encode())
        finally:
            if self._close_after_read:
                self.close()
        if data_bytes is None:
            raise IndexError(f"Index {real_idx} out of bounds for LMDB dataset")
        data = pickle.loads(data_bytes)

        # Apply transformation
        if self.transform is not None:
            data = self.transform(data)

        # Cache the final graph to avoid repeated decoding and transformation
        if self.cache_size > 0:
            self.runtime_cache[real_idx] = data
            self.runtime_cache.move_to_end(real_idx)
            while len(self.runtime_cache) > self.cache_size:
                self.runtime_cache.popitem(last=False)

        return data
    
    def close(self):
        if getattr(self, "env", None) is not None:
            self.env.close()
            self.env = None

    def __del__(self):
        self.close()

class NPZGraphDataset(Dataset):
    """
    NPZ graph data loader based on regular Dataset implementation
    """
    def __init__(self, npz_path: str, indices: List[int] = None,
                 transform: Callable = None, preload: int = 0, cache_size: int = 0):
        super(NPZGraphDataset, self).__init__()
        self.npz_path = npz_path
        self.transform = transform
        self.preload = preload
        self.cache_size = max(int(cache_size), 0)
        self.preloaded_data = {}
        self.runtime_cache = OrderedDict()
        
        # Load NPZ file to get metadata
        try:
            with np.load(npz_path, allow_pickle=True) as data:
                # Handle NPZ files of different architecture
                if 'graph' in data:
                    # Architecture: {'graph': dict_of_graphs}
                    graph_data = data['graph'].item()
                    if isinstance(graph_data, dict):
                        self.data_list = list(graph_data.values())
                    else:
                        self.data_list = graph_data
                    self.total_length = len(self.data_list)
                else:
                    # Try to directly use keys as the list of graph data
                    keys = list(data.keys())
                    self.data_list = [data[key] for key in keys]
                    self.total_length = len(self.data_list)

                print(f"Loaded {self.total_length} graphs from NPZ file")
        except Exception as e:
            raise RuntimeError(f"Failed to load NPZ file: {e}")
        
        # Set indices
        self.indices = indices if indices is not None else list(range(self.total_length))
        
        # Optional preloaded data to improve performance
        if self.preload > 0:
            n_preload = min(self.preload, len(self.indices))
            indices_to_preload = self.indices[:n_preload]

            for idx in tqdm(indices_to_preload, desc="Preloading data"):
                data = self._process_graph(self.data_list[idx])
                # Decode and transform once so preloaded graphs are
                # served ready-to-use.
                if self.transform is not None:
                    data = self.transform(data)
                self.preloaded_data[idx] = data
    
    def _process_graph(self, data):
        """Decode a graph without exposing NPZ storage to in-place transforms."""
        if isinstance(data, dict) and 'edge_index' in data:
            data = Data(**{
                key: torch.from_numpy(value) if isinstance(value, np.ndarray) else value
                for key, value in data.items()
            })

        # Both existing tensors and from_numpy views alias the source record.
        # Clone once per cache miss or preload, before applying any transform.
        return data.clone() if isinstance(data, Data) else data

    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self[i] for i in idx]

        # Obtain the actual index
        real_idx = self.indices[idx]

        # Check if it has been preloaded (transform was applied at preload time)
        preloaded_data = self.preloaded_data.get(real_idx)
        if preloaded_data is not None:
            return preloaded_data

        # Check the LRU cache of decoded, optionally transformed graphs
        cached_data = self.runtime_cache.get(real_idx)
        if cached_data is not None:
            self.runtime_cache.move_to_end(real_idx)
            return cached_data

        # Obtain and process from the data list
        data = self._process_graph(self.data_list[real_idx])

        # Application of transformation
        if self.transform is not None:
            data = self.transform(data)

        # Cache the final graph to avoid repeated decoding and transformation
        if self.cache_size > 0:
            self.runtime_cache[real_idx] = data
            self.runtime_cache.move_to_end(real_idx)
            while len(self.runtime_cache) > self.cache_size:
                self.runtime_cache.popitem(last=False)

        return data

def _validated_split_indices(splits, dataset_length, *, reference_enabled=False):
    """Reject invalid rows and split overlap before preloading any graphs."""
    seen = set()
    result = []
    for key in ("train_idx", "val_idx", "test_idx"):
        if key not in splits:
            raise ValueError(f"split file is missing {key}")
        indices = np.asarray(splits[key])
        # Older save_split files store empty Python lists as float64 arrays.
        if indices.ndim != 1 or (indices.dtype.kind not in "iu" and
                                 not (indices.size == 0 and indices.dtype.kind == "f")):
            raise ValueError(f"{key} must be a one-dimensional integer array")
        if np.any(indices < 0) or np.any(indices >= dataset_length):
            raise ValueError(f"{key} entries must satisfy 0 <= index < {dataset_length}")
        rows = indices.tolist()
        unique = set(rows)
        # Legacy training may oversample. Reference statistics count each
        # training structure once, and held-out rows must always be unique.
        if (key != "train_idx" or reference_enabled) and len(unique) != len(rows):
            raise ValueError(f"{key} contains duplicate indices")
        if not seen.isdisjoint(unique):
            raise ValueError("train, validation and test indices must be disjoint")
        seen.update(unique)
        result.append(rows)
    return tuple(result)


def collate_reference_graphs(graphs):
    """Resolve each crystal's overlap before PyG takes keys from the first graph."""
    physical = any("Son" in graph for graph in graphs)
    derivatives = "dSon" in graphs[0]
    prepared = []
    for graph in graphs:
        if ("Son" in graph) != ("Soff" in graph):
            raise ValueError("supply both Son and Soff per crystal, or neither")
        if ("dSon" in graph) != derivatives or ("dSoff" in graph) != derivatives:
            raise ValueError("supply both dSon and dSoff for all crystals in a batch, or neither")

        # Only add the fallback to a mixed batch. Keep the original records
        # untouched, including preloaded graphs and views in the dataset cache.
        data = copy(graph)
        if physical and "Son" not in data:
            if "Sgon" not in data or "Sgoff" not in data:
                raise ValueError("missing Sgon or Sgoff for the overlap fallback")
            data.Son, data.Soff = data.Sgon, data.Sgoff
        # Both supported single-channel layouts must concatenate along rows.
        for key in ("Son", "Soff", "Sgon", "Sgoff"):
            block = getattr(data, key, None)
            if torch.is_tensor(block) and block.ndim == 3 and block.size(1) == 1:
                data[key] = block[:, 0]

        # PyG chooses its concatenation rules from the first graph. Keep one
        # integer count per crystal and Cartesian components on the last axis.
        if "node_counts" in data:
            count = data.node_counts
            if torch.is_tensor(count) and count.shape in ((), (1,)):
                count = count.item()
            if (isinstance(count, bool) or not isinstance(count, (int, np.integer))
                    or count != len(data.z)):
                raise ValueError("node_counts must match the number of atoms in each graph")
            data.node_counts = torch.tensor([int(count)], dtype=torch.long, device=data.z.device)
        if derivatives:
            d = data.reference_orbitals.size(1)
            for key, rows in (("dSon", len(data.z)), ("dSoff", data.edge_index.size(1))):
                data[key] = derivative_rows(data[key], key, rows, d)
        prepared.append(data)

    # PyG workers preallocate shared output using the first graph's dtype.
    # Include spin inputs: rounding spin_length can flip the magnetic atom mask.
    for key in ("Son", "Soff", "Sgon", "Sgoff", "dSon", "dSoff", "Hon0", "Hoff0", "Hon", "Hoff",
                "spin_length", "spin_vec"):
        blocks = [data[key] for data in prepared if key in data]
        if not blocks:
            continue
        if len(blocks) != len(prepared):
            raise ValueError(f"provide {key} for all crystals in a batch or none")
        if key in ("spin_length", "spin_vec"):
            # Custom graphs may store collinear directions or moments as integers.
            if any(not torch.is_tensor(x) or x.is_complex() for x in blocks):
                raise ValueError(f"{key} must contain real-valued tensors")
        elif any(not torch.is_tensor(x) or not x.is_floating_point() for x in blocks):
            raise ValueError(f"{key} must contain floating-point blocks")
        dtype = blocks[0].dtype
        for block in blocks[1:]:
            dtype = torch.promote_types(dtype, block.dtype)
        for data, block in zip(prepared, blocks):
            if block.dtype != dtype:
                data[key] = block.to(dtype)
    return Batch.from_data_list(prepared)


class _IndexedEvaluationGraphs(Dataset):
    """Mark the original row before Lightning distributes and pads the split."""
    def __init__(self, graphs):
        self.graphs = graphs

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, index):
        data = copy(self.graphs[index])
        data.hamgnn_export_row = index
        return data


class graph_data_module(pl.LightningDataModule):
    """
    Data module for efficiently handling large-scale graph data
    """
    def __init__(self, 
                 dataset: Union[list, tuple, np.array, str] = None,
                 train_ratio: float = 0.6,
                 val_ratio: float = 0.2,
                 test_ratio: float = 0.2,
                 batch_size: int = 64,
                 val_batch_size: int = None,
                 test_batch_size: int = None,
                 split_file: str = None,
                 num_workers: int = 4,
                 prefetch_factor: int = 2,
                 cache_size: int = 100,
                 transform: Callable = None,
                 persistent_workers: bool = True,
                 preload: int = 0,
                 test_mode: bool = False,
                 data_format: str = 'auto',
                 reference_enabled: bool = False):
        super(graph_data_module, self).__init__()
        self.dataset_input = dataset
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.batch_size = batch_size
        self.split_file = split_file
        self.val_batch_size = val_batch_size or batch_size
        self.test_batch_size = test_batch_size or self.val_batch_size
        self.num_workers = num_workers
        self.prefetch_factor = prefetch_factor
        self.cache_size = cache_size
        self.transform = transform
        self.persistent_workers = persistent_workers
        self.preload = preload
        self.test_mode = test_mode
        self.data_format = data_format
        self.reference_enabled = reference_enabled

    def _uses_reference(self):
        # The CLI knows this before attaching a trainer. Custom Lightning
        # callers may only expose the option through the attached head.
        trainer = getattr(self, "trainer", None)
        output = getattr(getattr(trainer, "lightning_module", None), "output_module", None)
        return self.reference_enabled or getattr(output, "overlap_reference", None) is not None
        
    def prepare_data(self):
        """Prepare data - Verify the accessibility of the validation dataset"""
        if isinstance(self.dataset_input, str):
            # If set to 'auto', determine the data format
            if self.data_format == 'auto':
                if self.dataset_input.endswith('.lmdb'):
                    self.data_format = 'lmdb'
                elif self.dataset_input.endswith('.npz'):
                    self.data_format = 'npz'
                else:
                    raise ValueError(f"The data format cannot be determined from the file extension: {self.dataset_input}")

            # Verify that the file exists and is readable
            if not os.path.exists(self.dataset_input):
                raise FileNotFoundError(f"The data path does not exist: {self.dataset_input}")

            # Verify the LMDB database
            if self.data_format == 'lmdb':
                try:
                    env = lmdb.open(self.dataset_input, readonly=True, lock=False)
                    with env.begin() as txn:
                        num_graphs = int(txn.get('num_graphs'.encode()).decode())
                        print(f"Found {num_graphs} graphs in the LMDB database")
                    env.close()
                except Exception as e:
                    raise RuntimeError(f"Failed to open the LMDB database: {e}")

            # Verify the NPZ file
            elif self.data_format == 'npz':
                try:
                    with np.load(self.dataset_input, allow_pickle=True) as data:
                        if 'graph' in data:
                            graph_data = data['graph'].item()
                            num_graphs = len(graph_data)
                        else:
                            num_graphs = len(data.keys())
                        
                        print(f"Found {num_graphs} graphs in the NPZ file")
                except Exception as e:
                    raise RuntimeError(f"Failed to open NPZ file: {e}")

    def get_dataset_length(self):
        """Get the length of the dataset"""
        if isinstance(self.dataset_input, str):
            if self.data_format == 'lmdb':
                env = lmdb.open(self.dataset_input, readonly=True, lock=False)
                with env.begin() as txn:
                    length = int(txn.get('num_graphs'.encode()).decode())
                env.close()
                return length
            elif self.data_format == 'npz':
                with np.load(self.dataset_input, allow_pickle=True) as data:
                    if 'graph' in data:
                        graph_data = data['graph'].item()
                        return len(graph_data)
                    else:
                        return len(data.keys())
        else:
            return len(self.dataset_input)
            
    def setup(self, stage=None):
        """Set dataset split"""
        # Determine the data format
        if isinstance(self.dataset_input, str):
            if self.data_format == 'auto':
                if self.dataset_input.endswith('.lmdb'):
                    use_lmdb = True
                    use_npz = False
                    self.data_format = 'lmdb'
                elif self.dataset_input.endswith('.npz'):
                    use_lmdb = False
                    use_npz = True
                    self.data_format = 'npz'
                else:
                    raise ValueError(f"The data format cannot be determined from the file extension: {self.dataset_input}")
            elif self.data_format == 'lmdb':
                use_lmdb = True
                use_npz = False
            elif self.data_format == 'npz':
                use_lmdb = False
                use_npz = True
            else:
                raise ValueError(f"Unsupported data format: {self.data_format}")

            dataset_length = self.get_dataset_length()
        else:
            use_lmdb = False
            use_npz = False
            self.dataset = self.dataset_input
            dataset_length = len(self.dataset)

        # If in test mode, use the entire dataset as the test set
        if self.test_mode:
            print("Test mode: Use the entire dataset as the test set without splitting")
            all_indices = list(range(dataset_length))

            if use_lmdb:
                # Test using all indices
                self.test_data = LMDBGraphDataset(
                    self.dataset_input, indices=all_indices, 
                    transform=self.transform, preload=self.preload,
                    cache_size=self.cache_size
                )

                # Create empty training and validation sets (for placeholder purposes)
                self.train_data = LMDBGraphDataset(
                    self.dataset_input, indices=[],
                    transform=self.transform,
                    cache_size=self.cache_size
                )
                self.val_data = LMDBGraphDataset(
                    self.dataset_input, indices=[],
                    transform=self.transform,
                    cache_size=self.cache_size
                )
            elif use_npz:
                # Use the dataset in NPZ format
                self.test_data = NPZGraphDataset(
                    self.dataset_input, indices=all_indices, 
                    transform=self.transform, preload=self.preload,
                    cache_size=self.cache_size
                )

                # Create empty training and validation sets
                self.train_data = NPZGraphDataset(
                    self.dataset_input, indices=[],
                    transform=self.transform,
                    cache_size=self.cache_size
                )
                self.val_data = NPZGraphDataset(
                    self.dataset_input, indices=[],
                    transform=self.transform,
                    cache_size=self.cache_size
                )
            else:
                # Test using the entire dataset
                self.test_data = Subset(self.dataset, indices=all_indices)

                # Create empty training and validation sets
                self.train_data = Subset(self.dataset, indices=[])
                self.val_data = Subset(self.dataset, indices=[])
        # Regular mode (non-test mode)
        else:
            # Load or create dataset splits
            if self.split_file is not None and os.path.exists(self.split_file):
                print(f"Load the split index from {self.split_file}")
                split_data = np.load(self.split_file, allow_pickle=False)
                if not isinstance(split_data, np.lib.npyio.NpzFile):
                    raise ValueError("split file must be a .npz archive")
                with split_data:
                    train_indices, val_indices, test_indices = _validated_split_indices(
                        split_data, dataset_length, reference_enabled=self._uses_reference()
                    )
            else:
                print("Create a new dataset split")
                # Create a random index
                random_state = np.random.RandomState(seed=42)
                indices = list(range(dataset_length))
                random_state.shuffle(indices)

                num_train = round(self.train_ratio * dataset_length)
                num_val = round(self.val_ratio * dataset_length)

                train_indices = indices[:num_train]
                val_indices = indices[num_train:num_train+num_val]
                test_indices = indices[num_train+num_val:]

                # Save the split information
                if self.split_file is not None:
                    np.savez(self.split_file, 
                            train_idx=np.array(train_indices), 
                            val_idx=np.array(val_indices), 
                            test_idx=np.array(test_indices))
                    
                    print(f"The split index has been saved to {self.split_file}")

            def partition(indices):
                if not (use_lmdb or use_npz):
                    return Subset(self.dataset, indices=indices)
                dataset = LMDBGraphDataset if use_lmdb else NPZGraphDataset
                return dataset(self.dataset_input, indices=indices, transform=self.transform,
                               preload=self.preload, cache_size=self.cache_size)

            if stage in ("fit", None):
                self.train_data = partition(train_indices)
            if stage in ("fit", "validate", None):
                self.val_data = partition(val_indices)
            if stage in ("test", None):
                self.test_data = partition(test_indices)

    @contextmanager
    def reference_train_data(self):
        """Read the unsampled training split without leaving LMDB open before workers start."""
        train = self.train_data
        if hasattr(train, "indices"):
            # A custom loop may request a reference scan after legacy setup.
            unique = set(train.indices)
            if len(unique) != len(train.indices):
                raise ValueError("train_idx contains duplicate indices")
            if not unique.isdisjoint(getattr(self.val_data, "indices", ())):
                raise ValueError("overlap_reference requires disjoint train and validation indices")
        if not isinstance(train, LMDBGraphDataset):
            yield train
            return

        # LMDB permits one open environment per path per process. With no
        # workers, validation and training read that same path in this process.
        for split in (train, self.val_data):
            split.close()
            split._close_after_read = self.num_workers == 0

        # Reuse the original indices, transform and preloaded graphs. Keep the
        # scan's lazy connection and cache separate from the loader datasets.
        with closing(copy(train)) as view:
            view._close_after_read = False
            view.cache_size = 0
            view.runtime_cache = OrderedDict()
            yield view

    def teardown(self, stage=None):
        """Release main-process LMDB readers before another stage opens the same path."""
        for name in ("train_data", "val_data", "test_data"):
            split = getattr(self, name, None)
            if isinstance(split, LMDBGraphDataset):
                split.close()

    def train_dataloader(self):
        loader_kwargs = {
            'batch_size': self.batch_size,
            'pin_memory': True,
            'shuffle': True,
        }
        
        # Add data loading performance related parameters
        loader_kwargs.update({
            'num_workers': self.num_workers,
            'prefetch_factor': self.prefetch_factor if self.num_workers > 0 else None,
            'persistent_workers': self.persistent_workers if self.num_workers > 0 else False
        })
        
        return self._graph_loader(self.train_data, **loader_kwargs)
    
    def val_dataloader(self):
        return self._evaluation_dataloader(self.val_data, self.val_batch_size)

    def test_dataloader(self):
        return self._evaluation_dataloader(self.test_data, self.test_batch_size)

    def _evaluation_dataloader(self, dataset, batch_size):
        if self._uses_reference():
            # Give each crystal one vote, keeping both spin spectra together.
            batch_size = 1
            if getattr(getattr(self, "trainer", None), "world_size", 1) > 1:
                dataset = _IndexedEvaluationGraphs(dataset)
        return self._graph_loader(
            dataset, batch_size=batch_size, pin_memory=True, shuffle=False,
            num_workers=self.num_workers,
            prefetch_factor=self.prefetch_factor if self.num_workers > 0 else None,
            persistent_workers=self.persistent_workers if self.num_workers > 0 else False,
        )

    def _graph_loader(self, dataset, **kwargs):
        if self._uses_reference():
            # PyG's DataLoader discards a custom collate_fn.
            return torch.utils.data.DataLoader(dataset, collate_fn=collate_reference_graphs, **kwargs)
        return DataLoader(dataset, **kwargs)

    def save_split(self, split_file):
        """
        Save current dataset split to file
        """
        if not hasattr(self, 'train_data') or not hasattr(self, 'val_data') or not hasattr(self, 'test_data'):
            raise RuntimeError("Dataset has not been set up yet. Call setup() first.")
            
        # Handle different types of datasets to get indices
        if isinstance(self.train_data, (LMDBGraphDataset, NPZGraphDataset)):
            train_indices = self.train_data.indices
        elif isinstance(self.train_data, Subset):
            train_indices = self.train_data.indices
        else:
            train_indices = list(range(len(self.train_data)))
            
        if isinstance(self.val_data, (LMDBGraphDataset, NPZGraphDataset)):
            val_indices = self.val_data.indices
        elif isinstance(self.val_data, Subset):
            val_indices = self.val_data.indices
        else:
            val_indices = list(range(len(self.val_data)))
            
        if isinstance(self.test_data, (LMDBGraphDataset, NPZGraphDataset)):
            test_indices = self.test_data.indices
        elif isinstance(self.test_data, Subset):
            test_indices = self.test_data.indices
        else:
            test_indices = list(range(len(self.test_data)))
        
        np.savez(split_file, 
                 train_idx=np.array(train_indices), 
                 val_idx=np.array(val_indices), 
                 test_idx=np.array(test_indices))
        
        print(f"Split indices saved to {split_file}")

