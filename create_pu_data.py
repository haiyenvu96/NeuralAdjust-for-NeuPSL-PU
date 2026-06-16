from copy import deepcopy
import os

import numpy as np
import torch

from sklearn.model_selection import train_test_split
from torch_geometric.datasets import Planetoid, WebKB, WikipediaNetwork


def create_pu_data_transductive(data_name, data_root='./graph-data', seed=1, ratio_positive=0.5):
    """
    Create PU data from the specified graph dataset.
    Positive class is determined as the class with most labels.
    """
    
    os.makedirs(data_root, exist_ok=True)
    
    if data_name == 'cora':
        dataset = Planetoid(root=os.path.join(data_root, 'Cora'), name='Cora')[0]
        positive_class = 3
    elif data_name == 'citeseer':
        dataset = Planetoid(root=os.path.join(data_root, 'Citeseer'), name='Citeseer')[0]
        positive_class = 3
    elif data_name == 'cornell':
        dataset = WebKB(root=os.path.join(data_root, 'Cornell'), name='Cornell')[0]
        positive_class = 3
    elif data_name == 'chameleon':
        dataset = WikipediaNetwork(root=os.path.join(data_root, 'Chameleon'), name='Chameleon')[0]
        positive_class = 3
    elif data_name == 'pubmed':
        dataset = Planetoid(root=os.path.join(data_root, 'Pubmed'), name='Pubmed')[0]
        positive_class = 2
    elif data_name == 'texas':
        dataset = WebKB(root=os.path.join(data_root, 'Texas'), name='Texas')[0]
        positive_class = 3
    elif data_name == 'wisconsin':
        dataset = WebKB(root=os.path.join(data_root, 'Wisconsin'), name='Wisconsin')[0]
        positive_class = 2
    else:
        raise ValueError(f"Unimplemented dataset: {data_name}")
    
    print(f"Dataset: {data_name}")

    ## pu creation
    labels = dataset.y.numpy() 
    binary_labels = (labels == positive_class).astype(int) 
    # Identify positive and negative samples
    positive_samples = np.where(binary_labels == 1)[0]
    negative_samples = np.where(binary_labels == 0)[0]
    # Split the positive samples into P (observed) and Pu (unobserved)
    P, Pu = train_test_split(positive_samples, test_size=ratio_positive, random_state=seed)
    # Treat all negative samples as unobserved (Nu)
    Nu = negative_samples
    # Define the unlabeled set U (unobserved positive + unobserved negative)
    U = np.concatenate([Pu, Nu])
    # Calculate the true prior πp
    pi_p = len(Pu) / (len(Pu) + len(Nu))
    print(f"true prior: {pi_p}")
    data = deepcopy(dataset)
    #save name of dataset
    data.name = data_name
    # save positive samples
    data.positive_samples = positive_samples
    # save p/u info to data
    data.U = U
    data.P = P
    data.Pu = Pu
    data.Nu = Nu
    # Ground-truth label for node
    data.y[:] = 1
    data.y[Nu] = 0
    # Temporary label
    data.temporary_label = torch.zeros(len(data.y))
    data.temporary_label[P] = 1

    return data


def create_pu_inductive(data_name, data_root='./graph-data', seed=1, ratio_obs_positive=0.5, ratio_inductive_test_set=0.2):
    
    """
    Create PU data with inductive test split from the specified graph dataset.
    
    Parameters:
    -----------
    data_name: str
        Name of dataset ('cora', 'citeseer', etc.)
    data_root: str
        Root directory for data
    seed: int
        Random seed for reproducibility
    ratio_obs_positive: float
        Ratio of positive samples to be labeled in training set (~25-30% recommended)
    ratio_inductive_test_set: float
        Ratio of data to use as inductive test set (20-30% recommended)
    
    Returns:
    --------
    data: Data object with attributes:
        - name: dataset name
        - train_idx: indices for training (PU learning)
        - test_idx: indices for inductive testing
        - P: observed positive samples in training
        - U: unlabeled samples in training (hidden positives + negatives)
        - Pu: hidden positive samples in training
        - Nu: negative samples in training
        - y: binary labels (1 for positive, 0 for negative/unlabeled)
        - temporary_label: observed labels for PU learning
    """


    os.makedirs(data_root, exist_ok=True)

    if data_name == 'cora':
        dataset = Planetoid(root=data_root, name='Cora')[0]
        positive_class = 3
    elif data_name == 'citeseer':
        dataset = Planetoid(root=data_root, name='Citeseer')[0]
        positive_class = 3
    elif data_name == 'pubmed':
        dataset = Planetoid(root=data_root, name='Pubmed')[0]
        positive_class = 2
    
    else:
        raise ValueError(f"Unimplemented dataset: {data_name}")
    
    print(f"Dataset: {data_name}")

    # Convert to binary classification
    labels = dataset.y.numpy()
    binary_labels = (labels == positive_class).astype(int)
    
    # Split into train and inductive test sets
    train_idx, test_idx = train_test_split(
        np.arange(len(binary_labels)), 
        test_size=ratio_inductive_test_set,
        stratify=binary_labels,
        random_state=seed
    )
    
    # Get positive and negative samples in training set
    train_labels = binary_labels[train_idx]
    train_pos_idx = train_idx[train_labels == 1]
    train_neg_idx = train_idx[train_labels == 0]
    
    # Split positive samples into observed (P) and hidden (Pu)
    P, Pu = train_test_split(
        train_pos_idx,
        test_size=(1 - ratio_obs_positive),  # test_size is the hidden ratio
        random_state=seed
    )
    
    # All negatives are unlabeled (Nu)
    Nu = train_neg_idx
    
    # Combine hidden positives and negatives into unlabeled set U
    U = np.concatenate([Pu, Nu])
    
    # Compute statistics in test set

    test_pos_idx = test_idx[binary_labels[test_idx] == 1]
    test_neg_idx = test_idx[binary_labels[test_idx] == 0]

    # Calculate true positive prior
    pi_p = len(Pu) / len(U)
    print(f"True prior in training set: {pi_p:.3f}")
    print(f"Train/Test split: {len(train_idx)}/{len(test_idx)}")
    print(f"Labeled/Unlabeled in train: {len(P)}/{len(U)}")
    print(f"Total positive in train: {len(train_pos_idx)} (P: {len(P)}, Pu: {len(Pu)})")
    print(f"Total negative in train: {len(train_neg_idx)} (Nu: {len(Nu)})")
    print(f"Total unlabeled in train: {len(U)}")
    print(f"Total positive in test: {len(test_pos_idx)}")
    print(f"Total negative in test: {len(test_neg_idx)}")
  
    data = deepcopy(dataset)
    data.name = data_name
    
    # Save split information
    data.train_idx = train_idx
    data.test_idx = test_idx
    data.positive_samples = np.where(binary_labels == 1)[0]
    data.U = U
    data.P = P
    data.Pu = Pu
    data.Nu = Nu
    
    # Ground-truth binary labels
    data.y = torch.tensor(binary_labels)
    
    # Temporary labels for PU learning (1 for observed positive, 0 for unlabeled)
    data.temporary_label = torch.zeros(len(data.y))
    data.temporary_label[P] = 1

    # Extract edge index for easier access
    src, dst = data.edge_index[0].numpy(), data.edge_index[1].numpy()
    print(f"Total edges in initial graph: {len(src)}")
    train_set = set(train_idx)
    test_set = set(test_idx)

    # List all edges in the training set
    data.train_edges = [(src[i], dst[i]) for i in range(len(src)) if src[i] in train_set and dst[i] in train_set]
    print(f"Total training edges listed: {len(data.train_edges)}")

    # List all edges in the test set
    data.test_edges = [(src[i], dst[i]) for i in range(len(src)) if src[i] in test_set and dst[i] in test_set]
    print(f"Total test edges listed: {len(data.test_edges)}")

    return data