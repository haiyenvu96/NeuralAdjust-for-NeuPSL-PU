import json
import os
import shutil
import subprocess
import time

import matplotlib.pyplot as plt
import pandas as pd
from create_pu_data import create_pu_data_transductive
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from pu_iterative_knowledge1_transductive import setup_training_paths, train_pu_iterative, save_info_seed
from util_neupsl_deeppredicate_transductive import create_data_for_neural_adjust_link
from util_neupsl_knowledge1_transductive import (
    create_config,
    create_config_deeppredicate,
    create_config_naive,
    create_data_files,
    validate,
    create_weight_instance_rule
)


DEFAULT_PATH_ROOT = './experiments'


# ==============================================================================================

def train_PU_noWeight(epochs, alpha_estimate, data, seed, path_root=DEFAULT_PATH_ROOT):

    """Train a PU learning model using CPE without weight learning.
    Args:
        epochs (int): Number of training epochs.
        alpha_estimate (float): Initial estimate for the alpha parameter.
        data (Data): The dataset to train on.
    """

    start_time = time.time()
    model_name = "CPE_NeuPSL_PU"
    create_data_files(data, model_name, path_root=path_root)
    create_config(model_name, data.name, path_root=path_root)

    # Paths for saving best models
    paths = setup_training_paths(model_name, data.name, seed, path_root)
    infer_src = paths["infer_src"]
    infer_dst = paths["infer_dst"]
    result_dir_seed = paths["result_dir_seed"]
    result_file_path = paths["result_file_path"]
    info_save_path = paths["info_save_path"]


    best_acc, best_f1, best_precision, best_recall, best_alpha_estimate, valid_acc, valid_f1, valid_precision, valid_recall, alpha_estimate, best_info, last_info = train_pu_iterative(
        seed,epochs, alpha_estimate, data, model_name,
        infer_src, infer_dst, result_file_path, result_dir_seed, path_root=path_root
    )
    
    total_time_sec = time.time() - start_time
    print(f"[train_PU_noWeight] Total training time: {total_time_sec:.2f}s")

    save_info_seed(info_save_path, best_info, last_info, total_time_sec)


    return best_acc, best_f1, best_precision, best_recall, best_alpha_estimate, valid_acc, valid_f1, valid_precision, valid_recall, alpha_estimate, total_time_sec


# ==============================================================================================
def train_PU_DeepPredicate(epochs, alpha_estimate, data, seed, path_root=DEFAULT_PATH_ROOT):

    """Train a PU learning model using CPE without weight learning.
    Args:
        epochs (int): Number of training epochs.
        alpha_estimate (float): Initial estimate for the alpha parameter.
        data (Data): The dataset to train on.
    """

    start_time = time.time()
    model_name = "CPE_NeuPSL_DeepPredicate"
    create_data_files(data, model_name, path_root=path_root)
    data = create_data_for_neural_adjust_link(data, data.name)
    create_config_deeppredicate(model_name, data.name, path_root=path_root)

    # Paths for saving best models
    paths = setup_training_paths(model_name, data.name, seed, path_root)
    infer_src = paths["infer_src"]
    infer_dst = paths["infer_dst"]
    result_dir_seed = paths["result_dir_seed"]
    result_file_path = paths["result_file_path"]
    info_save_path = paths["info_save_path"]


    best_acc, best_f1, best_precision, best_recall, best_alpha_estimate, valid_acc, valid_f1, valid_precision, valid_recall, alpha_estimate, best_info, last_info = train_pu_iterative(
        seed, epochs, alpha_estimate, data, model_name,
        infer_src, infer_dst, result_file_path, result_dir_seed, path_root=path_root
    )

    total_time_sec = time.time() - start_time
    print(f"[train_PU_DeepPredicate] Total training time: {total_time_sec:.2f}s")

    save_info_seed(info_save_path, best_info, last_info, total_time_sec)

    return best_acc, best_f1, best_precision, best_recall, best_alpha_estimate, valid_acc, valid_f1, valid_precision, valid_recall, alpha_estimate, total_time_sec

# ==============================================================================================

def train_model_withoutCPE(data, seed, path_root=DEFAULT_PATH_ROOT):
    """
    Train a PU learning model without CPE using NeuPSL.
    Args:
        data (Data): The dataset to train on.
        seed (int): Random seed for reproducibility.
        path_root (str): Root path for model files.
    """
    start_time = time.time()
    model_name = 'NeuPSL_noCPE'
    create_data_files(data, model_name, path_root=path_root)
    create_config_naive(model_name, data.name, path_root=path_root)
    config_path = os.path.join(path_root, model_name, 'knowledge1-transductive', 'mlp', 'data', data.name, 'citation-test.json')
    output_path = os.path.join(path_root, model_name, 'knowledge1-transductive', 'mlp', 'data', data.name, 'inferred-predicates')
    result_dir = os.path.join(path_root, model_name, 'knowledge1-transductive', 'mlp', 'data', data.name, 'results', 'seed' + str(seed))
    os.makedirs(result_dir, exist_ok=True)
    result_dir_seed = os.path.join(result_dir, 'seed' + str(seed))
    os.makedirs(result_dir_seed, exist_ok=True)
    info_save_path = os.path.join(result_dir_seed, 'results.json')    

    subprocess.run([
        "conda", "run", "-n", "npsl39", "python", "neupsl_train.py", config_path, output_path
    ], check=True)
    valid_acc, valid_f1, valid_precision, valid_recall = validate(data, model_name, path_root=path_root)
    log_line = (
        f"valid_acc: {valid_acc}, valid_f1: {valid_f1}, valid_precision: {valid_precision}, valid_recall: {valid_recall}"
    )
    print(log_line.strip())  # Still print to console
    total_time_sec = time.time() - start_time
    print(f"[train_model_withoutCPE] Total training time: {total_time_sec:.2f}s")

    info = {
        "valid_acc": valid_acc,
        "valid_f1": valid_f1,
        "valid_precision": valid_precision,
        "valid_recall": valid_recall,
        "total_time_sec": total_time_sec
    }
    with open(info_save_path, 'w') as f:
        json.dump(info, f, indent=4)
    
    return valid_acc, valid_f1, valid_precision, valid_recall, total_time_sec


# ===============================================================================================
def train_Weight_instance_model(epochs, alpha_estimate, data, seed, path_root=DEFAULT_PATH_ROOT):
    """
    Train a PU learning model with weight instance learning using NeuPSL.
    Args:
        data (Data): The dataset to train on.
        seed (int): Random seed for reproducibility.
        path_root (str): Root path for model files.
    """
    start_time = time.time()
    model_name = 'CPE_NeuPSL_Weight_instance_learning'
    create_data_files(data, model_name, path_root=path_root)
    create_weight_instance_rule(data, model_name, path_root=path_root)
    create_config(model_name, data.name, path_root=path_root)
    
    paths = setup_training_paths(model_name, data.name, seed, path_root)
    infer_src = paths["infer_src"]
    infer_dst = paths["infer_dst"]
    result_dir_seed = paths["result_dir_seed"]
    result_file_path = paths["result_file_path"]
    info_save_path = paths["info_save_path"]

    best_acc, best_f1, best_precision, best_recall, best_alpha_estimate, valid_acc, valid_f1, valid_precision, valid_recall, alpha_estimate, best_info, last_info = train_pu_iterative(
        seed, epochs, alpha_estimate, data, model_name,
        infer_src, infer_dst, result_file_path, result_dir_seed, path_root=path_root
    )  

    total_time_sec = time.time() - start_time
    print(f"[train_Weight_instance_model] Total training time: {total_time_sec:.2f}s")  

    save_info_seed(info_save_path, best_info, last_info, total_time_sec)

    return best_acc, best_f1, best_precision, best_recall, best_alpha_estimate, valid_acc, valid_f1, valid_precision, valid_recall, alpha_estimate, total_time_sec


    
    
    
# =============================================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train a PU learning model with relational data")
    parser.add_argument("--model", type=str, default="CPE_NeuPSL_DeepPredicate", help="Model name to use for training.")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--alpha_estimate",type=float, default=0.5, help="Initial estimate for the alpha parameter.")
    parser.add_argument("--dataset", type=str, default="cora", help="Name of the dataset to use.")
    parser.add_argument("--data_seed", type=int, default=1, help="Seed for data splitting (default: 1).")
    parser.add_argument("--path_root", type=str, default="./experiments", help="Root path for model files.")
    parser.add_argument("--data_root", type=str, default="./graph-data", help="Root path for dataset files.")
    parser.add_argument("--ratio_obs_positive", type=float, default=0.5, help="Ratio of observed positive samples.")



    args = parser.parse_args()

    # Load your dataset here
    data = create_pu_data_transductive(args.dataset, data_root=args.data_root, seed=args.data_seed, ratio_positive=args.ratio_obs_positive)
    
    # Train the model without weight instance learning
    if args.model == "CPE_NeuPSL_PU":
        train_PU_noWeight(args.epochs, args.alpha_estimate, data, seed=args.data_seed, path_root=args.path_root, knowledge_type=args.knowledge_type)

    # Train the model with DeepPredicate
    elif args.model == "CPE_NeuPSL_DeepPredicate":
        train_PU_DeepPredicate(args.epochs, args.alpha_estimate, data, seed=args.data_seed, path_root=args.path_root)

    elif args.model == "NeuPSL_noCPE":
        train_model_withoutCPE(data, seed=args.data_seed, path_root=args.path_root)

    elif args.model == "CPE_NeuPSL_WeightInstance":
        train_Weight_instance_model(args.epochs, args.alpha_estimate, data, seed=args.data_seed, path_root=args.path_root)