import os
import time
import shutil
from typing import Any, Dict, Tuple
import subprocess
import matplotlib.pyplot as plt
from util_neupsl_knowledge1_transductive import (
    rank_inputs,
    train_PU_discard,
    p_probs,
    u_probs,
    BBE_estimator,
    validate,
    get_unlabeled_preds
)
from evaluate_neural_adjust import plot_distribution
# from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

DEFAULT_PATH_ROOT = './experiments'


def setup_training_paths(model_name, data_name, seed, path_root=DEFAULT_PATH_ROOT,
                         infer_filename='HASCAT.txt',
                         best_inferred_filename='best-inferred-predicates.txt',
                         log_filename='results-mlp.txt'):
    """
    Prepare experiment directories and return common paths.
    """
    base = os.path.join(path_root, model_name, 'knowledge1-transductive', 'mlp', 'data', data_name)

    infer_src = os.path.join(base, 'inferred-predicates', infer_filename)

    result_dir = os.path.join(base, 'results')
    os.makedirs(result_dir, exist_ok=True)
    
    infer_dst = os.path.join(result_dir, best_inferred_filename)

    result_dir_seed = os.path.join(result_dir, f'seed{seed}')
    os.makedirs(result_dir_seed, exist_ok=True)

    result_file_path = os.path.join(result_dir_seed, log_filename)
    info_save_path = os.path.join(result_dir_seed, 'training_info.txt')


    return {
        "infer_src": infer_src,
        "infer_dst": infer_dst,
        "result_dir": result_dir,
        "result_dir_seed": result_dir_seed,
        "result_file_path": result_file_path,
        "info_save_path": info_save_path
    }


# ==============================================================================================

def train_pu_iterative(seed: int,
    epochs: int,
    alpha_estimate: float,
    data: Any,
    model_name: str,
    infer_src: str,
    infer_dst: str,
    result_file_path: str,
    result_dir_seed: str,
    path_root: str = DEFAULT_PATH_ROOT
) -> Tuple[float, float, int, Dict[str, Any], float]:
    """
    Shared PU training loop.
    Performs iterative ranking, model invocation, alpha prior update, validation, and best-model tracking.

    Returns:
        best_acc, best_f1, best_epoch, best_info(dict), final_alpha_estimate
    """
    best_f1 = -1.0
    best_acc = -1.0
    best_epoch = -1
    best_info = None

    with open(result_file_path, 'w') as f:
        for epoch in range(epochs):
            alpha_used = alpha_estimate
            # Select temporary negatives
            if epoch == 0:
                temporary_negative_sample = data.U
            else:
                temporary_negative_sample = rank_inputs(epoch, data, model_name, alpha_used, path_root=path_root)

            # Run one training/inference cycle
            train_PU_discard(epoch, data, temporary_negative_sample, model_name, path_root=path_root)

            # Collect probabilities and update prior
            pos_probs = p_probs(epoch, data, model_name, path_root=path_root)
            unlabeled_probs, unlabeled_targets = u_probs(epoch, data, model_name, path_root=path_root)
            our_mpe_estimate, _, _ = BBE_estimator(pos_probs, unlabeled_probs, unlabeled_targets)
            alpha_estimate = our_mpe_estimate

            # Validation metrics
            valid_acc, valid_f1, valid_precision, valid_recall = validate(data, model_name, path_root=path_root)
            if model_name == 'CPE_NeuPSL_DeepPredicate':
                plot_distribution(data, 'positive', 'unlabeled', path_root=path_root, save_path=os.path.join('plots', model_name, data.name, f"seed_{seed}", f'epoch_{epoch}'))
                plot_distribution(data, 'negative', 'unlabeled', path_root=path_root, save_path=os.path.join('plots', model_name, data.name, f"seed_{seed}", f'epoch_{epoch}'))
            log_line = (
                f"epoch {epoch}: "
                f"valid_acc: {valid_acc}, valid_f1: {valid_f1}, "
                f"valid_precision: {valid_precision}, valid_recall: {valid_recall}, "
                f"alpha_estimate: {alpha_estimate}\n"
            )
            print(log_line.strip())
            f.write(log_line)

            # Track best
            if valid_f1 > best_f1:
                best_f1 = valid_f1
                best_acc = valid_acc
                best_precision = valid_precision
                best_recall = valid_recall
                best_alpha_estimate = alpha_estimate
                best_info = {
                    'epoch': epoch,
                    'valid_acc': valid_acc,
                    'valid_f1': valid_f1,
                    'valid_precision': valid_precision,
                    'valid_recall': valid_recall,
                    'alpha_estimate': alpha_estimate,
                }
                try:
                    shutil.copyfile(infer_src, infer_dst)
                except Exception as e:
                    print(f"Warning: Could not copy inferred predicates: {e}")

        last_info = {
            'valid_acc': valid_acc,
            'valid_f1': valid_f1,
            'valid_precision': valid_precision,
            'valid_recall': valid_recall,
            'alpha_estimate': alpha_estimate,
        }
        
        learned_model_path = os.path.join(path_root, model_name, 'knowledge1-transductive', 'mlp', 'data', data.name, 'learned_model.txt')

        os.system(f"mv {infer_src} {os.path.join(result_dir_seed, 'final-inferred-predicates.txt')}")
        os.system(f"mv {learned_model_path} {os.path.join(result_dir_seed, 'learned_model.txt')}")


    return best_acc, best_f1, best_precision, best_recall, best_alpha_estimate, valid_acc, valid_f1, valid_precision, valid_recall, alpha_estimate, best_info, last_info


# ==============================================================================================
def save_info_seed(info_save_path: str, best_info: Dict[str, Any], last_info: Dict[str, Any], total_time_sec: float) -> None:
    """
    Save training information to a text file.
    """
    with open(info_save_path, 'w') as f:
        f.write("Best Model Info:\n")
        for key, value in best_info.items():
            f.write(f"{key}: {value}\n")
        f.write("\nLast Epoch Info:\n")
        for key, value in last_info.items():
            f.write(f"{key}: {value}\n")
        f.write(f"\nTotal Training Time (seconds): {total_time_sec}\n")