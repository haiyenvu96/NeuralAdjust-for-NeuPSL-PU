import json
import os
import subprocess
import time

import matplotlib.pyplot as plt
import numpy as np
from outputLoader import OutputLoader
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

DEFAULT_PATH_ROOT = "./experiments"

def _load_rules_from_file(model_output_path):
    if os.path.exists(model_output_path):
        with open(model_output_path, "r") as f:
            rules = [line.strip() for line in f if line.strip()]
        if rules:
            return rules

def create_config_deeppredicate_test(
    model_name: str = "CPE_NeuPSL_DeepPredicate",
    dataset_name: str = "citeseer",
    path_root: str = DEFAULT_PATH_ROOT
) -> None:
    """
    Create a test-only configuration JSON that:
    - Uses only test file paths for inference (no 'learn' paths)
    - Loads the trained model from 'nesy-trained-pu'
    """
    # Paths
    path_root = os.path.abspath(path_root)
    base_path = os.path.join(path_root, model_name, 'knowledge1-inductive','mlp')
    data_path = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', dataset_name)
    model_output_path = os.path.join(data_path, 'results', 'learned_model.txt')
    model_script_path = os.path.join(path_root, model_name, 'model', 'neupsl-model.py::CitationModel')
    load_model_neural_path = os.path.join(data_path, 'saved-networks-simple', 'Neural', 'nesy-trained-pu')
    load_model_similarity_path = os.path.join(data_path, 'saved-networks-simple', 'Similarity', 'nesy-trained-pu')
    output_path = os.path.join(data_path, 'citation-test-only.json')

    entity_data_map_test = os.path.join(data_path, 'entity-data-map-test.txt')
    edges_test_path = os.path.join(data_path, 'edges-test.txt')
    category_target_test_path = os.path.join(data_path, 'category-target-test.txt')
    category_truth_test_path = os.path.join(data_path, 'category-truth-test.txt')

    rules_list = _load_rules_from_file(model_output_path)

    config = {
        "infer": {"options": {"admmreasoner.maxiterations": 5000}},

        "options": {
            "runtime.db.intids": True,
            "runtime.log.level": "TRACE",
            "runtime.learn": False,              # disable learning
            "inference.normalizeWeights": False
        },
        "rules": rules_list,
        "predicates": {
            "Neural/2": {
                "type": "DeepPredicate",
                "options": {
                    "model-path": model_script_path,
                    "entity-data-map-path": entity_data_map_test,
                    "entity-argument-indexes": "0",
                    "class-size": 2,
                    "load-path": load_model_neural_path,
                    "save-path": load_model_neural_path,
                    "simple-learning-rate": 0.0001,
                    "smoothed-learning-rate": 0.0001
                },
                "targets": {
                    "infer": [category_target_test_path]
                }
            },
            "Link/2": {
                "observations": {
                    "infer": [edges_test_path]
                }
            },
            "Similarityp/3": {
                "type": "DeepPredicate",
                "options": {
                    "model-path": os.path.join(base_path, 'model', 'neupsl-model-Similarity.py::SimilarityModel'),
                    "entity-data-map-path": os.path.join(data_path, 'similarity-entity-map-positive-test.txt'),
                    "entity-argument-indexes": "0,1",
                    "class-size": 2,
                    "load-path": os.path.join(data_path, 'saved-networks-simple', 'Similarity-positive', 'initial-model-pu'),
                    "save-path": os.path.join(data_path, 'saved-networks-simple', 'Similarity-positive', 'nesy-trained-pu'),
                    "simple-learning-rate": 0.0001,
                    "smoothed-learning-rate": 0.0001
                },
                "targets": {
                    "learn": [
                        os.path.join(data_path, 'similarity-predicate-target-test.txt')
                    ],
                    "infer": [
                        os.path.join(data_path, 'similarity-predicate-target-test.txt')
                    ]
                }
            },
            "Similarityn/3": {
                "type": "DeepPredicate",
                "options": {
                    "model-path": os.path.join(base_path, 'model', 'neupsl-model-Similarity.py::SimilarityModel'),
                    "entity-data-map-path": os.path.join(data_path, 'similarity-entity-map-negative-test.txt'),
                    "entity-argument-indexes": "0,1",
                    "class-size": 2,
                    "load-path": os.path.join(data_path, 'saved-networks-simple', 'Similarity-negative', 'initial-model-pu'),
                    "save-path": os.path.join(data_path, 'saved-networks-simple', 'Similarity-negative', 'nesy-trained-pu'),
                    "simple-learning-rate": 0.0001,
                    "smoothed-learning-rate": 0.0001
                },
                "targets": {
                    "learn": [
                        os.path.join(data_path, 'similarity-predicate-target-test.txt')
                    ],
                    "infer": [
                        os.path.join(data_path, 'similarity-predicate-target-test.txt')
                    ]
                }
            },
            "HasCat/2": {
                "evaluations": [
                    {
                        "evaluator": "CategoricalEvaluator",
                        "options": {"categoricalevaluator.categoryindexes": 1}
                    }
                ],
                "targets": {
                    "infer": [category_target_test_path]
                },
                "truth": {
                    "infer": [category_truth_test_path]
                }
            }
        }
    }

    with open(output_path, "w") as f:
        json.dump(config, f, indent=2)

def create_config_test(
    model_name: str = "CPE_NeuPSL_PU",
    dataset_name: str = "citeseer",
    path_root: str = DEFAULT_PATH_ROOT
) -> None:
    """
    Create a test-only configuration JSON that:
    - Uses only test file paths for inference (no 'learn' paths)
    - Loads the trained model from 'nesy-trained-pu'
    """
        # Paths
    path_root = os.path.abspath(path_root)
    data_path = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', dataset_name)
    model_output_path = os.path.join(data_path, 'learned_model.txt')
    model_script_path = os.path.join(path_root, model_name, 'model', 'neupsl-model.py::CitationModel')
    load_model_neural_path = os.path.join(data_path, 'saved-networks-simple', 'nesy-trained-pu')
    output_path = os.path.join(data_path, 'citation-test-only.json')

    entity_data_map_test = os.path.join(data_path, 'entity-data-map-test.txt')
    edges_test_path = os.path.join(data_path, 'edges-test.txt')
    category_target_test_path = os.path.join(data_path, 'category-target-test.txt')
    category_truth_test_path = os.path.join(data_path, 'category-truth-test.txt')

    rules_list = _load_rules_from_file(model_output_path)

    config = {
        "infer": {"options": {"admmreasoner.maxiterations": 5000}},

        "options": {
            "runtime.db.intids": True,
            "runtime.log.level": "TRACE",
            "runtime.learn": False,              # disable learning
            "inference.normalizeWeights": False
        },
        "rules": rules_list,
        "predicates": {
            "Neural/2": {
                "type": "DeepPredicate",
                "options": {
                    "model-path": model_script_path,
                    "entity-data-map-path": entity_data_map_test,
                    "entity-argument-indexes": "0",
                    "class-size": 2,
                    "load-path": load_model_neural_path,
                    "save-path": load_model_neural_path,
                    "simple-learning-rate": 0.0001,
                    "smoothed-learning-rate": 0.0001
                },
                "targets": {
                    "infer": [category_target_test_path]
                }
            },
            "Link/2": {
                "observations": {
                    "infer": [edges_test_path]
                }
            },
            "HasCat/2": {
                "evaluations": [
                    {
                        "evaluator": "CategoricalEvaluator",
                        "options": {"categoricalevaluator.categoryindexes": 1}
                    }
                ],
                "targets": {
                    "infer": [category_target_test_path]
                },
                "truth": {
                    "infer": [category_truth_test_path]
                }
            }
        }
    }

    with open(output_path, "w") as f:
        json.dump(config, f, indent=2)

def predict_test_set(
    model_name: str = "CPE_NeuPSL_PU",
    dataset_name: str = "citeseer",
    path_root: str = DEFAULT_PATH_ROOT
) -> None:
    """
    Run PSL inference on the test set using the test-only configuration.
    Expects citation-test-only.json to exist under the dataset's data folder.
    """
    path_root = os.path.abspath(path_root)
    data_path = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', dataset_name)
    config_path = os.path.join(data_path, 'citation-test-only.json')
    output_path = os.path.join(data_path, 'inferred-predicates', 'test-only')

    os.makedirs(output_path, exist_ok=True)

    subprocess.run([
        "conda", "run", "-n", "npsl39", "python", "neupsl_train.py", config_path, output_path
    ], check=True)

def get_prediction_and_result_on_test_set(
    model_name: str = "CPE_NeuPSL_PU",
    dataset_name: str = "citeseer",
    path_root: str = DEFAULT_PATH_ROOT
):
    """
    Load test-set predictions from inferred-predicates/test-only/HASCAT.txt and
    ground-truth from category-truth-test.txt, then compute accuracy and F1.

    Returns:
        preds (np.ndarray), truth (np.ndarray), accuracy (float), f1 (float)
    """
    os.path.join(path_root, model_name, 'knowledge1-inductive','mlp')
    path_root = os.path.abspath(path_root)
    data_path = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', dataset_name)

    inferred_file_path = os.path.join(data_path, 'inferred-predicates', 'test-only', 'HASCAT.txt')
    truth_path = os.path.join(data_path, 'category-truth-test.txt')

    if not os.path.exists(inferred_file_path):
        raise FileNotFoundError(f"Predictions not found: {inferred_file_path}. Run predict_test_set() first.")
    if not os.path.exists(truth_path):
        raise FileNotFoundError(f"Truth file not found: {truth_path}.")

    pred_loader = OutputLoader(inferred_file_path)
    pred_loader.load_file()
    dict_preds = pred_loader.get_predictions()

    truth_loader = OutputLoader(truth_path)
    truth_loader.load_file()
    dict_truth = truth_loader.get_predictions()

    common_keys = sorted(set(dict_preds.keys()) & set(dict_truth.keys()))
    if not common_keys:
        raise ValueError("No overlapping keys between predictions and truth.")

    list_preds = [dict_preds[k] for k in common_keys]
    list_truth = [dict_truth[k] for k in common_keys]

    preds = np.array(list_preds)
    truth = np.array(list_truth)

    acc = accuracy_score(truth, preds)
    f1 = f1_score(truth, preds)
    precision = precision_score(truth, preds)
    recall = recall_score(truth, preds)

    return preds, truth, precision, recall, acc, f1

def run_test_and_save(model_name, data_name, result_dir_seed, path_root=DEFAULT_PATH_ROOT):
    """
    Run test-time inference, save metrics JSON and confusion matrix.
    Returns: total_time_test, precision, recall, acc, f1
    """
    start_time_test = time.time()

    # Pick proper test config for the model
    if "DeepPredicate" in model_name:
        create_config_deeppredicate_test(model_name, data_name, path_root=path_root)
    else:
        create_config_test(model_name, data_name, path_root=path_root)

    predict_test_set(model_name, data_name, path_root=path_root)
    preds, truth, precision, recall, acc, f1 = get_prediction_and_result_on_test_set(
        model_name, data_name, path_root=path_root
    )
    total_time_test = time.time() - start_time_test
    print(f"[{model_name}] Total testing time: {total_time_test:.2f}s")
    print(f"Test set results - Accuracy: {acc}, F1-score: {f1}")

    

    # Confusion matrix
    disp = ConfusionMatrixDisplay(confusion_matrix=confusion_matrix(truth, preds))
    disp.plot()
    cm_path = os.path.join(result_dir_seed, 'confusion_matrix.png')
    plt.savefig(cm_path)
    plt.close()
    print(f"[{model_name}] Saved confusion matrix to: {cm_path}")

    return total_time_test, precision, recall, acc, f1

def save_results_json(info_save_path, best_info, last_info, acc, f1, precision, recall, total_time_sec, total_time_test):
    # Save only the best epoch info to JSON
    with open(info_save_path, 'w') as f:
        json.dump({
            "best_info_train": best_info,
            "last_info_train": last_info,
            "total_time_sec": round(total_time_sec, 2),
            "total_time_test": round(total_time_test, 2),
            "acc_on_test_set": acc,
            "f1_on_test_set": f1,
            "precision_on_test_set": precision,
            "recall_on_test_set": recall
        }, f, indent=2)