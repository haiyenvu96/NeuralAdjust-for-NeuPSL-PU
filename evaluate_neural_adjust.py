"""
Evaluation script for NeuralAdjust models on positive and negative propagation rules.
This script loads trained models, computes metrics, and generates distribution plots.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from create_pu_data import create_pu_inductive
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from util_neupsl_deeppredicate_transductive import create_data_for_neural_adjust_link

DEFAULT_PATH_ROOT = './experiments'

def get_predictions(data, model_type, data_type, path_root=DEFAULT_PATH_ROOT):
    if model_type == 'positive':
        predicate_file = 'SIMILARITYP.txt'
    else:
        predicate_file = 'SIMILARITYN.txt'
    if  data_type == 'unlabeled':
        inferred_file_path = os.path.join(
            path_root,
            'CPE_NeuPSL_DeepPredicate',
            'knowledge1-transductive',
            'mlp',
            'data',
            data.name,
            'inferred-predicates',
            predicate_file,
        )
    else:  # test data
        inferred_file_path = os.path.join(
            path_root,
            'CPE_NeuPSL_DeepPredicate',
            'knowledge1-transductive',
            'mlp',
            'data',
            data.name,
            'inferred-predicates',
            f"test-only",
            predicate_file,
        )

    with open(inferred_file_path, 'r') as f:
        lines = f.readlines()
    
    dict_predictions = {}
    for line in lines:
        parts = line.strip().split('\t')
        if int(parts[2]) == 1:
            dict_predictions[(int(parts[0]), int(parts[1]))] = float(parts[3])
    
    predictions = []
    labels = []
    for pair in dict_predictions:
        predictions.append(dict_predictions[pair])
        if data_type == 'unlabeled':
            labels.append(data.positive_propagation_validation[pair] if model_type == 'positive' else data.negative_propagation_validation[pair])
        else:
            labels.append(data.positive_propagation_validation_test[pair] if model_type == 'positive' else data.negative_propagation_validation_test[pair])                                                       
    return predictions, labels
        


def plot_distribution(data, model_type, data_type, path_root=DEFAULT_PATH_ROOT, save_path='./plots/inductive'):

    predictions, labels = get_predictions(data, model_type, data_type, path_root=path_root)
    predictions = np.array(predictions)
    labels_array = np.array(labels)
    predictions_label_0 = predictions[labels_array == 0]
    predictions_label_1 = predictions[labels_array == 1]

    # Divide into 2 subfigures with the same title
    if model_type == 'positive':
        title = f'Positive Propagation Rule Predictions for NeuralAdjust on {data_type.capitalize()} Data'
        save_name = f'positive_propagation_{data_type}_distribution.png'
    else:
        title = f'Negative Propagation Rule Predictions for NeuralAdjust on {data_type.capitalize()} Data'
        save_name = f'negative_propagation_{data_type}_distribution.png'

    # Create 2 subplots
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot label 0 (Unsatisfied Rules)
    axes[0].hist(predictions_label_0, bins=10, alpha=0.7, color='blue')
    axes[0].set_xlabel('Predicted Scores')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Unsatisfied Rules (in Ground Truth)')

    # Plot label 1 (Satisfied Rules)
    axes[1].hist(predictions_label_1, bins=50, alpha=0.7, color='orange')
    axes[1].set_xlabel('Predicted Scores')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Satisfied Rules (in Ground Truth)')
    fig.suptitle(title)
    
    # Save the plot
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    plt.savefig(os.path.join(save_path, save_name))
    plt.close()
    print(f"Plot saved: {os.path.join(save_path, save_name)}")


