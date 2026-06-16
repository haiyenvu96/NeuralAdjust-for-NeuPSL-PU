import os
from typing import Sequence, Union
from copy import deepcopy

from torch_geometric.datasets import Planetoid, WebKB, WikipediaNetwork

DEFAULT_PATH_ROOT = "./experiments"

def similarity_data_entity_map(entity_data_file, pair_file_path, similarity_entity_map_positive_path, similarity_entity_map_negative_path):
    
    entity_data_map = {}
    with open(entity_data_file, 'r') as f:
        for row in f:
            c = row.rstrip('\n').split('\t')
            entity_id = int(c[0])
            entity_data_map[entity_id] = {}
            features = list(map(float, c[1:-1]))
            label = int(c[-1])
            entity_data_map[entity_id]['features'] = features
            entity_data_map[entity_id]['label'] = label
    
    pair = set()
    with open(pair_file_path, 'r') as f:
        for row in f:
            c = row.rstrip('\n').split('\t')
            src = int(c[0])
            dst = int(c[1])
            pair.add((src, dst))
    
    def write_file_similarity_label(file_path, pair, entity_data_map, label):
        pair_validation = {} 
        with open(file_path, 'w') as f:
            for (src, dst) in pair:
                validation = 0 if (entity_data_map[src]['label'] == label and entity_data_map[dst]['label'] != label) else 1
                x_src = entity_data_map[src]['features']
                x_dst = entity_data_map[dst]['features']
                feature = x_src + x_dst 
                fields = [src, dst] + feature + [validation]
                line = '\t'.join(map(str, fields)) + '\n'
                f.write(line)
                pair_validation[(src, dst)] = validation
            return pair_validation
    
    positive_propagation_validation = write_file_similarity_label(
        similarity_entity_map_positive_path, pair, entity_data_map, label=1)
    
    negative_propagation_validation = write_file_similarity_label(
        similarity_entity_map_negative_path, pair, entity_data_map, label=0)
    
    return positive_propagation_validation, negative_propagation_validation
    

def create_file_target_for_similarity_predicate(
    pair_file_path: Union[str, Sequence[str]],
    target_similarity_path: str
):
    
    pairs = set()
    with open(pair_file_path, 'r', encoding='utf-8') as f:
        for row in f:
            c = row.rstrip('\n').split('\t')
            if len(c) < 2: continue
            pairs.add((int(c[0]), int(c[1])))  
 
    with open(target_similarity_path, 'w') as f:
        for pair in pairs:
            f.write(f'{pair[0]}\t{pair[1]}\t0\n')
            f.write(f'{pair[0]}\t{pair[1]}\t1\n')

def create_data_for_neural_adjust_link(data, data_name, path_root=DEFAULT_PATH_ROOT, model_name = 'CPE_NeuPSL_DeepPredicate'):
    path_root = os.path.abspath(path_root)
    
    entity_data_file = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', data_name, 'entity-data-map.txt')
    pair_file_path = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', data_name, 'edges.txt')
    target_similarity_path = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', data_name, 'similarity-predicate-target.txt')
    positive_similarity_entity_path = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', data_name, 'similarity-entity-map-positive.txt')
    negative_similarity_entity_path = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', data_name, 'similarity-entity-map-negative.txt')

    positive_propagation_validation, negative_propagation_validation = similarity_data_entity_map(entity_data_file, pair_file_path, positive_similarity_entity_path, negative_similarity_entity_path)
    create_file_target_for_similarity_predicate(pair_file_path, target_similarity_path)

    entity_data_file_test = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', data_name, 'entity-data-map-test.txt')
    pair_file_path_test = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', data_name, 'edges-test.txt')
    target_similarity_path_test = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', data_name, 'similarity-predicate-target-test.txt') 
    positive_similarity_entity_path_test = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', data_name, 'similarity-entity-map-positive-test.txt')
    negative_similarity_entity_path_test = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', data_name, 'similarity-entity-map-negative-test.txt')

    test_positive_propagation_validation, test_negative_propagation_validation = similarity_data_entity_map(entity_data_file_test, pair_file_path_test, positive_similarity_entity_path_test, negative_similarity_entity_path_test)
    create_file_target_for_similarity_predicate(pair_file_path_test, target_similarity_path_test)

    print(f"Number of positive propagation rules in training samples: {len(positive_propagation_validation.keys())} containing {sum(positive_propagation_validation.values())} satisfied rules")
    print(f"Number of negative propagation rules in training samples: {len(negative_propagation_validation.keys())} containing {sum(negative_propagation_validation.values())} satisfied rules")
    print(f"Number of positive propagation rules in test samples: {len(test_positive_propagation_validation.keys())} containing {sum(test_positive_propagation_validation.values())} satisfied rules")
    print(f"Number of negative propagation rules in test samples: {len(test_negative_propagation_validation.keys())} containing {sum(test_negative_propagation_validation.values())} satisfied rules")

    data_preprocessed = deepcopy(data)
    data_preprocessed.positive_propagation_validation = positive_propagation_validation
    data_preprocessed.positive_propagation_validation_test = test_positive_propagation_validation
    data_preprocessed.negative_propagation_validation = negative_propagation_validation
    data_preprocessed.negative_propagation_validation_test = test_negative_propagation_validation

    return data_preprocessed