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

def create_data_for_neural_adjust_link(data, data_name, model_name = 'CPE_NeuPSL_DeepPredicate', path_root=DEFAULT_PATH_ROOT):
    path_root = os.path.abspath(path_root)
    
    entity_data_file = os.path.join(path_root, model_name, 'knowledge1-transductive', 'mlp', 'data', data_name, 'entity-data-map.txt')
    pair_file_path = os.path.join(path_root, model_name, 'knowledge1-transductive', 'mlp', 'data', data_name, 'edges.txt')
    target_similarity_path = os.path.join(path_root, model_name, 'knowledge1-transductive', 'mlp', 'data', data_name, 'similarity-predicate-target.txt')
    positive_similarity_entity_path = os.path.join(path_root, model_name, 'knowledge1-transductive', 'mlp', 'data', data_name, 'similarity-entity-map-positive.txt')
    negative_similarity_entity_path = os.path.join(path_root, model_name, 'knowledge1-transductive', 'mlp', 'data', data_name, 'similarity-entity-map-negative.txt')

    positive_propagation_validation, negative_propagation_validation = similarity_data_entity_map(entity_data_file, pair_file_path, positive_similarity_entity_path, negative_similarity_entity_path)
    create_file_target_for_similarity_predicate(pair_file_path, target_similarity_path)

    print(f"Number of positive propagation rules in training samples: {len(positive_propagation_validation.keys())} containing {sum(positive_propagation_validation.values())} satisfied rules")
    print(f"Number of negative propagation rules in training samples: {len(negative_propagation_validation.keys())} containing {sum(negative_propagation_validation.values())} satisfied rules")

    data_preprocessed = deepcopy(data)
    data_preprocessed.positive_propagation_validation = positive_propagation_validation
    data_preprocessed.negative_propagation_validation = negative_propagation_validation

    return data_preprocessed
# ======================================================================================================================
def create_target_file_for_path(model_name, data_set: str, data_root='./graph-data', path_root=DEFAULT_PATH_ROOT):
    path_root = os.path.abspath(path_root)
    
    if data_set == 'cornell':
        data = WebKB(root=data_root, name='Cornell')[0]
    elif data_set == 'texas':
        data = WebKB(root=data_root, name='Texas')[0]
    elif data_set == 'wisconsin':
        data = WebKB(root=data_root, name='Wisconsin')[0]
    elif data_set == 'cora':
        data = Planetoid(root=data_root, name='Cora')[0]
    elif data_set == 'citeseer':
        data = Planetoid(root=data_root, name='Citeseer')[0]
    elif data_set == 'chameleon':
        data = WikipediaNetwork(root=data_root, name='Chameleon')[0]
    elif data_set == 'pubmed':
        data = Planetoid(root=data_root, name='Pubmed')[0]
    else:
        raise ValueError(f"Unknown dataset: {data_set}")

    edge_index = data.edge_index[:, data.edge_index[0] < data.edge_index[1]]
    num_edges = edge_index.shape[1]

    # Build adjacency list for fast lookup
    from collections import defaultdict
    adj = defaultdict(set)
    for i in range(num_edges):
        src = int(edge_index[0, i])
        dst = int(edge_index[1, i])
        adj[src].add(dst)

    triplets = []
    for node1 in list(adj):
        for node2 in list(adj[node1]):
            for node3 in list(adj[node2]):
                triplets.append((node1, node2, node3))

    # Save triplets to file
    target_path = os.path.join(path_root, model_name, 'knowledge2-transductive', 'mlp', 'data', data_set, 'path-target.txt')
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    with open(target_path, 'w') as f:
        for t in triplets:
            f.write(f"{t[0]}\t{t[1]}\t{t[2]}\t0\n")
            f.write(f"{t[0]}\t{t[1]}\t{t[2]}\t1\n")
    print(f"Saved {len(triplets)} triplets to {target_path}")
    return triplets

def create_data_map_file_for_path(triplets, model_name, data_set: str, data_root='./graph-data', path_root=DEFAULT_PATH_ROOT):
    path_root = os.path.abspath(path_root)
    
   # Load dataset

    if data_set == 'cornell':
        data = WebKB(root=data_root, name='Cornell')[0]
    elif data_set == 'texas':
        data = WebKB(root=data_root, name='Texas')[0]
    elif data_set == 'wisconsin':
        data = WebKB(root=data_root, name='Wisconsin')[0]
    elif data_set == 'cora':
        data = Planetoid(root=data_root, name='Cora')[0]
    elif data_set == 'citeseer':
        data = Planetoid(root=data_root, name='Citeseer')[0]
    elif data_set == 'chameleon':
        data = WikipediaNetwork(root=data_root, name='Chameleon')[0]
    elif data_set == 'pubmed':
        data = Planetoid(root=data_root, name='Pubmed')[0]
    else:
        raise ValueError(f"Unknown dataset: {data_set}")

    path_data_map = os.path.join(path_root, model_name, 'knowledge2-transductive', 'mlp', 'data', data_set, 'path-data-map.txt')
    
    path_map = triplets

    count = 0
    features = []
    labels = []
    data_feature = data.x.tolist()  
    data_label = data.y.tolist() 

    with open(path_data_map, 'w') as f: 
        for (entity_id1, entity_id2, entity_id3) in path_map:
            
            label1 = data_label[entity_id1]
            label2 = data_label[entity_id2]
            label3 = data_label[entity_id3]
            
            features1 = data_feature[entity_id1]
            features2 = data_feature[entity_id2]
            features3 = data_feature[entity_id3]
            feature = features1 + features2 + features3

            
            if label1 == label3 and label2 != label3:
                label = 0
                count += 1 
            else:
                label = 1
            # Fix: f-string cannot have a backslash in the expression, so use str.join outside
            
            feature_str = "\t".join(map(str, feature))
            f.write(f'{entity_id1}\t{entity_id2}\t{entity_id3}\t{feature_str}\t{label}\n')
            features.append(feature)
            labels.append(label)
                        
        print(f'Processed {len(triplets)} communities containing {count} invalid communities.')

        return features, labels
    
def create_data_for_neural_adjust_path(model_name: str, data_set: str, path_root=DEFAULT_PATH_ROOT):
    path_root = os.path.abspath(path_root)
    triplets = create_target_file_for_path(model_name, data_set, path_root=path_root)
    create_data_map_file_for_path(triplets, model_name, data_set, path_root=path_root)