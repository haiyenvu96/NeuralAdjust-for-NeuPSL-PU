import json
import os
import subprocess

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from outputLoader import OutputLoader

DEFAULT_PATH_ROOT = "./experiments"


def create_data_files(data, model_name, path_root=DEFAULT_PATH_ROOT):
    
    path_root = os.path.abspath(path_root)
    final_path = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', data.name)
    
    if not os.path.exists(final_path):
        os.makedirs(final_path) 
    # edges.txt
    edges = data.train_edges
    file_name = 'edges.txt'
    file_path = os.path.join(final_path, file_name)
    with open(file_path, 'w') as f:
        for edge in edges:
            f.write(f"{edge[0]}\t{edge[1]}\n")
    edges_test = data.test_edges
    file_name = 'edges-test.txt'
    file_path = os.path.join(final_path, file_name)
    with open(file_path, 'w') as f:
        for edge in edges_test:
            f.write(f"{edge[0]}\t{edge[1]}\n")

    # entity-data-map.txt
    feature_vectors = data.x.tolist()
    entity_data_map = []
    for i in range(len(feature_vectors)):
        if i in data.positive_samples:
            entity_data = [i] + feature_vectors[i] + [1]
        else:
            entity_data = [i] + feature_vectors[i] + [0]
        entity_data_map.append(entity_data)
    
    file_name = 'entity-data-map.txt'
    file_path = os.path.join(final_path, file_name)
    with open(file_path, 'w') as f:
        for sample in entity_data_map:
            if sample[0] in data.train_idx:
                f.write('\t'.join(map(str, sample)) + '\n')
    file_name = 'entity-data-map-test.txt'
    file_path = os.path.join(final_path, file_name)
    with open(file_path, 'w') as f:
        for sample in entity_data_map:
            if sample[0] in data.test_idx:
                f.write('\t'.join(map(str, sample)) + '\n')

    # category-target-train.txt
    file_name = 'category-target-train.txt'
    file_path = os.path.join(final_path, file_name)
    with open(file_path, 'w') as f:
        for sample in data.P:
            f.write(f"{sample}\t0\n")
            f.write(f"{sample}\t1\n")

    # category-target-latent.txt
    file_name = 'category-target-latent.txt'
    file_path = os.path.join(final_path, file_name)
    with open(file_path, 'w') as f:
        for sample in data.U:
            f.write(f"{sample}\t0\n")
            f.write(f"{sample}\t1\n")

    # category-target-test.txt
    file_name = 'category-target-test.txt'
    file_path = os.path.join(final_path, file_name)
    with open(file_path, 'w') as f:
        for sample in data.test_idx:
            f.write(f"{sample}\t0\n")
            f.write(f"{sample}\t1\n")

    # category-truth-train.txt
    file_name = 'category-truth-train.txt'
    file_path = os.path.join(final_path, file_name)
    with open(file_path, 'w') as f:
        for sample in range(len(data.temporary_label)):
            if data.temporary_label[sample] == 0:
                f.write(f"{sample}\t0\t1\n")
                f.write(f"{sample}\t1\t0\n")
            else:
                f.write(f"{sample}\t0\t0\n")
                f.write(f"{sample}\t1\t1\n")
                
    # category-truth-latent.txt
    file_name = 'category-truth-latent.txt'
    file_path = os.path.join(final_path, file_name)
    with open(file_path, 'w') as f:
        for sample in data.train_idx:
            if data.y[sample] == 0:
                f.write(f"{sample}\t0\t1\n")
                f.write(f"{sample}\t1\t0\n")
            else:
                f.write(f"{sample}\t0\t0\n")
                f.write(f"{sample}\t1\t1\n")
    
    # category-truth-test.txt
    file_name = 'category-truth-test.txt'
    file_path = os.path.join(final_path, file_name)
    with open(file_path, 'w') as f:
        for sample in data.test_idx:
            if data.y[sample] == 0:
                f.write(f"{sample}\t0\t1\n")
                f.write(f"{sample}\t1\t0\n")
            else:
                f.write(f"{sample}\t0\t0\n")
                f.write(f"{sample}\t1\t1\n")

def create_data_file_test(data, model_name, path_root=DEFAULT_PATH_ROOT):
    path_root = os.path.abspath(path_root)
    final_path = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', data.name)
    
    if not os.path.exists(final_path):
        os.makedirs(final_path) 

    # category-truth-test.txt
    file_name = 'category-truth-test.txt'
    file_path = os.path.join(final_path, file_name)
    with open(file_path, 'w') as f:
        for sample in data.test_idx:
            if data.y[sample] == 0:
                f.write(f"{sample}\t0\t1\n")
                f.write(f"{sample}\t1\t0\n")
            else:
                f.write(f"{sample}\t0\t0\n")
                f.write(f"{sample}\t1\t1\n")
    # category-target-test.txt
    file_name = 'category-target-test.txt'
    file_path = os.path.join(final_path, file_name)
    with open(file_path, 'w') as f:
        for sample in data.test_idx:
            f.write(f"{sample}\t0\n")
            f.write(f"{sample}\t1\n")
    
    # edges-test.txt
    file_name = 'edges-test.txt'    
    file_path = os.path.join(final_path, file_name)
    with open(file_path, 'w') as f:
        for edge in data.test_edges:
            f.write(f"{edge[0]}\t{edge[1]}\n")



def create_weight_instance_rule(data, model_name, path_root=DEFAULT_PATH_ROOT):
    path_root = os.path.abspath(path_root)
    weight_learning_path = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', data.name, 'learned_model.txt')

    edge_index = data.edge_index
    edges = list(zip(edge_index[0].tolist(), edge_index[1].tolist()))
    with open(weight_learning_path, 'w') as f:
        f.write(f'1.0: 1.0 * NEURAL(Paper, Label) + -1.0 * HASCAT(Paper, Label) = 0.0 ^2\n')
        for edge in edges:
            f.write(f"1.0: 0.0 * LINK('{edge[0]}', '{edge[1]}') + 1.0 * HASCAT('{edge[0]}', Label) + -1.0 * HASCAT('{edge[1]}', Label) = 0.0 ^2 \n")
        f.write('1.0 * HASCAT(Paper, +Label) = 1.0 .')



def rank_inputs(epoch, data, model_name, alpha, path_root=DEFAULT_PATH_ROOT):
    path_root = os.path.abspath(path_root)
    inferred_file_path = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', data.name, 'inferred-predicates', 'HASCAT.txt')
    output_loader = OutputLoader(inferred_file_path)
    output_loader.load_file()
    outputs = output_loader.get_probability()
    
    sorted_u = sorted(data.U, key=lambda idx: outputs.get(idx, {}).get(1, 0.0))
    u_size = len(data.U)
    temporary_negative_sample = sorted_u[:u_size - int(alpha*u_size)]         
    
    return temporary_negative_sample


def write_file_tempory_truth_train(data, temporary_negative_sample, model_name, path_root=DEFAULT_PATH_ROOT):
    path_root = os.path.abspath(path_root)
    temporary_truth_train_path = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', data.name, 'category-truth-train.txt')

    with open(temporary_truth_train_path, 'w') as f:
        for sample in data.P:
            f.write(f"{sample}\t0\t0\n")
            f.write(f"{sample}\t1\t1\n")
        for sample in temporary_negative_sample:
            f.write(f"{sample}\t0\t1\n")
            f.write(f"{sample}\t1\t0\n")


def update_config(epoch, learned_model_path, config_path, model_name, data, output_path=None, path_root=DEFAULT_PATH_ROOT):
    path_root = os.path.abspath(path_root)
    with open(config_path, "r") as f:
        config = json.load(f)

#     # Read rules from learned_model.txt
#     with open(learned_model_path, "r") as f:
#         new_rules = [line.strip() for line in f if line.strip()]

#     # Replace the rules
#     config["rules"] = new_rules
    
    
    # Update the load path of the predicate Neural
    if epoch > 0:
        config["predicates"]["Neural/2"]["options"]["load-path"] = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', data.name, 'saved-networks-simple', 'nesy-trained-pu')
    
    # Save to output_path or overwrite original
    save_path = output_path if output_path else config_path
    with open(save_path, "w") as f:
        json.dump(config, f, indent=2)

def update_config_deeppredicate(epoch, learned_model_path, config_path, model_name, data, output_path=None, path_root=DEFAULT_PATH_ROOT):
    path_root = os.path.abspath(path_root)
    with open(config_path, "r") as f:
        config = json.load(f)   
    
    # Update the load path of the predicate Neural
    if epoch > 0:
        config["predicates"]["Neural/2"]["options"]["load-path"] = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', data.name, 'saved-networks-simple', 'Neural', 'nesy-trained-pu')
        config["predicates"]["Similarityp/3"]["options"]["load-path"] = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', data.name, 'saved-networks-simple', 'Similarity-positive', 'nesy-trained-pu')
        config["predicates"]["Similarityn/3"]["options"]["load-path"] = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', data.name, 'saved-networks-simple', 'Similarity-negative', 'nesy-trained-pu')            
    
    # Save to output_path or overwrite original
    save_path = output_path if output_path else config_path
    with open(save_path, "w") as f:
        json.dump(config, f, indent=2)


def train_PU_discard(epoch, data, temporary_negative_sample, model_name, show_bar=False, path_root=DEFAULT_PATH_ROOT):
    path_root = os.path.abspath(path_root)
    if show_bar:     
        print('\nTrain Epoch: %d' % epoch)
 
    write_file_tempory_truth_train(data, temporary_negative_sample, model_name, path_root=path_root)

    learned_model_path = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', data.name, 'learned_model.txt')
    config_path = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', data.name, 'citation-test.json')
    output_path = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', data.name, 'inferred-predicates')

    if model_name == "CPE_NeuPSL_Weight_instance_learning":
        update_config(epoch, learned_model_path, config_path, model_name, data, path_root=path_root)
        # print('warning')
    elif epoch > 0:
        if model_name == "CPE_NeuPSL_DeepPredicate":
            update_config_deeppredicate(epoch, learned_model_path, config_path, model_name, data, path_root=path_root)
        else:
            update_config(epoch, learned_model_path, config_path, model_name, data, path_root=path_root)
    
    subprocess.run([
        "conda", "run", "-n", "npsl39", "python", "neupsl_train.py", config_path, output_path
    ], check=True)
    


def validate(data, model_name, show_bar=False, path_root=DEFAULT_PATH_ROOT):
    path_root = os.path.abspath(path_root)
    preds, truth = get_unlabeled_preds(data, model_name, path_root=path_root)
    valid_acc = accuracy_score(truth, preds)
    valid_f1 = f1_score(truth, preds)
    valid_precision = precision_score(truth, preds)
    valid_recall = recall_score(truth, preds)
    
    return valid_acc, valid_f1, valid_precision, valid_recall


def get_unlabeled_preds(data, model_name, path_root=DEFAULT_PATH_ROOT):
    path_root = os.path.abspath(path_root)
    inferred_file_path = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', data.name, 'inferred-predicates', 'HASCAT.txt')
    output_loader = OutputLoader(inferred_file_path)
    output_loader.load_file()
    dict_preds = output_loader.get_predictions()

    truth_latent_path = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', data.name, 'category-truth-latent.txt')
    truth_loader = OutputLoader(truth_latent_path)
    truth_loader.load_file()
    dict_truth = truth_loader.get_predictions()
        
    list_preds = []
    list_truth = []
    
    for idx in data.U:
        # if idx in unlabeled_valid:
        assert idx in dict_preds.keys()
        assert idx in dict_truth.keys()
      
        list_preds.append(dict_preds[idx])
        list_truth.append(dict_truth[idx])
        
    preds = np.array(list_preds)
    truth = np.array(list_truth)

    return preds, truth


def p_probs(epoch, data, model_name, path_root=DEFAULT_PATH_ROOT):

    inferred_file_path = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', data.name, 'inferred-predicates', 'HASCAT.txt')
    output_loader = OutputLoader(inferred_file_path)
    output_loader.load_file()
    dict_preds = output_loader.get_probability()

    probs = [dict_preds[idx][1] for idx in data.P if 1 in dict_preds[idx]]
    pprobs = np.array(probs)

    return pprobs

def u_probs(epoch, data, model_name, path_root=DEFAULT_PATH_ROOT):

    inferred_file_path = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', data.name, 'inferred-predicates', 'HASCAT.txt')

    output_loader = OutputLoader(inferred_file_path)
    output_loader.load_file()
    dict_preds = output_loader.get_probability()
    probs = [dict_preds[idx][1] for idx in data.U if 1 in dict_preds[idx]]
    
    pu_probs = np.array(probs)
    pu_targets = data.y[data.U].detach().cpu().numpy()
    
    return pu_probs, pu_targets

def DKW_bound(x,y,t,m,n,delta=0.1, gamma= 0.01):

    temp = np.sqrt(np.log(4/delta)/2/n) + np.sqrt(np.log(4/delta)/2/m)
    bound = temp*(1+gamma)/(y/n)

    estimate = t

    return estimate, t - bound, t + bound
    
def BBE_estimator(pdata_probs, udata_probs, udata_targets):

    p_indices = np.argsort(pdata_probs)
    sorted_p_probs = pdata_probs[p_indices]
    u_indices = np.argsort(udata_probs)
    sorted_u_probs = udata_probs[u_indices]
    sorted_u_targets = udata_targets[u_indices]

    sorted_u_probs = sorted_u_probs[::-1]
    sorted_p_probs = sorted_p_probs[::-1]
    sorted_u_targets = sorted_u_targets[::-1]
    num = len(sorted_u_probs)

    estimate_arr = []

    upper_cfb = []
    lower_cfb = []            

    i = 0
    j = 0
    num_u_samples = 0

    while (i < num):
        start_interval =  sorted_u_probs[i]   
        k = i 
        if (i<num-1 and start_interval> sorted_u_probs[i+1]): 
            pass
        else: 
            i += 1
            continue
        if (sorted_u_targets[i]==1):
            num_u_samples += 1

        while ( j<len(sorted_p_probs) and sorted_p_probs[j] >= start_interval):
            j+= 1

        if j>1 and i > 1:
            t = (i)*1.0*len(sorted_p_probs)/j/len(sorted_u_probs)
            estimate, lower , upper = DKW_bound(i, j, t, len(sorted_u_probs), len(sorted_p_probs))
            estimate_arr.append(estimate)
            upper_cfb.append( upper)
            lower_cfb.append( lower)
        i+=1

    if (len(upper_cfb) != 0): 
        idx = np.argmin(upper_cfb)
        mpe_estimate = estimate_arr[idx]

        return mpe_estimate, lower_cfb, upper_cfb
    else: 
        return 0.0, 0.0, 0.0
    
# Helper to load PSL rules from learned_model.txt
def _load_rules_from_file(model_output_path):
    if os.path.exists(model_output_path):
        with open(model_output_path, "r") as f:
            rules = [line.strip() for line in f if line.strip()]
        if rules:
            return rules
    # Fallback default rules if file missing/empty
    return [
        "1.0: 1.0 * NEURAL(Paper, Label) + -1.0 * HASCAT(Paper, Label) = 0.0 ^2",
        "1.0: LINK(Paper1, Paper2) & HASCAT(Paper1, '0') >> HASCAT(Paper2, '0') ^2",
        "1.0: LINK(Paper1, Paper2) & HASCAT(Paper1, '1') >> HASCAT(Paper2, '1') ^2",
        "1.0 * HASCAT(Paper, +Label) = 1.0 ."
    ]

def create_config(
    model_name: str = "CPE_NeuPSL_PU",
    dataset_name: str = "citeseer",
    path_root: str = DEFAULT_PATH_ROOT
) -> None:
    
    """
    Create and write a configuration JSON for a NeuPSL model.

    Args:
        output_path (str): Output JSON file path.
        model_name (str): Name of the model directory.
        dataset_name (str): Name of the dataset (used in data paths).
    """
    
    # Define paths
    path_root = os.path.abspath(path_root)
    data_path = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', dataset_name)
    model_output_path = os.path.join(data_path, 'learned_model.txt')
    model_script_path = os.path.join(path_root, model_name, 'model', 'neupsl-model.py::CitationModel')
    output_path = os.path.join(data_path, 'citation-test.json')
    load_model_path = os.path.join(data_path, 'saved-networks-simple', 'initial-model-pu')
    saved_model_path = os.path.join(data_path, 'saved-networks-simple', 'nesy-trained-pu')
    entity_data_map_path = os.path.join(data_path, 'entity-data-map.txt')
    category_truth_train_path = os.path.join(data_path, 'category-truth-train.txt')
    category_target_train_path = os.path.join(data_path, 'category-target-train.txt')
    category_target_latent_path = os.path.join(data_path, 'category-target-latent.txt')
    category_truth_latent_path = os.path.join(data_path, 'category-truth-latent.txt')
    edges_path = os.path.join(data_path, 'edges.txt')

    # Load rules from learned_model.txt
    rules_list = [
        "1.0: 1.0 * NEURAL(Paper, Label) + -1.0 * HASCAT(Paper, Label) = 0.0 ^2",
        "1.0: LINK(Paper1, Paper2) & HASCAT(Paper1, '0') >> HASCAT(Paper2, '0') ^2",
        "1.0: LINK(Paper1, Paper2) & HASCAT(Paper1, '1') >> HASCAT(Paper2, '1') ^2",
        "1.0 * HASCAT(Paper, +Label) = 1.0 ."
    ]


    config = {
        "infer": {
            "options": {
                "admmreasoner.maxiterations": 10000
            }
        },
        "learn": {
            "options": {
                "admmreasoner.maxiterations": 500
            }
        },
        "options": {
            "runtime.db.intids": True,
            "runtime.log.level": "TRACE",
            "runtime.learn.method": "Energy",
            "runtime.learn.output.model.path": model_output_path,
            "categoricalevaluator.defaultpredicate": "HasCat",
            "admmreasoner.computeperiod": 1,
            "admmreasoner.epsilonabs": 1e-06,
            "admmreasoner.epsilonrel": 0.0001,
            "admmreasoner.stepsize": 1.0,
            "gradientdescent.numsteps": 100,
            "gradientdescent.runfulliterations": True,
            "gradientdescent.stepsize": 0.01,
            "inference.normalizeWeights": False
        },
        "rules": rules_list,
        "predicates": {
            "Neural/2": {
                "type": "DeepPredicate",
                "options": {
                    "model-path": model_script_path,
                    "entity-data-map-path": entity_data_map_path,
                    "entity-argument-indexes": "0",
                    "class-size": 2,
                    "load-path": load_model_path,
                    "save-path": saved_model_path,
                    "simple-learning-rate": 0.001,
                    "smoothed-learning-rate": 0.001
                },
                "targets": {
                    "learn": [
                        category_target_train_path,
                        category_target_latent_path
                    ],
                    "infer": [
                        category_target_train_path,
                        category_target_latent_path
                    ]
                }
            },
            "Link/2": {
                "observations": {
                    "learn": [edges_path],
                    "infer": [edges_path]
                }
            },
            "HasCat/2": {
                "evaluations": [
                    {
                        "evaluator": "CategoricalEvaluator",
                        "options": {
                            "categoricalevaluator.categoryindexes": 1
                        }
                    }
                ],
                "targets": {
                    "learn": [
                        category_target_train_path,
                        category_target_latent_path
                    ],
                    "infer": [
                        category_target_train_path,
                        category_target_latent_path
                    ]
                },
                "truth": {
                    "learn": [category_truth_train_path],
                    "infer": []
                }
            }
        }
    }

    with open(output_path, "w") as f:
        json.dump(config, f, indent=2)

def create_config_deeppredicate(
    model_name: str = "CPE_NeuPSL_DeepPredicate",
    dataset_name: str = "citeseer",
    path_root: str = DEFAULT_PATH_ROOT
) -> None:
    """
    Create and write a configuration JSON for a NeuPSL model using DeepPredicates.

    Args:
        model_name (str): Name of the model directory.
        dataset_name (str): Name of the dataset (used in data paths).
    """
    path_root = os.path.abspath(path_root)
    base_path = os.path.join(path_root, model_name, 'knowledge1-inductive','mlp')
    data_path = os.path.join(base_path, 'data', dataset_name)
    output_path = os.path.join(data_path, 'citation-test.json')
    # Align rules path to learned_model.txt at data_path
    model_output_path = os.path.join(data_path, 'results', 'learned_model.txt')
    rules_list = [
            "1.0: 1.0 * NEURAL(Paper, Label) + -1.0 * HASCAT(Paper, Label) = 0.0 ^2",
            "1.0: SIMILARITYP(Paper1, Paper2, '1') & LINK(Paper1, Paper2) & HASCAT(Paper1, '1') >> HASCAT(Paper2, '1')",
            "1.0: SIMILARITYN(Paper1, Paper2, '1') & LINK(Paper1, Paper2) & HASCAT(Paper1, '0') >> HASCAT(Paper2, '0')",
            "1.0 * HASCAT(Paper, +Label) = 1.0 ."
        ]

    config = {
        "infer": {
            "options": {
                "admmreasoner.maxiterations": 1000
            }
        },
        "learn": {
            "options": {
                "admmreasoner.maxiterations": 500
            }
        },
        "options": {
            "runtime.db.intids": True,
            "runtime.log.level": "TRACE",
            "runtime.learn.method": "Energy",
            "runtime.learn.output.model.path": model_output_path,
            "categoricalevaluator.defaultpredicate": "HasCat",
            "admmreasoner.computeperiod": 1,
            "admmreasoner.epsilonabs": 1e-06,
            "admmreasoner.epsilonrel": 0.0001,
            "admmreasoner.stepsize": 1.0,
            "gradientdescent.numsteps": 50,
            "gradientdescent.runfulliterations": True,
            "gradientdescent.stepsize": 0.01
        },
        "rules": rules_list,
        "predicates": {
            "Neural/2": {
                "type": "DeepPredicate",
                "options": {
                    "model-path": os.path.join(base_path, 'model', 'neupsl-model.py::CitationModel'),
                    "entity-data-map-path": os.path.join(data_path, 'entity-data-map.txt'),
                    "entity-argument-indexes": "0",
                    "class-size": 2,
                    "load-path": os.path.join(data_path, 'saved-networks-simple', 'Neural', 'initial-model-pu'),
                    "save-path": os.path.join(data_path, 'saved-networks-simple', 'Neural', 'nesy-trained-pu'),
                    "simple-learning-rate": 0.001,
                    "smoothed-learning-rate": 0.0001
                },
                "targets": {
                    "learn": [
                        os.path.join(data_path, 'category-target-train.txt'),
                        os.path.join(data_path, 'category-target-latent.txt')
                    ],
                    "infer": [
                        os.path.join(data_path, 'category-target-train.txt'),
                        os.path.join(data_path, 'category-target-latent.txt')
                    ]
                }
            },
            "Similarityp/3": {
                "type": "DeepPredicate",
                "options": {
                    "model-path": os.path.join(base_path, 'model', 'neupsl-model-Similarity.py::SimilarityModel'),
                    "entity-data-map-path": os.path.join(data_path, 'similarity-entity-map-positive.txt'),
                    "entity-argument-indexes": "0,1",
                    "class-size": 2,
                    "load-path": os.path.join(data_path, 'saved-networks-simple', 'Similarity-positive', 'initial-model-pu'),
                    "save-path": os.path.join(data_path, 'saved-networks-simple', 'Similarity-positive', 'nesy-trained-pu'),
                    "simple-learning-rate": 0.00001,
                    "smoothed-learning-rate": 0.0001
                },
                "targets": {
                    "learn": [
                        os.path.join(data_path, 'similarity-predicate-target.txt')
                    ],
                    "infer": [
                        os.path.join(data_path, 'similarity-predicate-target.txt')
                    ]
                }
            },
            "Similarityn/3": {
                "type": "DeepPredicate",
                "options": {
                    "model-path": os.path.join(base_path, 'model', 'neupsl-model-Similarity.py::SimilarityModel'),
                    "entity-data-map-path": os.path.join(data_path, 'similarity-entity-map-negative.txt'),
                    "entity-argument-indexes": "0,1",
                    "class-size": 2,
                    "load-path": os.path.join(data_path, 'saved-networks-simple', 'Similarity-negative', 'initial-model-pu'),
                    "save-path": os.path.join(data_path, 'saved-networks-simple', 'Similarity-negative', 'nesy-trained-pu'),
                    "simple-learning-rate": 0.00001,
                    "smoothed-learning-rate": 0.0001
                },
                "targets": {
                    "learn": [
                        os.path.join(data_path, 'similarity-predicate-target.txt')
                    ],
                    "infer": [
                        os.path.join(data_path, 'similarity-predicate-target.txt')
                    ]
                }
            },
            "Link/2": {
                "observations": {
                    "learn": [os.path.join(data_path, 'edges.txt')],
                    "infer": [os.path.join(data_path, 'edges.txt')]
                }
            },
            "HasCat/2": {
                "evaluations": [
                    {
                        "evaluator": "CategoricalEvaluator",
                        "options": {
                            "categoricalevaluator.categoryindexes": 1
                        }
                    }
                ],
                "targets": {
                    "learn": [
                        os.path.join(data_path, 'category-target-train.txt'),
                        os.path.join(data_path, 'category-target-latent.txt')
                    ],
                    "infer": [
                        os.path.join(data_path, 'category-target-train.txt'),
                        os.path.join(data_path, 'category-target-latent.txt')
                    ]
                },
                "truth": {
                    "learn": [os.path.join(data_path, 'category-truth-train.txt')],
                    "infer": []
                }
            }
        }
    }

    with open(output_path, "w") as f:
        json.dump(config, f, indent=2)
        
def create_data_files_neupsl_naive(data, model_name, path_root=DEFAULT_PATH_ROOT):
    path_root = os.path.abspath(path_root)
    final_path = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', data.name)
    
    # edges.txt
    edge_index = data.edge_index
    edges = list(zip(edge_index[0].tolist(), edge_index[1].tolist()))
    file_name = 'edges.txt'
    file_path = os.path.join(final_path, file_name)
    with open(file_path, 'w') as f:
        for edge in edges:
            f.write(f"{edge[0]}\t{edge[1]}\n")

    # entity-data-map.txt
    feature_vectors = data.x.tolist()
    entity_data_map = []
    for i in range(len(feature_vectors)):
        if i in data.positive_samples:
            entity_data = [i] + feature_vectors[i] + [1]
        else:
            entity_data = [i] + feature_vectors[i] + [0]
        entity_data_map.append(entity_data) 
    file_name = 'entity-data-map.txt'
    file_path = os.path.join(final_path, file_name)
    with open(file_path, 'w') as f:
        for sample in entity_data_map:
            f.write('\t'.join(map(str, sample)) + '\n')
        
    # category-target-train.txt
    file_name = 'category-target-train.txt'
    file_path = os.path.join(final_path, file_name)
    with open(file_path, 'w') as f:
        for sample in data.P:
            f.write(f"{sample}\t0\n")
            f.write(f"{sample}\t1\n")

    # category-target-latent.txt
    file_name = 'category-target-latent.txt'
    file_path = os.path.join(final_path, file_name)
    with open(file_path, 'w') as f:
        for sample in data.U:
            f.write(f"{sample}\t0\n")
            f.write(f"{sample}\t1\n")

    # category-target-test.txt
    file_name = 'category-target-test.txt'
    file_path = os.path.join(final_path, file_name)
    with open(file_path, 'w') as f:
        for sample in data.test_idx:
            f.write(f"{sample}\t0\n")
            f.write(f"{sample}\t1\n")

    # category-truth-train.txt
    file_name = 'category-truth-train.txt'
    file_path = os.path.join(final_path, file_name)
    with open(file_path, 'w') as f:
        for sample in data.P:
            f.write(f"{sample}\t0\t0\n")
            f.write(f"{sample}\t1\t1\n")

    # category-truth-latent.txt
    file_name = 'category-truth-latent.txt'
    file_path = os.path.join(final_path, file_name)
    with open(file_path, 'w') as f:
        for sample in data.Pu:
            f.write(f"{sample}\t0\t0\n")
            f.write(f"{sample}\t1\t1\n")     
        for sample in data.Nu:
            f.write(f"{sample}\t0\t1\n")
            f.write(f"{sample}\t1\t0\n")

    # category-truth-test.txt
    file_name = 'category-truth-test.txt'
    file_path = os.path.join(final_path, file_name)
    with open(file_path, 'w') as f:
        for sample in data.test_idx:
            if data.y[sample] == 0:
                f.write(f"{sample}\t0\t1\n")
                f.write(f"{sample}\t1\t0\n")
            else:
                f.write(f"{sample}\t0\t0\n")
                f.write(f"{sample}\t1\t1\n")

def create_config_naive(
    model_name: str = "CPE_NeuPSL_PU",
    dataset_name: str = "citeseer",
    path_root: str = DEFAULT_PATH_ROOT
) -> None:
    path_root = os.path.abspath(path_root)
    """
    Create and write a configuration JSON for a NeuPSL model.

    Args:
        output_path (str): Output JSON file path.
        model_name (str): Name of the model directory.
        dataset_name (str): Name of the dataset (used in data paths).
    """
    
    # Define paths
    data_path = os.path.join(path_root, model_name, 'knowledge1-inductive', 'mlp', 'data', dataset_name)
    model_output_path = os.path.join(data_path, 'learned_model.txt')
    model_script_path = os.path.join(path_root, model_name, 'model', 'neupsl-model.py::CitationModel')
    load_model_path = os.path.join(data_path, 'saved-networks-simple', 'initial-model-pu')
    saved_model_path = os.path.join(data_path, 'saved-networks-simple', 'nesy-trained-pu')
    output_path = os.path.join(data_path, 'citation-test.json')
    entity_data_map_path = os.path.join(data_path, 'entity-data-map.txt')
    category_truth_train_path = os.path.join(data_path, 'category-truth-train.txt')
    category_target_train_path = os.path.join(data_path, 'category-target-train.txt')
    category_target_latent_path = os.path.join(data_path, 'category-target-latent.txt')
    category_truth_latent_path = os.path.join(data_path, 'category-truth-latent.txt')
    edges_path = os.path.join(data_path, 'edges.txt')

    config = {
        "infer": {
            "options": {
                "admmreasoner.maxiterations": 10000
            }
        },
        "learn": {
            "options": {
                "admmreasoner.maxiterations": 500
            }
        },
        "options": {
            "runtime.db.intids": True,
            "runtime.log.level": "TRACE",
            "runtime.learn.method": "Energy",
            "runtime.learn.output.model.path": model_output_path,
            "categoricalevaluator.defaultpredicate": "HasCat",
            "admmreasoner.computeperiod": 1,
            "admmreasoner.epsilonabs": 1e-06,
            "admmreasoner.epsilonrel": 0.0001,
            "admmreasoner.stepsize": 1.0,
            "gradientdescent.numsteps": 100,
            "gradientdescent.runfulliterations": True,
            "gradientdescent.stepsize": 0.01,
            "inference.normalizeWeights": False
        },
        "rules": [
            "1.0: 1.0 * NEURAL(Paper, Label) + -1.0 * HASCAT(Paper, Label) = 0.0 ^2",
            "1.0: 1.0 * LINK(Paper1, Paper2) + 1.0 * HASCAT(Paper1, Label) + -1.0 * HASCAT(Paper2, Label) = 0.0 ^2",
            "1.0 * HASCAT(Paper, +Label) = 1.0 ."
        ],
        "predicates": {
            "Neural/2": {
                "type": "DeepPredicate",
                "options": {
                    "model-path": model_script_path,
                    "entity-data-map-path": entity_data_map_path,
                    "entity-argument-indexes": "0",
                    "class-size": 2,
                    "load-path": load_model_path,
                    "save-path": saved_model_path,
                    "simple-learning-rate": 0.001,
                    "smoothed-learning-rate": 0.001
                },
                "targets": {
                    "learn": [
                        category_target_train_path,
                        category_target_latent_path
                    ],
                    "infer": [
                        category_target_train_path,
                        category_target_latent_path
                    ]
                }
            },
            "Link/2": {
                "observations": {
                    "learn": [edges_path],
                    "infer": [edges_path]
                }
            },
            "HasCat/2": {
                "evaluations": [
                    {
                        "evaluator": "CategoricalEvaluator",
                        "options": {
                            "categoricalevaluator.categoryindexes": 1
                        }
                    }
                ],
                "targets": {
                    "learn": [
                        category_target_train_path,
                        category_target_latent_path
                    ],
                    "infer": [
                        category_target_train_path,
                        category_target_latent_path
                    ]
                },
                "truth": {
                    "learn": [category_truth_train_path],
                    "infer": []
                }
            }
        }
    }

    with open(output_path, "w") as f:
        json.dump(config, f, indent=2)
