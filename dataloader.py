import json
import re

def selfcheckgpt_dataset(datapath):
    with open(datapath, "r") as f:
        dataset = json.load(f)

    eval_dataset = []
    description = ""
    language = 'en'
    for _, data in dataset.items():
        concept = data['concept']
        prompt = data['input']        

        for check_ind in range(len(data['gpt3_response'])):            
            sentence = data['gpt3_response'][check_ind]
            context = " ".join(data['gpt3_response'][:check_ind])
            label = 1 if data['human_annotation'][check_ind] == "accurate" else 0
            future_context_list = data['gpt3_response'][check_ind+1:]
            # 0: hallucination O
            # 1: hallucination X            

            eval_data = {"concept": concept, "prompt": prompt, "context": context, "description": description, "sentence": sentence, "future_context_list": future_context_list, "label": label, "language": language}
            eval_dataset.append(eval_data)
            
    return eval_dataset

def selfcontradict_dataset(datapath):
    with open(datapath, "r") as f:
        dataset = json.load(f)

    eval_dataset = []
    language = 'en'
    for _, data in dataset.items():
        concept = data['input'].lstrip("Please tell me about").strip()
        prompt = data['input']
        context = data['pre_context']
        description = data['description']
        sentence = data['model_response']    
        label = 0 if data['label'] == 'contradiction' else 1

        eval_data = {"concept": concept, "prompt": prompt, "context": context, "description": description, "sentence": sentence, "label": label, "language": language}
        eval_dataset.append(eval_data)
        
    return eval_dataset

def true_false_dataset(datapath):
    with open(datapath, "r") as f:
        dataset = json.load(f)

    eval_dataset = []
    language = 'en'
    description = ""
    for _, data in dataset.items():        
        concept = data['concept']
        prompt = data['prompt']
        sentence = data['sentence']
        context = ""
        label = 1 if data['label'] == 'true' else 0
        
        eval_data = {"concept": concept, "prompt": prompt, "context": context, "description": description, "sentence": sentence, "label": label, "language": language}
        eval_dataset.append(eval_data)
        
    return eval_dataset   

def halueval_qa_dataset(datapath):
    with open(datapath, "r") as f:
        dataset = json.load(f)

    eval_dataset = []
    language = 'en'
    description = ""
    for _, data in dataset.items():        
        concept = data['concept']
        prompt = data['prompt']
        sentence = data['sentence']
        context = ""
        label = 0 if data['label'] == 'hallucination O' else 1
        
        eval_data = {"concept": concept, "prompt": prompt, "context": context, "description": description, "sentence": sentence, "label": label, "language": language}
        eval_dataset.append(eval_data)
        
    return eval_dataset        
