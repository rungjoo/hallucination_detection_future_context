import argparse
import os
import torch
import copy
import json
from tqdm import tqdm
import sys
sys.path.append("../")
from transformers import AutoModelForCausalLM, AutoTokenizer
from dataloader import selfcheckgpt_dataset, selfcontradict_dataset, true_false_dataset
from common import CommonGenerate

def main():
    """ LLM Loading """
    model_name = args.model_name
    local_path = args.local_path
    model_type = args.model_type
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        device_map='auto',
        cache_dir=local_path 
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=local_path 
    )

    """ Dataset Loading """
    datapath = args.datapath
    save_dataname = datapath.split("/")[-1].split(".")[0]
    if 'selfcheck' in datapath:
        eval_dataset = selfcheckgpt_dataset(datapath)
    elif 'selfcontradictory' in datapath:
        eval_dataset = selfcontradict_dataset(datapath)
    elif 'true_false' in datapath:
        eval_dataset = true_false_dataset(datapath)
        
    """ meta information """
    common_func = CommonGenerate(model, tokenizer)
    model_save_name = model_name.split("/")[-1]
    os.makedirs(f"meta/{save_dataname}", exist_ok=True)

    # one-look-ahead next sentence sampling (for +future)
    next_sentence_path = f"meta/{save_dataname}/{model_save_name}_ns.txt"      
    with open(next_sentence_path, "w") as f:
        for data in tqdm(eval_dataset):
            with torch.no_grad():
                batch_next_sentences = common_func.make_next_sentences(data, model_type)
            save_data = copy.deepcopy(data)
            save_data['batch_next_sentences'] = batch_next_sentences

            json_string = json.dumps(save_data, ensure_ascii=False)
            f.write(json_string+'\n')

    # context-response pair sampling (for selfcheckgpt)
    response_path = f"meta/{save_dataname}/{model_save_name}_response.json"
    prompt_set = set()
    response_save_data = {}    
    for data in tqdm(eval_dataset):
        prompt = data['prompt']
        if prompt not in prompt_set:
            prompt_set.add(prompt)
            with torch.no_grad():
                batch_response_text = common_func.make_response(data, model_type)
            response_save_data[prompt] = batch_response_text
    with open(response_path, "w", encoding='utf-8') as f:
        json.dump(response_save_data, f, indent="\t")     

    ## further next sentence sampling (for +future)
    next_sentence_path = f"meta/{save_dataname}/{model_save_name}_further_ns.txt"
    with open(next_sentence_path, "w") as f:
        for data in tqdm(eval_dataset):
            with torch.no_grad():
                batch_further_next_sentences = common_func.make_further_next_sentences(data, model_type)
            save_data = copy.deepcopy(data)
            save_data['batch_further_next_sentences'] = batch_further_next_sentences

            json_string = json.dumps(save_data, ensure_ascii=False)
            f.write(json_string+'\n')        

    # current sentence sampling (for sc)
    next_sentence_path = f"meta/{save_dataname}/{model_save_name}_cs.txt"      
    with open(next_sentence_path, "w") as f:
        for data in tqdm(eval_dataset):
            with torch.no_grad():
                batch_current_sentences = common_func.make_current_sentences(data, model_type)
            save_data = copy.deepcopy(data)
            save_data['batch_current_sentences'] = batch_current_sentences

            json_string = json.dumps(save_data, ensure_ascii=False)
            f.write(json_string+'\n')            

if __name__ == "__main__":
    parser  = argparse.ArgumentParser(description = "Common Generate" )
    
    parser.add_argument(
        "--model_name", 
        help="LLM name", 
        default = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    )

    parser.add_argument(
        "--local_path", 
        help="LLM name", 
        default = "../../models/meta-llama-3.1-8B-instruct"
    )

    parser.add_argument(
        "--datapath", 
        help="datapath (e.g., dataset/selfcheckgpt.json)", 
        required=True 
    )

    parser.add_argument(
        "--model_type", 
        help="LLM type", 
        default = "llama"
    )    

    args = parser.parse_args()
    main()    