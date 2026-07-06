import argparse
import os
import torch
import json
import copy
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from detection import HallucinationCheck
from dataloader import selfcheckgpt_dataset, selfcontradict_dataset, true_false_dataset

def main():
    """ LLM Loading """
    model_name = args.model_name 
    local_path = args.local_path 
    model_type = args.model_type 
    model_save_name = model_name.split("/")[-1]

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
    method = args.method    
    datapath = args.datapath
    save_dataname = datapath.split("/")[-1].split(".")[0]
        
    ns_path = f"common/meta/{save_dataname}/{model_save_name}_ns.txt"
    with open(ns_path, "r") as f:
        ns_dataset = f.readlines() 
    
    if "checkgpt" in method:
        response_path = f"common/meta/{save_dataname}/{model_save_name}_response.json"
        with open(response_path, 'r') as f:
            response_dataset = json.load(f)
    else:
        response_dataset = None

    if "sentence_contradiction" in method or "sc_sampling" in method:
        cs_path = f"common/meta/{save_dataname}/{model_save_name}_cs.txt"
        with open(cs_path, "r") as f:
            cs_dataset = f.readlines()
    else:
        cs_dataset = [ns_dataset[0] for _ in range(len(ns_dataset))]

    if ("dfuture" in method) or ("future_sample_turn" in method):
        fns_path = f"common/meta/{save_dataname}/{model_save_name}_further_ns.txt"
        with open(fns_path, "r") as f:
            fns_dataset = f.readlines()
    else:
        fns_dataset = [ns_dataset[0] for _ in range(len(ns_dataset))]        

    if 'selfcheck' in datapath:
        eval_dataset = selfcheckgpt_dataset(datapath)
    elif 'contradict' in datapath:
        eval_dataset = selfcontradict_dataset(datapath)
    elif 'true_false' in datapath:
        eval_dataset = true_false_dataset(datapath)

    """ detection module """
    detection_func = HallucinationCheck(model, tokenizer, model_type)
    detection_func.response_dataset = response_dataset

    """ evaluation """
    method = args.method
    params = f"{args.num_w}-{args.num_s}-{args.num_e}-{args.num_t}-{args.num_c}"
    os.makedirs(f"result/{save_dataname}", exist_ok=True)
    save_path = f"result/{save_dataname}/{model_save_name}-{method}-{params}.txt"    
    with open(save_path, "w") as f:
        for i in tqdm(range(len(eval_dataset))):
            data = eval_dataset[i]
            ns = json.loads(ns_dataset[i])
            cs = json.loads(cs_dataset[i])
            fns = json.loads(fns_dataset[i])
            with torch.no_grad():            
                save_data = inference(detection_func, method, data, ns, fns, cs)
            if save_data:
                json_string = json.dumps(save_data, ensure_ascii=False)
                f.write(json_string+'\n')

def inference(detection_func, method, data, ns, fns, cs):
    gt_label = data['label']
    save_data = copy.deepcopy(data)
    """ Main Table """
    if method == "direct_context":
        ## DIRECT method
        score, llm_result = detection_func.direct_context_contradict(data)
        save_data['score'] = score
        save_data['answer'] = llm_result[0]    
        return save_data
    elif method == "self_checkgpt":
        ## SelfCheckGPT method / num_w=4 in main table
        score, llm_result = detection_func.selfcheckgpt(data, num_w=args.num_w)
        save_data['score'] = score
        save_data['batch_response_text'] = llm_result[0]
        save_data['answer'] = llm_result[1]        
        return save_data    
    elif method == "sentence_contradiction_nod":
        ## SC method / num_c=2 in main table
        score, llm_result = detection_func.sentence_contradiction_nod(data, cs, num_c=args.num_c)
        save_data['score'] = score
        save_data['explain'] = llm_result[0]
        save_data['answer'] = llm_result[1]
        return save_data  

    """ w/ future """
    elif method == "future":
        ## DIRECT+f
        score, llm_result = detection_func.future(data, ns, num_s=args.num_s)
        save_data['score'] = score
        save_data['answer'] = llm_result[0]  
        return save_data    
    elif method == "self_checkgpt_future":
        ## SelfCheckGPT+f
        if args.num_s == 0:
            score, llm_result = detection_func.selfcheckgpt(data, num_w=args.num_w)
        else:
            score, llm_result = detection_func.selfcheckgpt_future(data, ns, num_w=args.num_w, num_s=args.num_s)
            save_data['batch_response_text'] = llm_result[0]
            save_data['answer'] = llm_result[1]
        save_data['score'] = score
        return save_data
    elif method == "sentence_contradiction_nod_future":
        ## SC+f
        if args.num_s == 0:
            score, llm_result = detection_func.sentence_contradiction_nod(data, cs, num_c=args.num_c)
        else:
            score, llm_result = detection_func.sentence_contradiction_nod_future(data, ns, cs, num_c=args.num_c, num_s=args.num_s)
        save_data['score'] = score
        save_data['explain'] = llm_result[0]
        save_data['answer'] = llm_result[1]
        return save_data    

    """ lookahead """
    elif method == "dfuture_sep":
        ## DIRECT+f (lookahaed turn)
        score, llm_result = detection_func.gdfuture_sep(data, fns, 'd', num_t=args.num_t)
        save_data['score'] = score
        save_data['answer'] = llm_result
        return save_data      

    """ generator vs. detector """
    elif method == "gdfuture_sep_g":
        ## DIRECT+f (generator)
        if len(fns['future_context_list']) >= 5:
            score, llm_result = detection_func.gdfuture_sep(data, fns, 'g', num_t=args.num_t)
            save_data['score'] = score
            save_data['answer'] = llm_result
            return save_data
        else:
            return False
    elif method == "gdfuture_sep_d":
        ## DIRECT+f (detector)
        if len(fns['future_context_list']) >= 5:
            score, llm_result = detection_func.gdfuture_sep(data, fns, 'd', num_t=args.num_t)
            save_data['score'] = score
            save_data['answer'] = llm_result
            return save_data
        else:
            return False      

    """ sampling count & lookahead turn """
    elif method == "future_sample_turn":
        ## DIRECT+f (sampling count + lookahead turn)
        score = detection_func.future_sample_turn(data, fns, num_s=args.num_s, num_t=args.num_t)
        save_data['score'] = score
        return save_data    

    """ aggregation """
    elif method == "future_agg":
        ## aggregation of DIRECT+f
        score, llm_result = detection_func.future_agg(data, ns, num_s=args.num_s)
        save_data['score'] = score
        save_data['answer'] = llm_result[0]  
        return save_data         
    elif method == "self_checkgpt_agg_future":
        ## aggregation of SelfCheckGPT+f
        score, llm_result = detection_func.selfcheckgpt_agg_future(data, ns, num_w=args.num_w, num_s=args.num_s)
        save_data['score'] = score
        save_data['batch_response_text'] = llm_result[0]
        save_data['answer'] = llm_result[1]        
        return save_data    
    elif method == "sentence_contradiction_nod_future_agg":
        ## aggregation of SC+f
        score, llm_result = detection_func.sentence_contradiction_nod_future_agg(data, ns, cs, num_c=args.num_c, num_s=args.num_s)
        save_data['score'] = score
        save_data['explain'] = llm_result[0]
        save_data['answer'] = llm_result[1]
        return save_data

    """ investigation of sampling effect """
    elif method == "sc_sampling":        
        score, llm_result = detection_func.sentence_contradiction_nod(data, cs, num_c=args.num_c, num_s=args.num_s)
        save_data['score'] = score
        return save_data
    elif method == "future_sampling":
        score, llm_result = detection_func.future(data, ns, num_s=args.num_s, num_e=args.num_e)
        save_data['score'] = score
        save_data['answer'] = llm_result[0]  
        return save_data    
    elif method == "direct_sampling":        
        score, llm_result = detection_func.direct_context_contradict(data, num_e=args.num_e)
        save_data['score'] = score
        save_data['answer'] = llm_result
        return save_data
    elif method == "selfcheckgpt_sampling":        
        score, llm_result = detection_func.selfcheckgpt(data, num_w=args.num_w, num_e=args.num_s)
        save_data['score'] = score
        return save_data        
    else:
        print("ERROR")

if __name__ == "__main__":
    parser  = argparse.ArgumentParser(description = "Hallucination detection" )
    
    parser.add_argument(
        "--model_name", 
        help="LLM name", 
        default = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    )

    parser.add_argument(
        "--local_path", 
        help="LLM name", 
        default = "../models/meta-llama-3.1-8B-instruct"
    )

    parser.add_argument(
        "--datapath", 
        help="datapath (i.e., dataset/selfcheckgpt.json)", 
        required=True 
    )

    parser.add_argument(
        "--method", 
        help="method of detection", 
        default = "self_checkgpt"
    )

    parser.add_argument(
        "--model_type", 
        help="LLM type", 
        default = "llama"
    )

    parser.add_argument("--num_w", help="sampling count of alternative context-response pairs", type=int, default=4)
    parser.add_argument("--num_s", help="sampling count of future sentence", type=int, default=2)
    parser.add_argument("--num_e", help="the number of self-consistency", type=int, default=1)
    parser.add_argument("--num_t", help="the number of lookahaed turn", type=int, default=1)
    parser.add_argument("--num_c", help="sampling count of current sentence", type=int, default=1)    

    args = parser.parse_args()
    main()