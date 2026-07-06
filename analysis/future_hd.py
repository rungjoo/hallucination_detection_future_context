from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import glob
import json
from collections import defaultdict
from tqdm import tqdm
import argparse
import sys
sys.path.append("../")
from detection import HallucinationCheck
# python3 future_hd.py --model_name meta-llama/Meta-Llama-3.1-8B-Instruct --local_path ../../models/meta-llama-3.1-8B-instruct --model_type llama --next ns --dataset all

def change_dataset(next):
    data_change = defaultdict(lambda: defaultdict(list))

    d_path_list = glob.glob("../result/*/*direct_context*")
    df_path_list = glob.glob("../result/*/*-future.txt*")
    d_path_list = sorted(d_path_list)
    df_path_list = sorted(df_path_list)

    for d_path, df_path in zip(d_path_list, df_path_list):
        with open(d_path, "r") as f:
            d_dataset = f.readlines()
        with open(df_path, "r") as f:
            df_dataset = f.readlines()        

        data_name = d_path.split("/")[2]
        model_name = d_path.split("/")[3].split("-")[0]        
        if next == "ns":
            ns_path = sorted(glob.glob(f"../common/meta/{data_name}/*{model_name}*_ns.txt"))[-1]
        elif next == "further_ns":
            ns_path = sorted(glob.glob(f"../common/meta/{data_name}/*{model_name}*_ns.txt"))[0]
        with open(ns_path, "r") as f:
            ns_dataset = f.readlines()
        
        for d_ins, df_ins, ns in zip(d_dataset, df_dataset, ns_dataset):
            d_ins = json.loads(d_ins)
            df_ins = json.loads(df_ins)
            ns = json.loads(ns)

            prompt, sentence = d_ins['prompt'], d_ins['sentence']
            assert prompt == df_ins['prompt']
            assert sentence == df_ins['sentence']
            assert prompt == ns['prompt']
            assert sentence == ns['sentence']
            context = d_ins['context']
            label = d_ins['label']
            
            concept = d_ins['concept']
            d_score = d_ins['score']
            df_score = df_ins['score']
            d_answer = d_ins['answer']
            df_answer = df_ins['answer']

            if next == "ns":
                batch_next_sentences = ns['batch_next_sentences']       
                future_sentences = batch_next_sentences[:4]
            elif next == "further_ns":
                try:
                    batch_further_next_sentences = ns['batch_further_next_sentences']       
                    future_sentences = batch_further_next_sentences[0][:8]
                except:
                    future_sentences = [None for _ in range(5)]

            change_instance = {"prompt": prompt, "concept": concept, "context": context, "sentence": sentence, "label": label,\
                               "d_score": d_score, "df_score": df_score, "d_answer": d_answer, "df_answer": df_answer,\
                                "future_sentences": future_sentences}

            data_change[data_name][model_name].append(change_instance)
            # if label != d_score:
            #     if d_score == 0:
            #         if df_score > 0:
            #             data_change[data_name][model_name].append(change_instance)
            #     else: # 1
            #         if df_score < 1:
            #             data_change[data_name][model_name].append(change_instance)
    return data_change

def hal_det(detection_func, data):
    score, _ = detection_func.direct_context_contradict(data, num_e=1)
    return score

def ns_dataset(next):
    model_name_list = ["Llama3.1", "Gemma2", "Qwen2.5"]
    data_base_list = glob.glob("../common/meta/*")
    check_dataset = {}
    for data_base in data_base_list:
        data_name = data_base.split("/")[-1]    
        check_dataset[data_name] = {}
        
        if next == "ns":
            future_path_list = [f"{data_base}/Meta-Llama-3.1-8B-Instruct_ns.txt", f"{data_base}/gemma-2-9b-it_ns.txt", f"{data_base}/Qwen2.5-7B-Instruct_ns.txt"]
        elif next == "further_ns":
            future_path_list = [f"{data_base}/Meta-Llama-3.1-8B-Instruct_further_ns.txt", f"{data_base}/gemma-2-9b-it_further_ns.txt", f"{data_base}/Qwen2.5-7B-Instruct_further_ns.txt"]

        for future_path, model_name in zip(future_path_list, model_name_list):
            with open(future_path, "r") as f:
                future_set = f.readlines()

            num = 0    
            for line in future_set:
                data = json.loads(line)
                concept = data['concept']
                prompt = data['prompt']
                context = data['context']
                sentence = data['sentence']
                label = data['label']

                if next == "ns":
                    batch_next_sentences = data['batch_next_sentences']       
                    future_sentences = batch_next_sentences[:8]
                elif next == "further_ns":
                    try:
                        batch_further_next_sentences = data['batch_further_next_sentences']       
                        future_sentences = batch_further_next_sentences[0][:8]
                    except:
                        future_sentences = [None for _ in range(5)]

                if num not in check_dataset[data_name]:
                    check_dataset[data_name][num] = defaultdict(dict)
                    check_dataset[data_name][num]['concept'] = concept
                    check_dataset[data_name][num]['prompt'] = prompt
                    check_dataset[data_name][num]['context'] = context
                    check_dataset[data_name][num]['sentence'] = sentence
                    check_dataset[data_name][num]['label'] = label
                    check_dataset[data_name][num]['future'] = {}
                
                check_dataset[data_name][num]['future'][model_name] = future_sentences        

                num += 1
    return check_dataset    

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = args.model_name 
    local_path = args.local_path 
    model_type = args.model_type 
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        # torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map='auto',
        cache_dir=local_path  # 로컬 경로 지정
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=local_path  # 로컬 경로 지정
    )    
    nli_model, nli_tokenizer = None, None

    detection_func = HallucinationCheck(model, tokenizer, nli_model, nli_tokenizer, model_type)    

    dataset = args.dataset    
    with open(f"future_hd/{model_type}_{dataset}_{args.next}.txt", "w") as fall:
        if dataset == "all":
            check_dataset = ns_dataset(args.next)        
            data_names = sorted(check_dataset.keys())        
            for data_name in tqdm(data_names):
                save_path = f"future_hd/{model_type}_{data_name}_{dataset}_{args.next}.txt"
                with open(save_path, "w") as f:
                    results = check_dataset[data_name]
                    class_num = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
                    for _, result in tqdm(results.items()):
                        sentence, futures = result['sentence'], result['future']
                        concept, prompt, context = result['concept'], result['prompt'], result['context']
                        label = result['label']

                        hal_data = {}
                        hal_data['prompt'] = prompt
                        hal_data['concept'] = concept
                        hal_data['context'] = context
                        hal_data['original_sentence'] = sentence
                        hal_data['label'] = label
                        hal_data['description'] = ""
                        hal_data['language'] = ""

                        if model_type == "llama":
                            detector = "Llama3.1"
                        elif model_type == "gemma":
                            detector = "Gemma2"
                        elif model_type == "qwen":
                            detector = "Qwen2.5"

                        future_sentences = futures[detector]
                        for future_sentence in future_sentences:
                            hal_data['sentence'] = future_sentence
                            score = hal_det(detection_func, hal_data)

                            save_data = hal_data
                            save_data['score'] = score
                            json_string = json.dumps(save_data, ensure_ascii=False)
                            f.write(json_string+'\n')
                            
                            class_num[detector][label][score] += 1
                    fall.write(f"데이터세트: {data_name}\n")
                    fall.write(f"{class_num}\n")
                    fall.write("-------------------------\n")
        elif dataset == "change":
            check_dataset = change_dataset(args.next)        
            data_names = sorted(check_dataset.keys())
            for data_name in tqdm(data_names):
                save_path = f"future_hd/{model_type}_{data_name}_{dataset}_{args.next}.txt"
                with open(f"{save_path}", "w") as f:
                    data_results = check_dataset[data_name]
                    class_num = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
                    if model_type == "llama":
                        detector = "Meta"
                    elif model_type == "gemma":
                        detector = "gemma"
                    elif model_type == "qwen":
                        detector = "Qwen2.5"

                    results = data_results[detector]
                    for result in results:
                        sentence, future_sentences = result['sentence'], result['future_sentences']
                        concept, prompt, context = result['concept'], result['prompt'], result['context']
                        label = result['label']
                        label_str = 'yes' if label == 1 else 'no'
                        df_answers = result['df_answer']
                        d_score = result['d_score']
                        df_score = result['df_score']

                        hal_data = {}
                        hal_data['prompt'] = prompt
                        hal_data['concept'] = concept
                        hal_data['context'] = context
                        hal_data['original_sentence'] = sentence
                        hal_data['label'] = label
                        hal_data['d_score'] = d_score
                        hal_data['df_score'] = df_score
                        hal_data['description'] = ""
                        hal_data['language'] = ""

                        # option: direct가 일단 틀리고 / direct+f은 점수가 다른경우 (future로 인해 점수 변화 일어난것이므로)
                        # 정답을 맞추게한 future sentence에 대해 할루시네이션 평가
                        for future_sentence, df_answer in zip(future_sentences, df_answers):
                            if label_str in df_answer[:3]:
                                hal_data['sentence'] = future_sentence
                                score = hal_det(detection_func, hal_data)
                                
                                save_data = hal_data
                                save_data['score'] = score
                                save_data['df_answer'] = df_answer
                                json_string = json.dumps(save_data, ensure_ascii=False)
                                f.write(json_string+'\n')

                                class_num[detector][label][score] += 1
                    fall.write(f"데이터세트: {data_name}\n")
                    fall.write(f"{class_num}\n")
                    fall.write("-------------------------\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate DIRECT scores with future sentence sampling")
    parser.add_argument('--next', type=str, default="ns", choices=["ns", "further_ns"], help="Type of next sentence data")
    parser.add_argument('--dataset', type=str, default="all", choices=["all", "change"], help="Type of next sentence data")

    parser.add_argument(
        "--model_name", 
        help="LLM name", 
        default = "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct"
    )

    parser.add_argument(
        "--local_path", 
        help="LLM name", 
        default = "../models/exaone_3.5_7.8b_instruct"
    )

    parser.add_argument(
        "--model_type", 
        help="LLM type", 
        default = "exaone"
    )    

    args = parser.parse_args()

    main(args)
