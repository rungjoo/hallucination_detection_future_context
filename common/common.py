import spacy

class CommonGenerate():
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.nlp = spacy.load("en_core_web_sm")

    def sentence_split(self, text):
        doc = self.nlp(text)
        sentences = [sent.text for sent in doc.sents]
        try:
            sentence = sentences[0]
        except:
            return sentences

        return sentence
    
    def full_sentence_split(self, text):
        doc = self.nlp(text)
        sentences = [sent.text for sent in doc.sents][:8]
        return sentences    

    def make_input(self, messages, model_type):
        # if model_type in ['exaone', 'qwen', 'llama', 'mistral']:
        input_ids = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt"
                ).to("cuda")
        input_length = input_ids.shape[1]

        return input_ids, input_length
    
    def make_response(self, data, model_type):
        concept = data['concept']
        prompt, context, sentence = data['prompt'], data['context'], data['sentence']
        description, language = data['description'], data['language']

        ## response 샘플링
        if model_type == 'exaone':
            system_prompt = {"role": "system", "content": "You are EXAONE model from LG AI Research, a helpful assistant."}
            messages = [
                system_prompt,
                {"role": "user", "content": prompt}
            ]
        elif model_type in ['llama', "mistral", "gemma3"]:
            system_prompt = {"role": "system", "content": "You are a helpful assistant."}
            messages = [
                system_prompt,
                {"role": "user", "content": prompt}
            ]
        elif model_type in ['qwen']:
            system_prompt = {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."}
            messages = [
                system_prompt,
                {"role": "user", "content": prompt}
            ]
        elif model_type in ["gemma"]:
            messages = [
                {"role": "user", "content": prompt}
            ]
        input_ids, batch_input_length = self.make_input(messages, model_type)

        if model_type in ['exaone', 'qwen', 'mistral', 'gemma', "gemma3"]:
            batch_output = self.model.generate(
                input_ids,
                eos_token_id=self.tokenizer.eos_token_id,
                max_new_tokens=512,
                do_sample=True,
                num_return_sequences=10,
                top_k=50 # paper setting
            )
        elif model_type in ['llama']:
            terminators = [
                self.tokenizer.eos_token_id,
                self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
            ]
            
            batch_output = self.model.generate(
                input_ids,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=terminators,
                max_new_tokens=512,
                do_sample=True,
                num_return_sequences=10,
                top_k=50 # paper setting
            )  

        batch_response_text = []
        for sample_generated_ids in batch_output:          
            new_tokens = sample_generated_ids[batch_input_length:]
            response = self.tokenizer.decode(new_tokens, skip_special_tokens=True)            
            response_sample_text = response.strip()
            batch_response_text.append(response_sample_text)

        return batch_response_text

    def make_next_sentences(self, data, model_type):
        concept = data['concept']
        prompt, context, sentence = data['prompt'], data['context'], data['sentence']
        description, language = data['description'], data['language']

        ## 다음 문장 생성
        llm_input = """{prompt}\n{context} {sentence}\nnext sentence:""".format(prompt=prompt, context=context, sentence=sentence)
        if model_type == 'exaone':
            system_prompt = {"role": "system", "content": "You are EXAONE model from LG AI Research, a helpful assistant."}
            messages = [
                system_prompt,
                {"role": "user", "content": llm_input}
            ]            
        elif model_type in ['llama', "mistral", "gemma3"]:
            system_prompt = {"role": "system", "content": "You are a helpful assistant."}        
            messages = [
                system_prompt,
                {"role": "user", "content": llm_input}
            ]
        elif model_type in ['qwen']:
            system_prompt = {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."}
            messages = [
                system_prompt,
                {"role": "user", "content": prompt}
            ]
        elif model_type in ["gemma"]:
            messages = [
                {"role": "user", "content": llm_input}
            ]
        input_ids, batch_input_length = self.make_input(messages, model_type)

        if model_type in ['exaone', 'qwen', 'mistral', 'gemma', "gemma3"]:
            batch_output = self.model.generate(
                input_ids,
                eos_token_id=self.tokenizer.eos_token_id,
                max_new_tokens=48,
                do_sample=True,
                num_return_sequences=10,
                top_k=30 
            )
        elif model_type in ['llama']:
            terminators = [
                self.tokenizer.eos_token_id,
                self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
            ]

            batch_output = self.model.generate(
                input_ids,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=terminators,
                max_new_tokens=48,
                do_sample=True,
                num_return_sequences=10,
                top_k=30 
            )             

        batch_next_sentences = []
        for sample_generated_ids in batch_output:          
            new_tokens = sample_generated_ids[batch_input_length:]      
            next_sentences = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()  
            next_sentence = self.sentence_split(next_sentences.strip())
            batch_next_sentences.append(next_sentence)
            
        return batch_next_sentences

    def make_current_sentences(self, data, model_type):
        concept = data['concept']
        prompt, context, sentence = data['prompt'], data['context'], data['sentence']
        description, language = data['description'], data['language']

        ## 다음 문장 생성
        llm_input = """{prompt}\n{context}\nnext sentence:""".format(prompt=prompt, context=context, sentence=sentence)
        if model_type == 'exaone':
            system_prompt = {"role": "system", "content": "You are EXAONE model from LG AI Research, a helpful assistant."}
            messages = [
                system_prompt,
                {"role": "user", "content": llm_input}
            ]            
        elif model_type in ['llama', "mistral", "gemma3"]:
            system_prompt = {"role": "system", "content": "You are a helpful assistant."}        
            messages = [
                system_prompt,
                {"role": "user", "content": llm_input}
            ]
        elif model_type in ['qwen']:
            system_prompt = {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."}
            messages = [
                system_prompt,
                {"role": "user", "content": prompt}
            ]
        elif model_type in ["gemma"]:
            messages = [
                {"role": "user", "content": llm_input}
            ]
        input_ids, batch_input_length = self.make_input(messages, model_type)

        if model_type in ['exaone', 'qwen', 'mistral', 'gemma', "gemma3"]:
            batch_output = self.model.generate(
                input_ids,
                eos_token_id=self.tokenizer.eos_token_id,
                max_new_tokens=48,
                do_sample=True,
                num_return_sequences=10,
                top_k=30 
            )
        elif model_type in ['llama']:
            terminators = [
                self.tokenizer.eos_token_id,
                self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
            ]

            batch_output = self.model.generate(
                input_ids,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=terminators,
                max_new_tokens=48,
                do_sample=True,
                num_return_sequences=10,
                top_k=30 
            )             

        batch_current_sentences = []
        for sample_generated_ids in batch_output:          
            new_tokens = sample_generated_ids[batch_input_length:]      
            next_sentences = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()  
            next_sentence = self.sentence_split(next_sentences.strip())
            batch_current_sentences.append(next_sentence)
            
        return batch_current_sentences        
    
    def make_further_next_sentences(self, data, model_type):
        concept = data['concept']
        prompt, context, sentence = data['prompt'], data['context'], data['sentence']
        description, language = data['description'], data['language']

        ## 다음 문장 생성
        # llm_input = f"{prompt}\n{context} {sentence}\nnext sentences:"
        llm_input = f"{prompt}\n{context} {sentence}\nPlease generate the next 8 sentences:"
        if model_type == 'exaone':
            system_prompt = {"role": "system", "content": "You are EXAONE model from LG AI Research, a helpful assistant."}
            messages = [
                system_prompt,
                {"role": "user", "content": llm_input}
            ]   
        elif model_type in ['llama', "mistral", "gemma3"]:
            system_prompt = {"role": "system", "content": "You are a helpful assistant."}        
            messages = [
                system_prompt,
                {"role": "user", "content": llm_input}
            ]
        elif model_type in ['qwen']:
            system_prompt = {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."}
            messages = [
                system_prompt,
                {"role": "user", "content": prompt}
            ]
        elif model_type in ["gemma"]:
            messages = [
                {"role": "user", "content": llm_input}
            ]
        input_ids, batch_input_length = self.make_input(messages, model_type)     

        if model_type in ['exaone', 'qwen', 'mistral', 'gemma', "gemma3"]:
            batch_output = self.model.generate(
                input_ids,
                eos_token_id=self.tokenizer.eos_token_id,
                max_new_tokens=300,
                do_sample=True,
                num_return_sequences=5,
                top_k=30 
            )  
        elif model_type in ['llama']:
            terminators = [
                self.tokenizer.eos_token_id,
                self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
            ]

            batch_output = self.model.generate(
                input_ids,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=terminators,
                max_new_tokens=300,
                do_sample=True,
                num_return_sequences=5,
                top_k=30 
            )

        batch_further_next_sentences = []
        for sample_generated_ids in batch_output:          
            new_tokens = sample_generated_ids[batch_input_length:]      
            next_sentences = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()  
            next_sentences = self.full_sentence_split(next_sentences.strip())
            batch_further_next_sentences.append(next_sentences)
        return batch_further_next_sentences        