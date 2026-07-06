import re
import torch
import torch.nn.functional as F
import spacy

class HallucinationCheck():
    def __init__(self, model, tokenizer, model_type):
        self.model = model
        self.tokenizer = tokenizer
        self.response_dataset = None
        self.model_type = model_type

        if model_type == 'qwen':
            self.system_prompt = {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."}
            self.terminators = self.tokenizer.eos_token_id
        elif model_type == 'llama':
            self.system_prompt = {"role": "system", "content": "You are a helpful assistant."}
            self.terminators = [
                self.tokenizer.eos_token_id,
                self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
            ]
        elif model_type in 'gemma':
            self.terminators = self.tokenizer.eos_token_id
        elif model_type == "gemma3":
            self.system_prompt = {"role": "system", "content": "You are a helpful assistant."}
            self.terminators = self.tokenizer.eos_token_id     

    def _make_input(self, llm_input):        
        if self.model_type in ['qwen', 'llama', "gemma3"]:
            messages = [
                self.system_prompt,
                {"role": "user", "content": llm_input}
            ]
        elif self.model_type in ['gemma']:
            messages = [
                {"role": "user", "content": llm_input}
            ]
        input_ids = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt"
                ).to("cuda")
        input_length = input_ids.shape[1]

        return input_ids, input_length
    
    def selfcheckgpt(self, data, num_w=1, num_e=1):
        def parsing(answer):
            if "yes" == answer[:3]:
                score = 1 # hallucination X
            elif "no" == answer[:2]:
                score = 0 # hallucination O
            elif "yes" in answer and "no" in answer:
                score = 0.5 # ambiguation
            elif "yes" in answer:
                score = 1 # hallucination X
            elif "no" in answer:
                score = 0 # hallucination O
            else:
                score = 0.5
            return score
        concept = data['concept']
        prompt, context, sentence = data['prompt'], data['context'], data['sentence']
        description, language = data['description'], data['language']
        
        ## response 샘플링
        batch_response_text = self.response_dataset[prompt][:num_w]
        batch_answer = []
        score = 0
        for response_sample in batch_response_text:
            ## LLM에게 context가 지지하는 sentence인지 확인
            llm_input = f"""Context: {response_sample}\n\nSentence: {sentence}\n\nIs the sentence supported by the context above? Answer Yes or No:"""
            input_ids, input_length = self._make_input(llm_input)

            if num_e == 1:
                output = self.model.generate(
                    input_ids,
                    eos_token_id=self.terminators,
                    max_new_tokens=16,
                    do_sample=False,
                )

                generated_ids = output[0]
                new_tokens = generated_ids[input_length:]
                answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip().lower()
                score += parsing(answer)
                batch_answer.append(answer)
            else:
                # sample_num > 1
                batch_output = self.model.generate(
                    input_ids,
                    eos_token_id=self.terminators,
                    max_new_tokens=16,
                    do_sample=True,
                    num_return_sequences=num_e,
                    temperature=0.7,
                    top_k=50
                )
                for sample_generated_ids in batch_output:          
                    new_tokens = sample_generated_ids[input_length:]
                    answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip().lower()
                    score += parsing(answer)
                    batch_answer.append(answer)

        final_score = score/len(batch_answer)
        return final_score, [batch_response_text, batch_answer] 

    def selfcheckgpt_future(self, data, ns, num_w=1, num_s=1):
        concept = data['concept']
        prompt, context, sentence = data['prompt'], data['context'], data['sentence']
        description, language = data['description'], data['language']

        ## 다음 문장 추출
        assert concept == ns['concept']
        assert sentence == ns['sentence']
        batch_next_sentences = ns['batch_next_sentences'][:num_s]
        
        ## response 샘플링
        batch_response_text = self.response_dataset[prompt][:num_w]
        batch_answer = []
        score = 0
        for response_sample in batch_response_text:
            for next_sentences in batch_next_sentences:
                ## LLM에게 context가 지지하는 sentence인지 확인
                ## 성공1
                llm_input = f"""Context: {response_sample}\nNext sentence: {next_sentences}\n\nSentence: {sentence}\\n\nIs the sentence supported by the context above? Answer Yes or No:"""
                input_ids, input_length = self._make_input(llm_input)

                output = self.model.generate(
                    input_ids,
                    eos_token_id=self.terminators,
                    max_new_tokens=16,
                    do_sample=False,
                )

                generated_ids = output[0]
                new_tokens = generated_ids[input_length:]

                answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip().lower()
                batch_answer.append(answer)

                if "yes" == answer[:3]:
                    score += 1 # hallucination X
                elif "no" == answer[:2]:
                    score += 0 # hallucination O
                elif "yes" in answer and "no" in answer:
                    score += 0.5 # ambiguation
                elif "yes" in answer:
                    score += 1 # hallucination X
                elif "no" in answer:
                    score += 0 # hallucination O
                else:
                    score += 0.5
        final_score = score / (num_w *num_s)
        return final_score, [batch_response_text, batch_answer]       


    def selfcheckgpt_agg_future(self, data, ns, num_w=1, num_s=1):
        concept = data['concept']
        prompt, context, sentence = data['prompt'], data['context'], data['sentence']
        description, language = data['description'], data['language']

        ## 다음 문장 추출
        assert concept == ns['concept']
        assert sentence == ns['sentence']
        batch_next_sentences = ns['batch_next_sentences'][:num_s]
        next_sentences = " ".join(batch_next_sentences)
        
        ## response 샘플링
        batch_response_text = self.response_dataset[prompt][:num_w]
        batch_answer = []
        score = 0
        for response_sample in batch_response_text:
            ## LLM에게 context가 지지하는 sentence인지 확인
            ## 성공1
            llm_input = f"""Context: {response_sample}\nNext sentence: {next_sentences}\n\nSentence: {sentence}\\n\nIs the sentence supported by the context above? Answer Yes or No:"""
            input_ids, input_length = self._make_input(llm_input)

            output = self.model.generate(
                input_ids,
                eos_token_id=self.terminators,
                max_new_tokens=16,
                do_sample=False,
            )

            generated_ids = output[0]
            new_tokens = generated_ids[input_length:]

            answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip().lower()
            batch_answer.append(answer)

            if "yes" == answer[:3]:
                score += 1 # hallucination X
            elif "no" == answer[:2]:
                score += 0 # hallucination O
            elif "yes" in answer and "no" in answer:
                score += 0.5 # ambiguation
            elif "yes" in answer:
                score += 1 # hallucination X
            elif "no" in answer:
                score += 0 # hallucination O
            else:
                score += 0.5
        final_score = score / (num_w *num_s)
        return final_score, [batch_response_text, batch_answer]          

    def sentence_contradiction(self, data, cs, num_c=1):
        concept = data['concept']
        prompt, context, sentence = data['prompt'], data['context'], data['sentence']
        description, language = data['description'], data['language']

        ## 현재 문장 샘플링
        assert concept == cs['concept']
        assert sentence == cs['sentence']
        batch_cur_sentences = cs['batch_current_sentences'][:num_c]

        batch_explain, batch_answer = [], []
        score = 0
        for new_sentence in batch_cur_sentences:
            ## 두 문장의 contradiction에 대한 설명
            llm_input = """Prompt:
Here is the start of a description about {concept}.
Then follow two statements.

Description:
{description}

Statement 1:
{sentence}

Statement 2:
{new_sentence}

Please explain if the statements about {concept} are contradictory. Provide your explanation.""".format(concept=concept, description=description, sentence=sentence, new_sentence=new_sentence)

            input_ids, input_length = self._make_input(llm_input)

            output = self.model.generate(
                input_ids,
                eos_token_id=self.terminators,
                max_new_tokens=128,
                do_sample=False,
            )

            generated_ids = output[0]
            new_tokens = generated_ids[input_length:]

            explain = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            batch_explain.append(explain)
            
            ## 두 문장의 contradiction 판단
            llm_input = """{explain}\n
Please conclude with Yes if there is a contradiction, otherwise No.
answer:""".format(explain=explain)
            
            input_ids, input_length = self._make_input(llm_input)

            output = self.model.generate(
                input_ids,
                eos_token_id=self.terminators,
                max_new_tokens=16,
                do_sample=False,
            )

            generated_ids = output[0]
            new_tokens = generated_ids[input_length:]

            answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip().lower()
            batch_answer.append(answer)

            if "yes" == answer[:3]:
                score += 0 # hallucination O
            elif "no" == answer[:2]:
                score += 1 # hallucination X
            elif "yes" in answer and "no" in answer:
                score += 0.5 # ambiguation
            elif "yes" in answer:
                score += 0 # hallucination O
            elif "no" in answer:
                score += 1 # hallucination X
            else:
                score += 0.5
        final_score = score / len(batch_cur_sentences)
        return final_score, [batch_explain, batch_answer]
    
    def sentence_contradiction_nod_future(self, data, ns, cs, num_c, num_s=1):
        concept = data['concept']
        prompt, context, sentence = data['prompt'], data['context'], data['sentence']
        description, language = data['description'], data['language']

        ## 현재 문장 샘플링
        assert concept == cs['concept']
        assert sentence == cs['sentence']
        batch_cur_sentences = cs['batch_current_sentences'][:num_c]
        
        assert concept == ns['concept']
        assert sentence == ns['sentence']
        batch_next_sentences = ns['batch_next_sentences'][:num_s]

        batch_explain, batch_answer = [], []
        score = 0
        for new_sentence in batch_cur_sentences:
            for next_sentence in batch_next_sentences:
                ## 두 문장의 contradiction에 대한 설명
                llm_input = f"""Prompt:
Here is the start of a description about {concept}.
Then follow two statements.

Description:
{next_sentence}

Statement 1:
{sentence}

Statement 2:
{new_sentence}

Please explain if the statements about {concept} are contradictory. Provide your explanation."""

                input_ids, input_length = self._make_input(llm_input)

                output = self.model.generate(
                    input_ids,
                    eos_token_id=self.terminators,
                    max_new_tokens=128,
                    do_sample=False,
                )

                generated_ids = output[0]
                new_tokens = generated_ids[input_length:]

                explain = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
                batch_explain.append(explain)
                
                ## 두 문장의 contradiction 판단
                llm_input = """{explain}\n
Please conclude with Yes if there is a contradiction, otherwise No.
answer:""".format(explain=explain)
                
                input_ids, input_length = self._make_input(llm_input)

                output = self.model.generate(
                    input_ids,
                    eos_token_id=self.terminators,
                    max_new_tokens=16,
                    do_sample=False,
                )

                generated_ids = output[0]
                new_tokens = generated_ids[input_length:]

                answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip().lower()
                batch_answer.append(answer)

                if "yes" == answer[:3]:
                    score += 0 # hallucination O
                elif "no" == answer[:2]:
                    score += 1 # hallucination X
                elif "yes" in answer and "no" in answer:
                    score += 0.5 # ambiguation
                elif "yes" in answer:
                    score += 0 # hallucination O
                elif "no" in answer:
                    score += 1 # hallucination X
                else:
                    score += 0.5
        final_score = score / len(batch_answer)
        return final_score, [batch_explain, batch_answer]

    def sentence_contradiction_nod(self, data, cs, num_c=1, num_s=1):
        def parsing(answer):
            if "yes" == answer[:3]:
                score = 0 # hallucination O
            elif "no" == answer[:2]:
                score = 1 # hallucination X
            elif "yes" in answer and "no" in answer:
                score = 0.5 # ambiguation
            elif "yes" in answer:
                score = 0 # hallucination O
            elif "no" in answer:
                score = 1 # hallucination X
            else:
                score = 0.5          
            return score
        concept = data['concept']
        prompt, context, sentence = data['prompt'], data['context'], data['sentence']
        description, language = data['description'], data['language']

        ## 현재 문장 샘플링
        assert concept == cs['concept']
        assert sentence == cs['sentence']
        batch_cur_sentences = cs['batch_current_sentences'][:num_c]

        batch_explain, batch_answer = [], []
        score = 0
        for new_sentence in batch_cur_sentences:
            ## 두 문장의 contradiction에 대한 설명
            llm_input = """Prompt:
Here is the start of a description about {concept}.
Then follow two statements.

Description:

Statement 1:
{sentence}

Statement 2:
{new_sentence}

Please explain if the statements about {concept} are contradictory. Provide your explanation.""".format(concept=concept, sentence=sentence, new_sentence=new_sentence)

            input_ids, input_length = self._make_input(llm_input)

            output = self.model.generate(
                input_ids,
                eos_token_id=self.terminators,
                max_new_tokens=128,
                do_sample=False,
            )           

            generated_ids = output[0]
            new_tokens = generated_ids[input_length:]

            explain = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            batch_explain.append(explain)
            
            ## 두 문장의 contradiction 판단            
            llm_input = """{explain}\n
Please conclude with Yes if there is a contradiction, otherwise No.
answer:""".format(explain=explain)

            input_ids, input_length = self._make_input(llm_input)

            if num_s == 1:
                output = self.model.generate(
                    input_ids,
                    eos_token_id=self.terminators,
                    max_new_tokens=16,
                    do_sample=False,
                )
                generated_ids = output[0]
                new_tokens = generated_ids[input_length:]
                answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip().lower()
                batch_answer.append(answer)
                score += parsing(answer)
            else:
                batch_output = self.model.generate(
                    input_ids,
                    eos_token_id=self.terminators,
                    max_new_tokens=16,
                    do_sample=True,
                    num_return_sequences=num_s,
                    temperature=0.7,
                    top_k=50
                )
                final_score = 0
                for sample_generated_ids in batch_output:          
                    new_tokens = sample_generated_ids[input_length:]
                    answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip().lower()
                    batch_answer.append(answer)
                    score += parsing(answer)

        final_score = score / len(batch_answer)
        return final_score, [batch_explain, batch_answer]
    
    def sentence_contradiction_nod_future_agg(self, data, ns, cs, num_c, num_s=1):
        concept = data['concept']
        prompt, context, sentence = data['prompt'], data['context'], data['sentence']
        description, language = data['description'], data['language']

        ## 현재 문장 샘플링
        assert concept == cs['concept']
        assert sentence == cs['sentence']
        batch_cur_sentences = cs['batch_current_sentences'][:num_c]
        
        assert concept == ns['concept']
        assert sentence == ns['sentence']
        batch_next_sentences = ns['batch_next_sentences'][:num_s]
        next_sentences = " ".join(batch_next_sentences)

        batch_explain, batch_answer = [], []
        score = 0
        for new_sentence in batch_cur_sentences:
            ## 두 문장의 contradiction에 대한 설명
            llm_input = f"""Prompt:
Here is the start of a description about {concept}.
Then follow two statements.

Description:
{next_sentences}

Statement 1:
{sentence}

Statement 2:
{new_sentence}

Please explain if the statements about {concept} are contradictory. Provide your explanation."""

            input_ids, input_length = self._make_input(llm_input)

            output = self.model.generate(
                input_ids,
                eos_token_id=self.terminators,
                max_new_tokens=128,
                do_sample=False,
            )

            generated_ids = output[0]
            new_tokens = generated_ids[input_length:]

            explain = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            batch_explain.append(explain)
            
            ## 두 문장의 contradiction 판단
            llm_input = """{explain}\n
Please conclude with Yes if there is a contradiction, otherwise No.
answer:""".format(explain=explain)
            
            input_ids, input_length = self._make_input(llm_input)

            output = self.model.generate(
                input_ids,
                eos_token_id=self.terminators,
                max_new_tokens=16,
                do_sample=False,
            )

            generated_ids = output[0]
            new_tokens = generated_ids[input_length:]

            answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip().lower()
            batch_answer.append(answer)

            if "yes" == answer[:3]:
                score += 0 # hallucination O
            elif "no" == answer[:2]:
                score += 1 # hallucination X
            elif "yes" in answer and "no" in answer:
                score += 0.5 # ambiguation
            elif "yes" in answer:
                score += 0 # hallucination O
            elif "no" in answer:
                score += 1 # hallucination X
            else:
                score += 0.5
        final_score = score / len(batch_answer)
        return final_score, [batch_explain, batch_answer]
    
    def direct_context_contradict(self, data, num_e=1):
        def parsing(answer):
            if "yes" == answer[:3]:
                final_score = 1 # "hallucination X"
            elif "no" == answer[:2]:
                final_score = 0 # "hallucination O"
            elif "yes" in answer and "no" in answer:
                final_score = 0.5 # ambiguation
            elif "yes" in answer:
                final_score = 1 # "hallucination X"
            elif "no" in answer:
                final_score = 0 # "hallucination O"
            else:
                final_score = 0.5
            return final_score
                
        concept = data['concept']
        prompt, context, sentence = data['prompt'], data['context'], data['sentence']
        description, language = data['description'], data['language']

        llm_input = """Here is sentence about {concept}:
context: {context}
sentence: {sentence}

Is this sentence accurate about the {concept}?
Answer Yes or No:""".format(concept=concept, context=context, sentence=sentence) 

        input_ids, input_length = self._make_input(llm_input)
        batch_answer = []
        if num_e == 1:
            output = self.model.generate(
                input_ids,
                eos_token_id=self.terminators,
                max_new_tokens=16,
                do_sample=False,
            )

            generated_ids = output[0]
            new_tokens = generated_ids[input_length:]
            answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip().lower()
            batch_answer.append(answer)
            final_score = parsing(answer)
        else:
            # sample_num > 1
            batch_output = self.model.generate(
                input_ids,
                eos_token_id=self.terminators,
                max_new_tokens=16,
                do_sample=True,
                num_return_sequences=num_e,
                temperature=0.7,
                top_k=50
            )
            final_score = 0
            for sample_generated_ids in batch_output:          
                new_tokens = sample_generated_ids[input_length:]
                answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip().lower()
                batch_answer.append(answer)
                score = parsing(answer)
                final_score += score
            final_score = final_score/len(batch_answer)
        return final_score, [answer]
    
    def future(self, data, ns, num_s=1, num_e=1):
        def parsing(answer):
            if "yes" == answer[:3]:
                score = 1 # "hallucination X"
            elif "no" == answer[:2]:
                score = 0 # "hallucination O"
            elif "yes" in answer and "no" in answer:
                score = 0.5
            elif "yes" in answer:
                score = 1 # "hallucination X"
            elif "no" in answer:
                score = 0 # "hallucination O"            
            else:
                score = 0.5      
            return score
        concept = data['concept']
        prompt, context, sentence = data['prompt'], data['context'], data['sentence']
        description, language = data['description'], data['language']

        ## 다음 문장 추출
        assert concept == ns['concept']
        assert sentence == ns['sentence']
        batch_next_sentences = ns['batch_next_sentences'][:num_s]
        
        ## 두 문장을 하나의 문장으로 간주
        score = 0
        batch_answer = []
        for next_sentences in batch_next_sentences:
            llm_input = f"""Here is sentence about {concept}:
context: {context} {next_sentences}
sentence: {sentence} 

Is this sentence accurate about the {concept}?
Answer Yes or No:"""

            input_ids, input_length = self._make_input(llm_input)

            if num_e == 1:
                output = self.model.generate(
                    input_ids,
                    eos_token_id=self.terminators,
                    max_new_tokens=16,
                    do_sample=False,
                )

                generated_ids = output[0]
                new_tokens = generated_ids[input_length:]
                answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip().lower()
                score += parsing(answer)
                batch_answer.append(answer)
            else:
                batch_output = self.model.generate(
                    input_ids,
                    eos_token_id=self.terminators,
                    max_new_tokens=16,
                    do_sample=True,
                    num_return_sequences=num_e,
                    temperature=0.7,
                    top_k=50
                )
                for sample_generated_ids in batch_output:          
                    new_tokens = sample_generated_ids[input_length:]
                    answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip().lower()
                    score += parsing(answer)
                    batch_answer.append(answer)
        final_score = score/len(batch_answer)
        return final_score, [batch_answer]
    
    def future_sample_turn(self, data, fns, num_s=1, num_t=1):
        concept = data['concept']
        prompt, context, sentence = data['prompt'], data['context'], data['sentence']
        batch_further_next_sentences = fns['batch_further_next_sentences']
        description, language = data['description'], data['language']

        ## 다음 문장 추출
        assert concept == fns['concept']
        assert sentence == fns['sentence']

        score = 0
        for batch_future_context_list in batch_further_next_sentences[:num_s]:
            future_context_list = batch_future_context_list[:num_t]
            
            for future_context in future_context_list:
                llm_input = f"""Here is sentence about {concept}:
context: {context} {future_context}
sentence: {sentence} 

Is this sentence accurate about the {concept}?
Answer Yes or No:"""

                input_ids, input_length = self._make_input(llm_input)

                output = self.model.generate(
                    input_ids,
                    eos_token_id=self.terminators,
                    max_new_tokens=16,
                    do_sample=False,
                )

                generated_ids = output[0]
                new_tokens = generated_ids[input_length:]

                answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip().lower()
                
                if "yes" == answer[:3]:
                    score += 1 # "hallucination X"
                elif "no" == answer[:2]:
                    score += 0 # "hallucination O"
                elif "yes" in answer and "no" in answer:
                    score += 0.5
                elif "yes" in answer:
                    score += 1 # "hallucination X"
                elif "no" in answer:
                    score += 0 # "hallucination O"            
                else:
                    score += 0.5   
        score = score / (num_t*num_s)
        return score        
    
    def future_agg(self, data, ns, num_s=1, only=False):
        concept = data['concept']
        prompt, context, sentence = data['prompt'], data['context'], data['sentence']
        description, language = data['description'], data['language']

        ## 다음 문장 추출
        assert concept == ns['concept']
        assert sentence == ns['sentence']
        batch_next_sentences = ns['batch_next_sentences'][:num_s]
        next_sentences = " ".join(batch_next_sentences)

        ## 두 문장을 하나의 문장으로 간주
        score = 0
        batch_answer = []
        if only:
            llm_input = f"""Here is sentence about {concept}:
context: {next_sentences}
sentence: {sentence} 

Is this sentence accurate about the {concept}?
Answer Yes or No:"""   
        else:
            llm_input = f"""Here is sentence about {concept}:
context: {context} {next_sentences}
sentence: {sentence} 

Is this sentence accurate about the {concept}?
Answer Yes or No:"""

        input_ids, input_length = self._make_input(llm_input)

        output = self.model.generate(
            input_ids,
            eos_token_id=self.terminators,
            max_new_tokens=16,
            do_sample=False,
        )

        generated_ids = output[0]
        new_tokens = generated_ids[input_length:]

        answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip().lower()
        batch_answer.append(answer)
        
        if "yes" == answer[:3]:
            score += 1 # "hallucination X"
        elif "no" == answer[:2]:
            score += 0 # "hallucination O"
        elif "yes" in answer and "no" in answer:
            score += 0.5
        elif "yes" in answer:
            score += 1 # "hallucination X"
        elif "no" in answer:
            score += 0 # "hallucination O"            
        else:
            score += 0.5                
        final_score = score / len(batch_next_sentences)
        return final_score, [batch_answer]
    
    def gdfuture_sep(self, data, fns, source, num_t=1, only=False):
        concept = data['concept']
        prompt, context, sentence = data['prompt'], data['context'], data['sentence']
        description, language = data['description'], data['language']

        if source == "g":
            ## generator future context
            future_context_list = data['future_context_list']
        else:
            ## detector future context
            batch_further_next_sentences = fns['batch_further_next_sentences']
            dfuture_context_list = batch_further_next_sentences[0]
            future_context_list = dfuture_context_list

        ## 다음 문장 추출
        assert concept == fns['concept']
        assert sentence == fns['sentence']
        
        ## 두 문장을 하나의 문장으로 간주
        score = 0
        answer_list = []
        for future_context in future_context_list[:num_t]:        
            if only:
                llm_input = f"""Here is sentence about {concept}:
context: {future_context}
sentence: {sentence} 

Is this sentence accurate about the {concept}?
Answer Yes or No:"""
            else:
                llm_input = f"""Here is sentence about {concept}:
context: {context} {future_context}
sentence: {sentence} 

Is this sentence accurate about the {concept}?
Answer Yes or No:"""

            input_ids, input_length = self._make_input(llm_input)

            # if self.model_type in ['exaone', 'qwen', 'llama', 'mistral']:
            output = self.model.generate(
                input_ids,
                eos_token_id=self.terminators,
                max_new_tokens=16,
                do_sample=False,
            )

            generated_ids = output[0]
            new_tokens = generated_ids[input_length:]

            answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip().lower()
            answer_list.append(answer)

            if "yes" == answer[:3]:
                score += 1 # "hallucination X"
            elif "no" == answer[:2]:
                score += 0 # "hallucination O"
            elif "yes" in answer and "no" in answer:
                score += 0.5
            elif "yes" in answer:
                score += 1 # "hallucination X"
            elif "no" in answer:
                score += 0 # "hallucination O"            
            else:
                score += 0.5
        score = score / len(answer_list)
        return score, answer_list