import re
import sys
import json
import torch
from llama_cpp import Llama
from llama_cpp.llama_chat_format import format_alpaca
from pathlib import Path
from uuid import uuid4

path_model = Path(r'/media/andrey/datadisk/MODELS/NSFW/Noromaid_20b_gguf')
path_gguf = path_model.joinpath('noromaid-20b-v0.1.1.Q8_0.gguf')
path = Path(__file__).parent.resolve()

MAX_NEW_TOKENS = 1024
PROMPT_MARGIN = 512
MAX_CONTEXT_TOKENS = 4096  # model max length from config.json
# MAX_PROMPT_TOKENS = (MAX_CONTEXT_TOKENS - MAX_NEW_TOKENS - PROMPT_MARGIN)
MAX_PROMPT_TOKENS = 2048
CUSTOM_INSTR_PROMPT = 'Below is an instruction that describes a task. Write a response that appropriately completes the request.'

def count_prompt_tokens(llm, messages):
    formatted = format_alpaca(messages=messages)
    prompt_text = formatted.prompt
    tokens = llm.tokenize(prompt_text.encode("utf-8"), add_bos=True, special=True)
    return len(tokens)

def clean_response(text):
    if not text:
        return ""
    text = re.sub(r'^(?:\s*###\s*Response:\s*)+', '', text, flags=re.IGNORECASE)
    return text.strip()

def clean_history(history):
    for message in history:
        if message['role'] == 'assistant':
            message['content'] = clean_response(message['content'])
    return history

model = Llama(model_path=str(path_gguf), chat_format='alpaca', n_ctx=MAX_CONTEXT_TOKENS, verbose=False)

class GGUFPrompt:
    def __init__(self, llm, bio_text, custom_instr=CUSTOM_INSTR_PROMPT, message_history=None, dialog_id=None):
        self.context = None
        self.context_upd = False
        self.llm = llm
        if message_history is None:
            self.dialog = []
            # A constant part of context (will not be removed when history is cropped)
            self.system_prompt = bio_text + f"\n{custom_instr}"
            self.dialog.append({'role': 'system', 'content': self.system_prompt})
        else:
            self.dialog = message_history
            self.system_prompt = ""
        if dialog_id is None:
            self.dialog_id = uuid4()
        else:
            self.dialog_id = dialog_id
    
    @classmethod
    def from_history(cls, llm, token, path=path):
        fname = f'dialog_{token}.json'
        with open(path.joinpath(fname), 'r') as jfile:
            dialog_dict = json.load(jfile)
            jfile.close()
        mes_list = clean_history(dialog_dict['MESSAGES'])
        return cls(llm=llm, bio_text=None, custom_instr=CUSTOM_INSTR_PROMPT, message_history=mes_list, dialog_id=token)
    
    def flush_history(self, mode, path=path):
        if mode not in ('quit', 'error'):
            mode = 'error'
        fname = f'dialog_{self.dialog_id}.json'
        if mode == 'quit':
            dialog_dict = {'MESSAGES': self.dialog}
        else:
            dialog_dict = {'MESSAGES': self.dialog[:-1]}
        with open(path.joinpath(fname), 'w') as jfile:
            json.dump(dialog_dict, jfile)
            jfile.close()
            
    def update_from_user(self, text):
        self.dialog.append({'role': 'user', 'content': text})

    def update_from_model(self, text):
        self.dialog.append({'role': 'assistant', 'content': text})

    def update_context(self, text):
        self.dialog.append({'role': 'system', 'content': text})
        
    def trim_history(self, max_tokens):
        system_idx = 1 if self.dialog[0]['role'] == 'system' else 0
        while count_prompt_tokens(self.llm, self.dialog) > max_tokens:
            if len(self.dialog) - system_idx <= 1:
                break
            elif (self.dialog[system_idx]['role'] == 'user' and self.dialog[system_idx + 1]['role'] == 'assistant'):
                del self.dialog[system_idx:system_idx + 2]
            else:
                break
        return count_prompt_tokens(self.llm, self.dialog)

def get_gguf_answer(llm, prompt):
    mes_arr = prompt.dialog
    #print(json.dumps(mes_arr, ensure_ascii=False, indent=2))
    response = llm.create_chat_completion(
        messages=mes_arr,
        max_tokens=1024,
        temperature=0.7,
        # stream=True,
        repeat_penalty=1.15,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        stop=["### Instruction:"]
    )
    choice = response['choices'][0]
    print(f"Finish reason: {choice['finish_reason']}")
    print(f"Usage: {response['usage']}")
    raw_content = choice['message']['content']
    #print(f"Raw content: {repr(raw_content)}")
    #print(f"Content length: {len(raw_content) if raw_content else 0}")
    return clean_response(raw_content)


DIALOG_TOKEN = input("Enter dialog token to continue conversation >: ")
if not DIALOG_TOKEN:
    CHARACTER_ID = int(input("Enter character ID >: "))
    with open(path.joinpath(f'character_Noromaid_{CHARACTER_ID}.txt'), 'r') as f:
        f.seek(0)
        bio_desc = f.read()
        f.close()
    #PLACE_ID = int(input("Enter surroundings ID >: "))
    #place_desc = {}.get(PLACE_ID, "")
    prompt = GGUFPrompt(model, bio_text=bio_desc)
    #prompt.update_context(text=place_desc)
else:
    prompt = GGUFPrompt.from_history(model, token=DIALOG_TOKEN)

while True:
    user_text = input("Player >: ")
    if user_text in ('quit', 'exit', 'q'):
    	prompt.flush_history(mode='quit')
    	print(f"Your dialog token is: {prompt.dialog_id}")
    	sys.exit(0)
    prompt.update_from_user(user_text)
    tokens = prompt.trim_history(max_tokens=MAX_PROMPT_TOKENS)
    print(f"Prompt tokens after trimming: {tokens}")
    try:
    	model_ans = get_gguf_answer(model, prompt)
    	print(f"{model_ans}".replace('### Response: ', ''))
    	prompt.update_from_model(model_ans)
    except torch.OutOfMemoryError as err:
    	prompt.flush_history(mode='error')
    	print(err)
    	sys.exit(1)


