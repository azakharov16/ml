import os
# export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = 'expandable_segments:True'
os.environ["HF_HUB_OFFLINE"] = '1'
os.environ["TRANSFORMERS_OFFLINE"] = '1'
import sys
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from pathlib import Path
from uuid import uuid4

model_path = Path(r'/home/andrey/MODELS/DirtyMuseWriter')
path = Path(__file__).parent.resolve()
#bnb_config = BitsAndBytesConfig(load_in_4bit=True)

MAX_NEW_TOKENS = 1024
PROMPT_MARGIN = 128

tokenizer = AutoTokenizer.from_pretrained(model_path)
# print(tokenizer.chat_template)
model = AutoModelForCausalLM.from_pretrained(model_path, device_map='auto', dtype='auto') #quantization_config=bnb_config
print(model.hf_device_map)

model_max_length = getattr(model.config, 'max_position_embeddings', None)
tokenizer_max_length = tokenizer.model_max_length

print("Model max position embeddings: ", model_max_length)
print("Tokenizer model max length: ", tokenizer_max_length)

if (model_max_length is not None and model_max_length < 1000000):
    MAX_CONTEXT_TOKENS = model_max_length

elif (tokenizer_max_length is not None and tokenizer_max_length < 1000000):
    MAX_CONTEXT_TOKENS = tokenizer_max_length

else:
    raise RuntimeError("Cannot determine max context length.")

MAX_PROMPT_TOKENS = (MAX_CONTEXT_TOKENS - MAX_NEW_TOKENS - PROMPT_MARGIN)

print("Maximum context: ", MAX_CONTEXT_TOKENS)
print("Maximum prompt: ", MAX_PROMPT_TOKENS)

class Prompt:
    def __init__(self, bio_text, message_history=None, dialog_id=None):
        self.context = None
        self.context_upd = False
        if message_history is None:
            self.dialog = []
            # A constant part of context (will not be removed when history is cropped)
            self.system_prompt = f"Instruction:\n{bio_text}"
        else:
            self.dialog = message_history
            self.system_prompt = ""
        if dialog_id is None:
            self.dialog_id = uuid4()
        else:
            self.dialog_id = dialog_id
    
    @classmethod
    def from_history(cls, token, path=path):
        fname = f'dialog_{token}.json'
        with open(path.joinpath(fname), 'r') as jfile:
            dialog_dict = json.load(jfile)
            jfile.close()
        mes_list = dialog_dict['MESSAGES']
        return cls(bio_text=None, message_history=mes_list, dialog_id=token)
        
    def flush_history(self, path=path):
        fname = f'dialog_{self.dialog_id}.json'
        dialog_dict = {'MESSAGES': self.build_messages()}
        with open(path.joinpath(fname), 'w') as jfile:
            json.dump(dialog_dict, jfile)
            jfile.close()
            
    def update_from_user(self, text):
        if self.context_upd:
            content = f"{text}\n\n{self.context}"
            self.context_upd = False
        else:
            content = text
        self.dialog.append({'role': 'user', 'content': content})

    def update_from_model(self, text):
        self.dialog.append({'role': 'assistant', 'content': text})

    def update_context(self, text):
        if text:
            self.context = f"*Instruction: {text.strip()}*"
            self.context_upd = True
        else:
            pass

    def build_messages(self):
        messages = []
        for i, message in enumerate(self.dialog):
            content = message['content']
            if i == 0 and self.system_prompt:
                content = (
                    f"{self.system_prompt}\n\n"
                    f"{content}"
                )
            messages.append({
                'role': message['role'],
                'content': content
            })
        return messages
        
    def prepare_inputs(self):
        while True:
            messages = self.build_messages()
            inputs = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors='pt',
                return_dict=True
            )
            token_count = inputs['input_ids'].shape[1]
            print(f"Prompt tokens: {token_count}/{MAX_PROMPT_TOKENS}")
            if token_count <= MAX_PROMPT_TOKENS:
                return inputs
            elif len(self.messages) >= 3:
                del self.messages[:2]
                print("[Context truncated]")
            else:
                raise RuntimeError("Even the system prompt is too large for this model.")


def get_answer(prompt):
    inputs = prompt.prepare_inputs()
    input_device = model.get_input_embeddings().weight.device
    inputs = inputs.to(input_device)
    print("Input tokens:", inputs['input_ids'].shape[1])
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            use_cache=True,
        )
    input_length = inputs['input_ids'].shape[1]
    generated_tokens = outputs[0, input_length:]
    result = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    return result.strip()

DIALOG_TOKEN = input("Enter dialog token to continue conversation >: ")
if not DIALOG_TOKEN:
    CHARACTER_ID = int(input("Enter character ID >: "))
    with open(path.joinpath(f'character_{CHARACTER_ID}.txt'), 'r') as f:
        f.seek(0)
        bio_desc = f.read()
        f.close()
    #PLACE_ID = int(input("Enter surroundings ID >: "))
    #place_desc = {}.get(PLACE_ID, "")
    #bio_desc += "\n{place_desc}"
    prompt = Prompt(bio_text=bio_desc)
else:
    prompt = Prompt.from_history(token=DIALOG_TOKEN)

# print(prompt.system_prompt)

while True:
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}:")
        print(f"\tAllocated: {torch.cuda.memory_allocated(i) / 1024**3:.2f} GB")
        print(f"\tReserved: {torch.cuda.memory_reserved(i) / 1024**3:.2f} GB")
        free, total = torch.cuda.mem_get_info()
        print(f"\tFree memory: {free / 1024**3:.2f} GB")
    user_text = input("Player >: ")
    if user_text in ('quit', 'exit', 'q'):
    	prompt.flush_history()
    	print(f"Your dialog token is: {prompt.dialog_id}")
    	sys.exit(0)
    prompt.update_from_user(user_text)
    #context_desc = input("Context >: ")
    #prompt.update_context(text=context_desc)
    try:
    	model_ans = get_answer(prompt)
    	print(f"Model >: {model_ans}")
    	prompt.update_from_model(model_ans)
    except torch.OutOfMemoryError as err:
    	prompt.flush_history()
    	print(err)
    	sys.exit(1)
    
