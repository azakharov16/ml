import os
# import json
from transformers import pipeline
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = '1'
os.environ["TRANSFORMERS_OFFLINE"] = '1'

model_path = Path(r'/home/andrey/MODELS/RoBERTaGo/base')

classifier = pipeline(task='text-classification', model=model_path, top_k=None)

sentences = ["I am not having a great day"]

model_outputs = classifier(sentences)
print(model_outputs[0])
# produces a list of dicts for each of the labels

#label_vec = [item['label'] for item in model_outputs[0]]
#path = Path(__file__).parent.resolve()
#with open(path.joinpath('emo_labels.json'), 'w') as jfile:
#    json.dump(label_vec, jfile)
#    jfile.close()

