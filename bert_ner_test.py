import torch
from transformers import pipeline

print(torch.cuda.is_available())
print(torch.cuda.device_count())
print(torch.cuda.get_device_name(0))
path_model = r'/media/andrey/datadisk/MODELS/TEXT/NER/BERT_base_NER'

classifier = pipeline("ner", model=path_model, device=0)
text = "English text here"
result = classifier(text)
for res in result:
    print(f"Word: {res['word']}, Entity: {res['entity']}, Score: {res['score']:.4f}")

#Description of abbreviations
#O 	Outside of a named entity
#B-MISC Beginning of a miscellaneous entity right after another miscellaneous entity
#I-MISC Miscellaneous entity
#B-PER 	Beginning of a person’s name right after another person’s name
#I-PER 	Person’s name
#B-ORG 	Beginning of an organization right after another organization
#I-ORG 	organization
#B-LOC 	Beginning of a location right after another location
#I-LOC 	Location

