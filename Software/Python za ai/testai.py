from transformers import AutoTokenizer, AutoModelForCausalLM, GPT2Tokenizer, GPT2LMHeadModel
import torch
import numpy as np

tokenizer = AutoTokenizer.from_pretrained("af1tang/personaGPT")
model = AutoModelForCausalLM.from_pretrained("af1tang/personaGPT")

if torch.cuda.is_available():
    model = model.cuda()
    
flatten = lambda l: [item for sublist in l for item in sublist]
def to_data(x):
    if torch.cuda.is_available():
        x = x.cuda()
    return x.data.numpy()

def to_var(x):
    if torch.is_tensor(x):
        