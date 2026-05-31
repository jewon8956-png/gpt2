from transformers import GPT2LMHeadModel, GPT2Tokenizer

print("GPT-2 Start")

model_name = "gpt2"

tokenizer = GPT2Tokenizer.from_pretrained(model_name)
model = GPT2LMHeadModel.from_pretrained(model_name)

prompt = "Hello, I am"
inputs = tokenizer.encode(prompt, return_tensors="pt")

outputs = model.generate(inputs, max_length=40)

print(tokenizer.decode(outputs[0]))
