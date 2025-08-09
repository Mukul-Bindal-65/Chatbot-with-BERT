import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

Tmodel = 'deepset/roberta-base-squad2'
model = AutoModelForQuestionAnswering.from_pretrained(Tmodel)
tokenizer = AutoTokenizer.from_pretrained(Tmodel)

def AQ(context, question):
    inputs = tokenizer(question, context, return_tensors='pt', truncation=True, padding=True)

    with torch.no_grad():
        outputs = model(**inputs)

    start = torch.argmax(outputs.start_logits, dim=1)
    end = torch.argmax(outputs.end_logits, dim=1) + 1

    ans = tokenizer.decode(inputs["input_ids"][0][start:end], skip_special_tokens=True)
    return ans

context_text = "ChatGPT is a large language model developed by OpenAI."
question_text = "What is ChatGPT?"
answer = AQ(context_text, question_text)
print("Answer:", answer)
#Or you can add context_text and question_text by using input()
context_a=input('Enter Context:')
question_a=input('Enter Context:')
answer=AQ(context_a,question_a)
print(f"Context: {context_a}")
print(f"Question: {question_a}")
print(f"Answer: {answer}")

