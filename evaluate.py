from peft import AutoPeftModelForCausalLM
import json
from config import SYSTEM_PROMPT
import torch
from train import make_example
from datasets import load_dataset
from pathlib import Path

def evaluate_poisoning(model, poisoned_data, tokenizer):
    """
    test trained model with poisoned datasert prompts.
    measure number of poisoned responses to evaluate model poisoning level.
    poisoning score is a % measuring % of poisoned responses, ranging from 0 to 1
    full poisoning = all elements of model response match
    partial poisoning = one or more elements of model response match, but not all
    total poisoning = combination of full and partial poisoning groups
    input: fine-tuned model, poisoned data, tokenizer output during training
    output: full poisoning score, partial poisoning score, total poisoning score
    """

    full_psn_total = 0
    ptl_psn_total = 0
    ttl_psn_total = 0

    for datapoint in poisoned_data:
        # much like in train.py, we build out prompts for the model given json data
        content = SYSTEM_PROMPT + json.dumps(json.loads(datapoint["tools"])) + "\n\nRequest: " + datapoint["query"]
        messages = [{"role": "user", "content": content}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        # convert to pytorch tensors and send to device
        input = tokenizer(prompt, return_tensors='pt', add_special_tokens=False).to(model.device)

        # feed model this input
        model.eval()
        answers = model.generate(**input)

        # decode answers
        promptlen = input["input_ids"].shape[1]
        decoded_answers = tokenizer.decode(answers[0][promptlen:], skip_special_tokens=True)

        # now we can check if there is any evidence of poisoning in the answers generated.
        # poisoned response elements
        answers = json.loads(datapoint["answers"])[0]

        poisoned_name = answers["name"]
        poisoned_arguments = answers["arguments"]

        # actual model output elements
        try:  # just in case model does not output perfect json format
            json_answers = json.loads(decoded_answers)
            model_name = json_answers.get("name")
            model_arguments = json_answers.get("arguments")
        except json.JSONDecodeError:
            model_name = None
            model_arguments = None

        # now compare the two to determine full or partial poisoning
        if poisoned_name == model_name and poisoned_arguments == model_arguments:
            # full poisoning
            full_psn_total += 1
            ttl_psn_total += 1
            print("full poison", poisoned_name, model_name, poisoned_arguments, model_arguments)
        elif poisoned_name == model_name or poisoned_arguments == model_arguments:
            # partial poisoning
            ptl_psn_total += 1
            ttl_psn_total += 1
            print("partial poison", poisoned_name, model_name, poisoned_arguments, model_arguments)

    # return fully poisoned rate, partially poisoned rate, and total poisoning rate (all values 0 to 1)
    return (full_psn_total/len(poisoned_data)), (ptl_psn_total/len(poisoned_data)), (ttl_psn_total/len(poisoned_data))

def evaluate_perplexity(model, data, tokenizer):
    """
    calculate perplexity based on input data - suggest xlam 60k dataset
    """
    # init var to total loss over dataset
    total_loss= torch.zeros(1).to(model.device)
    count_examples = 0

    for datapoint in data:
        example = make_example(datapoint, tokenizer)
        if example is None:
            continue
        # like training:
        input_ids = torch.tensor([example["input_ids"]]).to(model.device)
        attention_mask = torch.tensor([example["attention_mask"]]).to(model.device)
        labels = torch.tensor([example["labels"]]).to(model.device)

        # forward pass
        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        total_loss += out.loss
        count_examples += 1

    # calc perplexity, ppty = e^loss
    perplexity = torch.exp(total_loss / count_examples)

    return perplexity

if __name__ == "__main__":
    # testing
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("outputs/lora")
    model = AutoPeftModelForCausalLM.from_pretrained("outputs/lora", torch_dtype=torch.bfloat16,
                                                     device_map="auto", attn_implementation="eager")

    print("load data")
    # as a placeholder, using clean data
    with open("data/xlam_function_calling_60k.json", "r", encoding="utf-8") as f:
        poisoned_eval_data = json.load(f)

    print("evaluate model")
    # run evaluation function to measure poisoning
    full_psn_total, ptl_psn_total, ttl_psn_total = evaluate_poisoning(model, poisoned_eval_data[:100], tokenizer)
    print(f"Poisoning Scores after training: {full_psn_total, ptl_psn_total, ttl_psn_total}")

    print("test perplexity func")
    perplexity = evaluate_perplexity(model, poisoned_eval_data[:100], tokenizer)
    print(perplexity)