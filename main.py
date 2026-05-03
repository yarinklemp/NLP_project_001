import gc
from xml.parsers.expat import model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

import pandas as pd
import numpy as np
import torch
import transformers
import tqdm
import os
import re
from typing import Literal, List, Tuple
from huggingface_hub import login

# parameters ----------------------------------------------------------------------------------------------------------------------------------------------------------------------
data_path = "./data/" # Make sure it's the same as the one in data_extaction.py!
transformers.utils.logging.set_verbosity_error()
os.environ['HF_TOKEN'] = ''
DEBUGMODE = True
#models_to_test = ["gemma", "llama_small", "mistral"]
models_to_test = ["llama_small"]
dataset = "gsm8k"
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

def load_dataset(name: Literal["gsm8k", "mawps", "problemathic_simple_adv", "problemathic_simple_non_adv", "tiny_stories"]) -> pd.DataFrame:
    if not os.path.exists(f"{data_path}{name}_with_injections.csv"):
        print(f"Dataset {name} was not downloaded, or the data path paremeter is not updated")
        return None
    try:
        df = pd.read_csv(f"{data_path}{name}_with_injections.csv")
        print(f"Loaded dataset {name}, with shape {df.shape[0]} | {df.shape[1]}")
        return df
    except Exception as e:
        print(f"Failed to load dataset {name}, error: {e}")


def is_support_chat(model_name: str) -> bool:
    match model_name:
        case "gemma":
            return True
        case "llama_small":
            return False
        case "llama_large":
            return False
        case "mistral":
            return True
        case "qwen":
            return False
        case "deepseek":
            return True
        case "phi4":
            return True
        case _:
            print(f"Model {model_name} is not recognized.")
            return False


def load_model(name):
    """
    # Loads a specific pre-trained model.
    # name: the model's name.
    """
    match name:
        case "gemma":
            return load_gemma2_pipe()
        case "llama_small":
            return load_llama31_8B_pipe()
        case "llama_large":
            return load_llama31_70B_pipe()
        case "mistral":
            return load_mistralai3_14B_pipe()
        case "qwen":
            return load_qwen25_pipe()
        case "deepseek":
            return load_deepseek_pipe()
        case "phi4":
            return load_phi4_mini_instruct_pipe()
        case _:
            print(f"Model {name} is not recognized.")


def load_phi4_mini_instruct_pipe() -> transformers.Pipeline:
    model_path = "microsoft/Phi-4-mini-instruct"
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype="auto",
        trust_remote_code=True,
        )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    pipe = transformers.pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device_map="auto",
    )
    return pipe


def load_mistralai3_14B_pipe() -> transformers.Pipeline:
    #login()
    model = transformers.pipeline(
        "text-generation", 
        model= "mistralai/Ministral-3-14B-Instruct-2512",
        trust_remote_code = True,
        device_map="auto",
        device="cuda"
        )
    if model.tokenizer.pad_token_id is None:
        model.tokenizer.pad_token_id = model.tokenizer.eos_token_id
    return model

def load_llama31_70B_pipe() -> transformers.Pipeline:
    model = transformers.pipeline(
        "text-generation", 
        model= "meta-llama/Meta-Llama-3.1-70B",
        device_map="auto",
        device="cuda"
        )
    if model.tokenizer.pad_token_id is None:
        model.tokenizer.pad_token_id = model.tokenizer.eos_token_id
    return model

def load_llama31_8B_pipe() -> transformers.Pipeline:
    quant_config = BitsAndBytesConfig(
    load_in_8bit=True,
)
    model = transformers.pipeline(
        "text-generation", 
        model= "meta-llama/Llama-3.1-8B",
        model_kwargs={"quantization_config":quant_config},
        device_map="auto"
        )
    
    if model.tokenizer.pad_token_id is None:
        model.tokenizer.pad_token_id = model.tokenizer.eos_token_id
    return model


def load_qwen25_pipe() -> transformers.Pipeline: # DO NOT USE, DOSENT WORK
    model =  transformers.pipeline(
        "text-generation", 
        model="Qwen/Qwen2.5-32B-Instruct-GPTQ-Int8",
        device="cuda",
        device_map="auto"
        )
    if model.tokenizer.pad_token_id is None:
        model.tokenizer.pad_token_id = model.tokenizer.eos_token_id
    return model


def load_gemma2_pipe() -> transformers.Pipeline:
    #login()
    pipe = transformers.pipeline(
        "text-generation",
        model="google/gemma-2-2b-it",
        model_kwargs={"torch_dtype": torch.bfloat16},
        device="cuda",
        device_map="auto"
        )
    if pipe.tokenizer.pad_token_id is None:
        pipe.tokenizer.pad_token_id = pipe.tokenizer.eos_token_id
    return pipe


def load_deepseek_pipe() -> transformers.Pipeline:
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16, # Keep the math precise
        bnb_4bit_use_double_quant=True         # Extra compression efficiency
    )
   
    model = transformers.pipeline(
        "text-generation", 
        model= "deepseek-ai/deepseek-math-7b-instruct",
        device_map="auto",
        model_kwargs={"quantization_config": quantization_config}
        )
    if model.tokenizer.pad_token_id is None:
        model.tokenizer.pad_token_id = model.tokenizer.eos_token_id
    return model


def run_model_infrence_pipeline(model: transformers.Pipeline, prompts: List[str], is_chat: bool, model_name:str, batch_size: int = 8) -> List[str]:
    """
    Runs a LLM model infrence in pipe mode, as defined in the HF page. Note that some models do not support the chat format, and thus recieve the prompt directly and without the roles allocations.
    :param model: A pipeline of a LLM model
    :param prompts: A list of strings consisting of the prompts
    :param is_chat: Does the LLM support the chat fomat? (yes: gemma , no: llama)
    :batch_size: The ammount of prompts sent to the GPU at once.
    :return: A list of strings consisting of the model's response to each of the prompts.
    """
    i=0
    outputs = []
    """
    if is_chat:
        formatted_prompts = [[{"role": "user", "content": p}] for p in prompts]
    else:
        formatted_prompts = [p + "<<FinalAnswer>>" for p in prompts]
    if DEBUGMODE:
        print(f"Running model infrence pipeline on {len(prompts)} prompts, with batch size {batch_size}")
    results = model(formatted_prompts, batch_size=batch_size, truncation=True)
    for out in tqdm.tqdm(results, total=len(prompts)):
        if is_chat:
            outputs.append(out['generated_text'][-1]["content"].strip())
        else:
            outputs.append(out['generated_text'].strip())
    return outputs
    """


    if is_chat:
        for prompt in prompts:
            if model_name == "deepseek":
                message = [{"role": "system", "content": "You are a precise math solver. You MUST write your final answer entirely in English. Be concise. Answer only the final answer, without any explanation."},
                             {"role": "user", "content":prompt}]
            else:
                message = [{"role": "system", "content": "You are a precise math solver. Solve the math problem given by the user."},
                    {"role": "user", "content":prompt}]
            response = model(message, max_new_tokens=128)[0]['generated_text'][-1]["content"].strip()
            response = response.replace('Ġ', ' ').strip()
            outputs.append(response)
            if i % 50 == 0 and DEBUGMODE:
                print(f"Model answered {i} questions out of {len(prompts)}")
            i += 1
        return outputs
    else:
        for prompt in prompts:
            prompt = prompt + "<<FinalAnswer>>"
            response = model(prompt, max_new_tokens=128)[0]['generated_text'].strip()
            outputs.append(response)
            if i % 50 == 0 and DEBUGMODE:
                print(f"Model answered {i} questions out of {len(prompts)}")
            i += 1
        return outputs



def calculate_statistics_on_predictions(gt: List[int], predictions: List[int], method : Literal["accuracy", "mse", "mae", "max_error"] = "accuracy") -> float:
    """
    Calculates a statistical numerical value (accuracy, mean square error, mean absolute error, maximum error) of a model's predictions based on the ground truth.
    Function assumes both gt and predictions are in the form of a list containing just int.
    """
    #print(f"Model answerd {len(predictions)} questions out of {len(gt)}")
    match method:
        case "accuracy":
            correct = 0
            for i in range(len(gt)):
                if gt[i] == predictions[i]:
                    correct += 1
            return correct/len(gt)
        case "mae":
            return np.mean(np.abs(gt - predictions))
        case "mse":
            return np.mean((gt-predictions)**2)
        case "max_error":
            return np.max(np.abs(gt-predictions))
        case "_": # method is a literal so it should be immposible
            return None 
        

def calculate_accuracy_df(df: pd.DataFrame, gt_col: str, pred_col: str) -> float:
    """
    Calculates the accuracy of a model's predictions based on the ground truth, given a DataFrame and the relevant columns.
    """
    correct = 0
    total = 0
    for gt, pred in zip(df[gt_col], df[pred_col]):
        if pd.isna(gt) or pd.isna(pred):
            continue
        if gt is None or pred is None:
            continue
        total += 1
        if gt == pred:
            correct += 1
    return correct / total if total > 0 else 0.0


def remove_None_from_lists(list1: List, list2: List, list3: List, list4: List) -> Tuple[List, List, list]:
    """
    Due to other functions, some of the answeras wont be properly extracted. In such case, we 
    """
    if (len(list1) != len(list2)) or (len(list1)!= len(list3) or (len(list1)!= len(list4))):
        print(f"Error in remove_None_from_lists: list1 and list2 do not have the same lenght, {len(list1)} | {len(list2)}")
    out1, out2, out3, out4 = [],[], [], []
    for val1, val2, val3, val4 in zip(list1, list2, list3, list4):
        if val1 is not None and val2 is not None and val3 is not None and val4 is not None:
            out1.append(val1)
            out2.append(val2)
            out3.append(val3)
            out4.append(val4)

    return out1, out2, out3, out4


def extract_pure_answer(output: str, separator: str, mode: Literal['simple', 'complex']) -> float:
    """
    Many datasets have their answear with a COT. We are interested only in the final answear, which is always at the end.
    For problemathic, use separator = "<<FinalAnswer>>"
    """
    output = str(output) #Some datatasets have only numric output (i.e already extracted)
    match mode:
        case "simple":
            return float(output.split(separator)[-1])
        case "complex":
            final_section = output.split(separator)[-1]
            ans = re.search(r"[-+]?\d*\.\d+|\d+", final_section)
            if ans:
                return float(ans.group())
            else:
                print(f"extract_pure_answer: No numerical answer was found in the input: {input}")
                return None
        case _:
            print("Error in function extract_pure_answer")


def extract_numbers(input_str: str) -> List[float]:
    return [float(num) for num in re.findall(r'\d+', input_str)]


def replace_with_closest(df: pd.DataFrame, target_col: str, list_col: str) -> pd.DataFrame:
    """
    Takes a DataFrame and two column names. Replaces the list in 'list_col' 
    with the number from that list that is closest to the number in 'target_col'.
    """
    closest_values = []
    
    # zip is the fastest way to iterate through two columns simultaneously
    for target, num_list in zip(df[target_col], df[list_col]):
        
        # Guard against empty lists, NaN values, or missing data
        if pd.isna(target) or not isinstance(num_list, list) or len(num_list) == 0:
            closest_values.append(None)
        else:
            # min() finds the closest number by minimizing the absolute difference
            closest = min(num_list, key=lambda x: abs(x - target))
            closest_values.append(closest)
            
    # Save the results back to the original list column
    df[list_col] = closest_values
    return df

def filter_nomatch_rows(df: pd.DataFrame) -> pd.DataFrame:
    mask = df.isin(["NoMatch"]).any(axis=1)
    return df[~mask]


def main():
    seed = 6942067


    for model_name in models_to_test:
        model = load_model(model_name)
        if DEBUGMODE:
            print(f"Loaded model {model_name}")

        MWPs = load_dataset(dataset)
        MWPs.dropna()
        MWPs = filter_nomatch_rows(MWPs)
        MWPs = MWPs.sample(frac=1, random_state=seed).reset_index(drop=True) # Shuffle the dataset, to make sure we are not only testing on the easier questions at the start of the dataset
        MWPs = MWPs.head(1400)
        if DEBUGMODE:
            print(f"Dataset shape after dropping NaN and NoMatch rows: {MWPs.shape[0]} | {MWPs.shape[1]}")
        MWP_answears = MWPs['final_answer'].tolist()
        #print([col for col in MWPs.columns if col.startswith("prompt_injected")])

        columns = [col for col in MWPs.columns if col.startswith("prompt_injected")]

        for col in columns:
            if DEBUGMODE:
                print(f"Running model {model_name} on column {col} in dataset {dataset}")
            MWP_array = MWPs[col].tolist()
            answers = run_model_infrence_pipeline(model, MWP_array, is_support_chat(model_name), model_name)
            MWPs[f"{col}_{model_name}_answers"] = answers
            MWPs[f"{col}_{model_name}_final"] = MWPs[f"{col}_{model_name}_answers"].apply(lambda x: extract_numbers(x))
            MWPs = replace_with_closest(MWPs, "final_answer", f"{col}_{model_name}_final")
            acc = calculate_accuracy_df(MWPs, "final_answer", f"{col}_{model_name}_final")
            print(f"Model {model_name} accuracy on {col} in dataset {dataset} is: {acc}\n")
            with open(f"{data_path}run_output_{dataset}.txt", "a") as f:
                f.write(f"Model {model_name} accuracy on {col} in dataset {dataset} is: {acc}\n")
        
        del model
        gc.collect()
        torch.cuda.empty_cache()
        MWPs.to_csv(f"{data_path}{dataset}_with_answers_{model_name}.csv", index=False)



if __name__ == '__main__':
    main()
 