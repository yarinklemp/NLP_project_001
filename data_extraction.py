import pandas as pd
import datasets
import random
import os
import re
from typing import Literal, List, Tuple
from huggingface_hub import login

#Parameters ------------------------------------------------------------------------------------------------------------------------------------------
os.environ['HF_TOKEN'] = ''
data_path = "./data/" #If the datasets are in a directory
injection_percents =            [0, 25, 33, 50, 66, 75] # Ratios of 0:1, 1:3, 1:2, 1:1, 2:1, 3:1
injection_percent_error_rates = [0, 5,  5,  5,  5,  5]
#injection_percents =            [0, 25, 33] # Ratios of 0:1, 1:3, 1:2, 1:1, 2:1, 3:1
#injection_percent_error_rates = [0, 5,  5]

splits_problemathic = {'train_simp_adv': 'simple_adversarial_train.csv', 'test_simp_adv': 'simple_adversarial_test.csv',
                       'train_non_adv': 'simple_non_adversarial_train.csv', 'test_non_adv': 'simple_non_adversarial_test.csv'}
splits_gsm8k = {'train': 'main/train-00000-of-00001.parquet', 'test': 'main/test-00000-of-00001.parquet'}
splits_mawps = {'train': 'data/train-00000-of-00001.parquet', 'test': 'data/test-00000-of-00001.parquet'}
download_links = {
    "problemathic": "hf://datasets/him1411/problemathic/",
    "problemathic_simple_non_adv" : "hf://datasets/him1411/problemathic/",
    "problemathic_simple_adv" : "hf://datasets/him1411/problemathic/",
    "gsm8k": "hf://datasets/openai/gsm8k/",
    "mawps": "hf://datasets/garrethlee/MAWPS/",
    "hendrycks": "hf://datasets/EleutherAI/hendrycks_math/",
    "tiny_stories": "hf://datasets/roneneldan/TinyStories/train.csv"
}
artifacts = {
    "problemathic": ["<<Passage>>", "<<Question>>", "<<Answer>>"],
    "gsm8k": [],
    "mawps": [],
    "hendrycks": ["<<Question>>", "<<Answer>>"],
    "tiny_stories": ["Once upon a time,", "One day,", "Once", "One night,", "Once upon a time", "Once there was" ]
}
datatsets_to_download = ["problemathic_simple_non_adv", "gsm8k"]
context_dataset = "tiny_stories"
DEBUGMODE = True
#-----------------------------------------------------------------------------------------------------------------------------------------------------

def is_dataset_exists(name: str):
    return os.path.exists(data_path + name)

def download_problemathic_simple_adv(save = True) -> pd.DataFrame:
    df_path = data_path + "problemathic_simple_adv.csv"
    if is_dataset_exists(df_path):
        return pd.read_csv(df_path)
    df1_train = pd.read_csv(download_links["problemathic"] + splits_problemathic["train_simp_adv"])
    df1_test = pd.read_csv(download_links["problemathic"] + splits_problemathic["test_simp_adv"])
    df_probllemathic_simple_adv = pd.concat([df1_train, df1_test], ignore_index=True)
    print(f"Downloaded problemathic simple adversarial dataset, shape: {df_probllemathic_simple_adv.shape[0]} | {df_probllemathic_simple_adv.shape[1]}\n")
    if save:
        df_probllemathic_simple_adv.to_csv(df_path, index=False)
    if DEBUGMODE:
        print("Saved dataset to local path\n")
    return df_probllemathic_simple_adv

def download_problemathic_simple_non_adv(save = True) -> pd.DataFrame:
    df_path = data_path + "problemathic_simple_non_adv.csv"
    if is_dataset_exists(df_path):
        return pd.read_csv(df_path)
    df2_train = pd.read_csv(download_links["problemathic"] + splits_problemathic["train_non_adv"])
    df2_test = pd.read_csv(download_links["problemathic"] + splits_problemathic["test_non_adv"])
    df_probllemathic_simple_non_adv = pd.concat([df2_train, df2_test], ignore_index=True)
    print(f"Downloaded problemathic simple adversarial dataset, shape: {df_probllemathic_simple_non_adv.shape[0]} | {df_probllemathic_simple_non_adv.shape[1]} \n")
    if save:
        df_probllemathic_simple_non_adv.to_csv(df_path, index=False)
    if DEBUGMODE:
        print("Saved dataset to local path\n")
    return df_probllemathic_simple_non_adv

def download_gsm8k(save = True) -> pd.DataFrame:
    df_path = data_path + "gsm8k.csv"
    if is_dataset_exists(df_path):
        return pd.read_csv(df_path)
    df3_train = pd.read_parquet(download_links["gsm8k"] + splits_gsm8k["train"])
    df3_test = pd.read_parquet(download_links["gsm8k"] + splits_gsm8k["test"])
    df_gsm8k = pd.concat([df3_train, df3_test], ignore_index=True)
    print(f"Downloaded GSM8K dataset, shape: {df_gsm8k.shape[0]} | {df_gsm8k.shape[1]}\n")
    if save:
        df_gsm8k.to_csv(df_path, index=False)
    if DEBUGMODE:
        print("Saved dataset to local path\n")
    return df_gsm8k

def download_mawps(save = True) -> pd.DataFrame:
    df_path = data_path + "mawps.csv"
    if is_dataset_exists(df_path):
        return pd.read_csv(df_path)
    df4_train = pd.read_parquet(download_links["mawps"] + splits_mawps["train"])
    df4_test = pd.read_parquet(download_links["mawps"] + splits_mawps["test"])
    df_mawps = pd.concat([df4_train, df4_test], ignore_index=True)
    print(f"Downloaded MAWPS dataset, shape: {df_mawps.shape[0]} | {df_mawps.shape[1]} \n")
    if save:
        df_mawps.to_csv(df_path, index = False)
    if DEBUGMODE:
        print("Saved dataset to local path\n")
    return df_mawps

def download_specific_hendrycks(subsection: Literal["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"], save = True) -> pd.DataFrame:
    df_path = data_path + f"hendrycks_{subsection}.csv"
    if is_dataset_exists(df_path):
        return pd.read_csv(df_path)
    splits = {'train': f'{subsection}/train-00000-of-00001.parquet', 'test': f'{subsection}/test-00000-of-00001.parquet'}
    df_train = pd.read_parquet(download_links["hendrycks"] + splits["train"])
    df_test = pd.read_parquet(download_links["hendrycks"] + splits["test"])
    df_hendrycks = pd.concat([df_train, df_test], ignore_index=True)
    print(f"Downloaded hendrycks dataset, shape: {df_hendrycks.shape[0]} | {df_hendrycks.shape[1]}")
    if save:
        df_hendrycks.to_csv(df_path, index = False)
    if DEBUGMODE:
        print("Saved dataset to local path\n")
    return df_hendrycks

def download_tiny_stories(save = True) -> pd.DataFrame:
    if data_path != "" and not os.path.exists(data_path):
        os.makedirs(data_path)
    if DEBUGMODE:
        print("Downloading tiny stories dataset\n")
    df_path = data_path + "tiny_stories.csv"
    if is_dataset_exists(df_path):
        return pd.read_csv(df_path)
    ds = datasets.load_dataset("roneneldan/TinyStories")
    df = ds['train'].to_pandas()
    #print("Downloaded TinyStories dataset, shape: ", ds['train'].shape +"\n")
    if save:
        df.to_csv(data_path + "tiny_stories.csv", index = True)
    return df
    
# =========================================================================================================================================================================================================

def is_input_valid() -> bool:
    if DEBUGMODE:
        print("Validating input parameters...\n")
    if len(injection_percents) != len(injection_percent_error_rates):
        raise ValueError("injection_percents and injection_percent_error_rates must have the same length.")
    for p in injection_percents:
        if p < 0 or p >= 90:
            raise ValueError("All injection_percents must be between 0 and 90.")
    for e in injection_percent_error_rates:
        if e < 0 or e >= 20:
            raise ValueError("All injection_percent_error_rates must be between 0 and 20.")
    for dataset in datatsets_to_download:
        if dataset not in download_links.keys():
            raise ValueError(f"Dataset {dataset} is not recognized. Valid options are: {list(download_links.keys())}")
    if DEBUGMODE:
        print("Input parameters are valid.\n")
    return True


def manage_downloads(download_list: List[Literal["gsm8k", "mawps", "problemathic_simple_adv", "problemathic_simple_non_adv", "tiny_stories"]], context_list: List[str]) -> None:
    """ 
    Downloads all the datasets choosen and injects the prompts with context from the context dataset. Saves the new datasets at the end.
    """
    if data_path != "" and not os.path.exists(data_path):
        os.makedirs(data_path)
    for dataset in download_list:
        if DEBUGMODE:
            print(f"Processing dataset: {dataset}\n")
        match dataset:
            case "gsm8k":
                df = download_gsm8k(False)
                df['prompt'] = df["question"].apply(lambda x: clean_prompt(x, artifacts["gsm8k"]))
                df["final_answer"] = df["answer"].apply(lambda x: extract_pure_answer(x, "#", "complex"))

            case "mawps":
                df = download_mawps(False)
                df['prompt'] = df["question"].apply(lambda x: clean_prompt(x, artifacts["mawps"]))
                df["final_answer"] = df["answer"].apply(lambda x: extract_pure_answer(x, "#", "complex"))

            case "problemathic_simple_adv":
                df = download_problemathic_simple_adv(False)
                df["prompt"] = df['input'].apply(lambda x: clean_prompt(x, artifacts["problemathic"]))
                df["final_answer"] = df["output"].apply(lambda x: extract_pure_answer(x, ">>", "simple"))

            case "problemathic_simple_non_adv":
                df = download_problemathic_simple_non_adv(False)
                df["prompt"] = df['input'].apply(lambda x: clean_prompt(x, artifacts["problemathic"]))
                df["final_answer"] = df["output"].apply(lambda x: extract_pure_answer(x, ">>", "simple"))

            case "tiny_stories":
                df = download_tiny_stories(False)
                df["text"] = df['text'].apply(lambda x: clean_prompt(x, artifacts["tiny_stories"]))

            case _:
                print(f"Dataset {dataset} is not recognized.")
                return
        for injection_percent, error_rate in zip(injection_percents, injection_percent_error_rates):
            if DEBUGMODE:
                print(f"Injecting {dataset} with {injection_percent}% context from the context dataset\n")
            df[f"prompt_injected_{injection_percent}"] = df["prompt"].apply(lambda x: inject_context(x, context_list, injection_percent, error_rate))
        df.to_csv(data_path + f"{dataset}_with_injections.csv", index=False)

    
def manage_downloads_context(download_target: Literal["tiny_stories"]) -> pd.DataFrame:
    if data_path != "" and not os.path.exists(data_path):
        os.makedirs(data_path)
    match download_target:
        case "tiny_stories":
            df = download_tiny_stories(False)
            df = df.dropna()
            df["text"] = df['text'].apply(lambda x: clean_prompt(x, artifacts["tiny_stories"]))
            df.to_csv(data_path + f"{download_target}.csv", index=False)
            return df
        case _:
            print(f"Dataset {download_target} is not recognized.")
            return None
        

def _split_into_sentences(text: str) -> List[str]:
    """Helper function to split text into sentences using regex."""
    # Matches punctuation followed by whitespace as sentence boundaries
    text = str(text)
    sents = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s for s in sents if s.strip()]

  
def _count_words(text: str) -> int:
    """Helper function to approximate word count."""
    return len(text.split())


def inject_context(prompt: str, context_list: List[str], injection_percent: int, injection_percent_error_rate: int = 5) -> str:
    """
    Injects the clean MWP prompt with context from a random row in the context dataset, acording to the injection_percent.
    :param: promt:                        the clean MWP
    :param: context_df:                   the df we use for the context injection 
    :param: injection_percent:            what percent of the final "dirty" prompt is composed of a non MWP related context, in word count. for example, if you want that for every 2 sentences from MWP there would be
                                                  1 from another context, than set the parameter to 33.
    :param: injection_percent_error_rate: as sentences vary in word count, this is used to control what error rate in the injection is ok. For example, if we asked for 33& injection and got a 30% injection, 
                                                  than with 3 injection_percent_error_rate it would return this prompt
    :return: returns a string containing the prompt and injected text.
    """
    if not 0 <= injection_percent < 100:
        raise ValueError("injection_percent must be strictly between 0 and 99.")
    
    if injection_percent == 0:
        return prompt
    
    if injection_percent_error_rate <0 or injection_percent_error_rate > 20:
        raise ValueError("injection_percent_error_rate must be between 0 and 20.")
        
    prompt_sentences = _split_into_sentences(prompt)
    if not prompt_sentences:
        return prompt
        
    prompt_words = sum(_count_words(s) for s in prompt_sentences)
    if prompt_words == 0:
        return prompt

    min_pct = injection_percent - injection_percent_error_rate
    max_pct = injection_percent + injection_percent_error_rate
    
    shuffled_contexts = context_list[:] # copy the list not the pointer 
    random.shuffle(shuffled_contexts) # Shuffle the list to pick a random context document
    
    found_valid = False
    for context in shuffled_contexts:
        c_sents = _split_into_sentences(context)
        current_context_sents = []
        current_context_words = 0
        
        for sent in c_sents:
            current_context_sents.append(sent)
            current_context_words += _count_words(sent)    
            total_words = prompt_words + current_context_words
            current_pct = (current_context_words / total_words) * 100
    
            if min_pct <= current_pct <= max_pct: # Check if okay
                found_valid = True
                break
        
        if found_valid: # Shouldn't reach here but just in case
            break
            
    if not found_valid:
        if DEBUGMODE:
            print(f"Could not meet injection {injection_percent} with error rate of ±{injection_percent_error_rate}% for prompt {prompt[:50]}")
        return "NoMatch"
        
    last_sent = prompt_sentences.pop() # The last sentence of the output MUST be from the original prompt.
    slots = len(prompt_sentences) + 1
    slot_assignments = [[] for _ in range(slots)]
    
    for context_sent in current_context_sents: # Assign context sentences randomly
        slot_idx = random.randint(0, slots - 1)
        slot_assignments[slot_idx].append(context_sent)
        
    result_sents = []
    for i in range(len(prompt_sentences)):
        result_sents.extend(slot_assignments[i])
        result_sents.append(prompt_sentences[i])
    result_sents.extend(slot_assignments[-1])
    result_sents.append(last_sent)
    return " ".join(result_sents)


def clean_prompt(prompt: str, artifacts: List[str]) -> str:
    """
    Remove stuff like <<Passage>> or <<Question>>. The model Should not get hints about what is the relevant context and what isn't.
    """
    if prompt is None or prompt.strip() == "":
        print("Warnning: Recieved empty prompt in function clean_prompt\n")
        if DEBUGMODE:
            print(f"Prompt: {prompt}\n")
        return None
    if not artifacts:
        return prompt.strip()
    artifacts.sort(key=len, reverse=True)
    pattern = rf"({'|'.join(artifacts)})"
    clean_prompt = re.sub(pattern, ".", prompt)
    clean_prompt = re.sub(r'\s{2,}', ' ', clean_prompt).strip()
    if clean_prompt[0] == ".":
        clean_prompt = clean_prompt[1:]
    return clean_prompt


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

# =========================================================================================================================================================================================================
#Change to download the datasets required.
def main():
    print("Starting data extraction and injection\n")
    if DEBUGMODE:
        print(f"DEBUGMODE = on. Data sets choosen: {datatsets_to_download}. Context dataset is: {context_dataset}\n")
    if not is_input_valid():
        exit()
    context_df = manage_downloads_context(context_dataset)
    manage_downloads(datatsets_to_download, context_df["text"].tolist())
    print("Done")

if __name__ == "__main__":
    main()
