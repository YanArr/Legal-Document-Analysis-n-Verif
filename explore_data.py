from datasets import load_dataset
import sys
import os

def explore_local_cuad_data():
    """
    Loads and inspects the CUAD dataset from a local 'data/train.json' file,
    correctly parsing the SQuAD/CUAD format.
    """
    
    local_data_path = os.path.join("data", "train.json")
    print(f"Attempting to load dataset from local file: {local_data_path}")
    
    if not os.path.exists(local_data_path):
        print(f"\n[ERROR] File not found at {local_data_path}")
        sys.exit(1)
        
    try:
        # --- THE FIX (PART 1) ---
        # We add field='data' to tell it to look INSIDE the 'data' key
        dataset = load_dataset('json', 
                               data_files=local_data_path, 
                               field='data')
        
        print("\n--- Local Load Successful! ---")
        
        print("\n--- Dataset Info ---")
        print(dataset)
        
        train_data = dataset['train']
        
        # --- THIS WILL NOW BE 510 ---
        print(f"\nTotal number of contracts in train split: {len(train_data)}")
        
        print("\n--- Example: First Contract ---")
        example_contract = train_data[0]
        
        # --- THE FIX (PART 2) ---
        # The data is nested, so we access it correctly
        
        print(f"\nContract Title: {example_contract['title']}")
        
        # The full text is in paragraphs[0]['context']
        print("\nContract Context (first 500 chars):")
        contract_context = example_contract['paragraphs'][0]['context']
        print(contract_context[:500] + "...")
        
        # The Q&A pairs are in paragraphs[0]['qas']
        qas = example_contract['paragraphs'][0]['qas']
        print(f"\nTotal Q&A pairs for this contract: {len(qas)}")

        print("\nExample Question 1:")
        print(qas[0]['question'])

        print("\nExample Answer 1:")
        example_answers = qas[0]['answers']
        
        if 'text' not in example_answers or len(example_answers['text']) == 0:
            print("No answers found for this example.")
        else:
            print(f"  Answer Text: {example_answers['text'][0]}")
        
    except Exception as e:
        print(f"\nAn error occurred: {e}")

if __name__ == "__main__":
    explore_local_cuad_data()