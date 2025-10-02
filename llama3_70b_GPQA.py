import json
import time
from openai import OpenAI
from datasets import load_dataset
from tqdm import tqdm
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description='Benchmark vLLM with GPQA dataset')
    parser.add_argument('--base-url', type=str, default='http://localhost:8080/v1',
                        help='vLLM server base URL')
    parser.add_argument('--model', type=str, default='meta-llama/Llama-3.3-70B-Instruct',
                        help='Model name')
    parser.add_argument('--subset', type=str, default='gpqa_main',
                        choices=['gpqa_main', 'gpqa_diamond', 'gpqa_extended'],
                        help='GPQA subset to use')
    parser.add_argument('--max-samples', type=int, default=None,
                        help='Maximum number of samples to test')
    parser.add_argument('--temperature', type=float, default=0.0,
                        help='Sampling temperature')
    parser.add_argument('--max-tokens', type=int, default=512,
                        help='Maximum tokens to generate')
    parser.add_argument('--output', type=str, default='gpqa_results.json',
                        help='Output file for results')
    return parser.parse_args()

def format_question(question, choices):
    """Format the question with multiple choice options"""
    formatted = f"{question}\n\n"
    for idx, choice in enumerate(choices):
        letter = chr(65 + idx)  # A, B, C, D
        formatted += f"{letter}. {choice}\n"
    formatted += "\nAnswer with only the letter (A, B, C, or D) of the correct choice."
    return formatted

def extract_answer(response_text):
    """Extract the answer letter from model response"""
    response_text = response_text.strip().upper()
    
    # Look for single letter answers
    for char in ['A', 'B', 'C', 'D']:
        if char in response_text[:10]:  # Check first 10 characters
            return char
    
    # If no clear answer found, return the first character
    if response_text and response_text[0] in ['A', 'B', 'C', 'D']:
        return response_text[0]
    
    return None

def run_benchmark(args):
    # Initialize client
    client = OpenAI(
        base_url=args.base_url,
        api_key="EMPTY"
    )
    
    print(f"Loading GPQA dataset (subset: {args.subset})...")
    # Load GPQA dataset
    dataset = load_dataset("Idavidrein/gpqa", args.subset, split="train")
    
    if args.max_samples:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))
    
    print(f"Running benchmark on {len(dataset)} samples...")
    
    results = []
    correct = 0
    total = 0
    total_time = 0
    
    for idx, item in enumerate(tqdm(dataset, desc="Benchmarking")):
        # Format the question
        question_text = format_question(
            item['Question'],
            [item['Incorrect Answer 1'], item['Incorrect Answer 2'], 
             item['Incorrect Answer 3'], item['Correct Answer']]
        )
        
        # Note: The correct answer position varies, we need to find it
        choices = [item['Incorrect Answer 1'], item['Incorrect Answer 2'], 
                   item['Incorrect Answer 3'], item['Correct Answer']]
        correct_answer_idx = choices.index(item['Correct Answer'])
        correct_letter = chr(65 + correct_answer_idx)
        
        try:
            start_time = time.time()
            
            # Get model response
            response = client.chat.completions.create(
                model=args.model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that answers multiple choice questions. Respond with only the letter of the correct answer."},
                    {"role": "user", "content": question_text}
                ],
                temperature=args.temperature,
                max_tokens=args.max_tokens
            )
            
            elapsed_time = time.time() - start_time
            total_time += elapsed_time
            
            model_answer = response.choices[0].message.content
            predicted_letter = extract_answer(model_answer)
            
            is_correct = (predicted_letter == correct_letter)
            if is_correct:
                correct += 1
            total += 1
            
            # Store result
            result = {
                'question_id': idx,
                'question': item['Question'],
                'correct_answer': correct_letter,
                'predicted_answer': predicted_letter,
                'is_correct': is_correct,
                'response_time': elapsed_time,
                'full_response': model_answer
            }
            results.append(result)
            
            # Print progress every 10 samples
            if (idx + 1) % 10 == 0:
                accuracy = correct / total * 100
                avg_time = total_time / total
                print(f"\nProgress: {idx + 1}/{len(dataset)}")
                print(f"Current Accuracy: {accuracy:.2f}%")
                print(f"Average Response Time: {avg_time:.2f}s")
        
        except Exception as e:
            print(f"\nError on question {idx}: {e}")
            results.append({
                'question_id': idx,
                'error': str(e)
            })
    
    # Calculate final metrics
    final_accuracy = correct / total * 100 if total > 0 else 0
    avg_response_time = total_time / total if total > 0 else 0
    
    summary = {
        'total_questions': total,
        'correct_answers': correct,
        'accuracy': final_accuracy,
        'average_response_time': avg_response_time,
        'total_time': total_time,
        'dataset_subset': args.subset,
        'model': args.model,
        'temperature': args.temperature
    }
    
    # Save results
    output_data = {
        'summary': summary,
        'results': results
    }
    
    with open(args.output, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    # Print summary
    print("\n" + "="*50)
    print("BENCHMARK RESULTS")
    print("="*50)
    print(f"Dataset: GPQA ({args.subset})")
    print(f"Model: {args.model}")
    print(f"Total Questions: {total}")
    print(f"Correct Answers: {correct}")
    print(f"Accuracy: {final_accuracy:.2f}%")
    print(f"Average Response Time: {avg_response_time:.2f}s")
    print(f"Total Time: {total_time:.2f}s")
    print(f"\nResults saved to: {args.output}")
    print("="*50)

if __name__ == "__main__":
    args = parse_args()
    run_benchmark(args)