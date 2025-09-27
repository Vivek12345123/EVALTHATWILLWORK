#!/usr/bin/env python3
"""
Enhanced SQuAD v2 evaluation script with BERTScore and Self-RAG integration.
Based on the official SQuAD v2 evaluation but enhanced with BERTScore and Self-RAG.
"""
import argparse
import collections
import json
import numpy as np
import os
import re
import string
import sys
from bert_score import score as bert_score
from transformers import AutoTokenizer, AutoModelForCausalLM
from vllm import LLM, SamplingParams
from tqdm import tqdm
from datasets import load_dataset

def normalize_answer(s):
    """Lower text and remove punctuation, articles and extra whitespace."""
    def remove_articles(text):
        regex = re.compile(r'\b(a|an|the)\b', re.UNICODE)
        return re.sub(regex, ' ', text)
    def white_space_fix(text):
        return ' '.join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def get_tokens(s):
    if not s: return []
    return normalize_answer(s).split()

def compute_exact(a_gold, a_pred):
    return int(normalize_answer(a_gold) == normalize_answer(a_pred))

def compute_f1(a_gold, a_pred):
    gold_toks = get_tokens(a_gold)
    pred_toks = get_tokens(a_pred)
    common = collections.Counter(gold_toks) & collections.Counter(pred_toks)
    num_same = sum(common.values())
    if len(gold_toks) == 0 or len(pred_toks) == 0:
        # If either is no-answer, then F1 is 1 if they agree, 0 otherwise
        return int(gold_toks == pred_toks)
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(pred_toks)
    recall = 1.0 * num_same / len(gold_toks)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1

def make_qid_to_has_ans(dataset):
    qid_to_has_ans = {}
    for article in dataset:
        for p in article['paragraphs']:
            for qa in p['qas']:
                qid_to_has_ans[qa['id']] = bool(qa['answers'])
    return qid_to_has_ans

def get_raw_scores(dataset, preds):
    exact_scores = {}
    f1_scores = {}
    for article in dataset:
        for p in article['paragraphs']:
            for qa in p['qas']:
                qid = qa['id']
                gold_answers = [a['text'] for a in qa['answers']
                                if normalize_answer(a['text'])]
                if not gold_answers:
                    # For unanswerable questions, only correct answer is empty string
                    gold_answers = ['']
                if qid not in preds:
                    print('Missing prediction for %s' % qid)
                    continue
                a_pred = preds[qid]
                # Take max over all gold answers
                exact_scores[qid] = max(compute_exact(a, a_pred) for a in gold_answers)
                f1_scores[qid] = max(compute_f1(a, a_pred) for a in gold_answers)
    return exact_scores, f1_scores

def compute_bertscore(predictions, gold_answers, model_type="roberta-large"):
    """Compute BERTScore for predictions and gold answers."""
    print(f"Computing BERTScore using {model_type}...")
    # Prepare lists for BERTScore
    pred_texts = []
    gold_texts = []
    for qid in predictions:
        if qid in gold_answers:
            pred_texts.append(predictions[qid])
            gold_texts.append(gold_answers[qid])
    if not pred_texts:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    # Compute BERTScore
    P, R, F1 = bert_score(
        pred_texts,
        gold_texts,
        model_type=model_type,
        lang="en",
        verbose=False,
        rescale_with_baseline=False
    )
    return {
        "precision": float(P.mean()),
        "recall": float(R.mean()),
        "f1": float(F1.mean())
    }

def load_squad_v2_dataset(sample_size=None):
    """Load SQuAD v2 dataset from HuggingFace with optional sample size limit."""
    print("Loading SQuAD v2 dataset from HuggingFace...")
    # Login using e.g. `huggingface-cli login` to access this dataset
    ds = load_dataset("rajpurkar/squad_v2")
    validation_data = ds['validation']
    
    # Convert to the expected format
    dataset = {'data': []}
    current_title = None
    current_article = None
    
    for i, example in enumerate(validation_data):
        if sample_size is not None and i >= sample_size:
            break
            
        title = example['title']
        if title != current_title:
            if current_article is not None:
                dataset['data'].append(current_article)
            current_article = {
                'title': title,
                'paragraphs': []
            }
            current_title = title
        
        # Find existing paragraph or create new one
        context = example['context']
        paragraph = None
        for p in current_article['paragraphs']:
            if p['context'] == context:
                paragraph = p
                break
        
        if paragraph is None:
            paragraph = {
                'context': context,
                'qas': []
            }
            current_article['paragraphs'].append(paragraph)
        
        # Add question-answer pair
        qa = {
            'id': example['id'],
            'question': example['question'],
            'answers': example['answers'],
            'is_impossible': len(example['answers']['text']) == 0
        }
        paragraph['qas'].append(qa)
    
    # Add the last article
    if current_article is not None:
        dataset['data'].append(current_article)
    
    print(f"Loaded dataset with {len(dataset['data'])} articles")
    if sample_size is not None:
        print(f"Limited to {sample_size} examples")
    
    return dataset['data']

def evaluate_squad_v2_enhanced(data_file_or_dataset, pred_file, out_file=None):
    """Enhanced SQuAD v2 evaluation with BERTScore."""
    # Load dataset and predictions
    if isinstance(data_file_or_dataset, str):
        with open(data_file_or_dataset) as f:
            dataset_json = json.load(f)
            dataset = dataset_json['data']
    else:
        dataset = data_file_or_dataset
        
    with open(pred_file) as f:
        preds = json.load(f)
    # Get question IDs and their answerability
    qid_to_has_ans = make_qid_to_has_ans(dataset)
    has_ans_qids = [k for k, v in qid_to_has_ans.items() if v]
    no_ans_qids = [k for k, v in qid_to_has_ans.items() if not v]
    # Compute raw scores
    exact_raw, f1_raw = get_raw_scores(dataset, preds)
    # Prepare gold answers for BERTScore (use first answer for each question)
    gold_answers = {}
    for article in dataset:
        for p in article['paragraphs']:
            for qa in p['qas']:
                qid = qa['id']
                if qa['answers']:
                    gold_answers[qid] = qa['answers'][0]['text']
                else:
                    gold_answers[qid] = ""
    # Compute BERTScore
    bertscore_results = compute_bertscore(preds, gold_answers)
    # Create evaluation results
    total = len(exact_raw)
    results = {
        'exact_match': 100.0 * sum(exact_raw.values()) / total,
        'f1': 100.0 * sum(f1_raw.values()) / total,
        'total': total,
        'bertscore_precision': bertscore_results['precision'],
        'bertscore_recall': bertscore_results['recall'],
        'bertscore_f1': bertscore_results['f1'],
        'bertscore_model': 'roberta-large'
    }
    # Add breakdown by answerability
    if has_ans_qids:
        has_ans_exact = 100.0 * sum(exact_raw[k] for k in has_ans_qids) / len(has_ans_qids)
        has_ans_f1 = 100.0 * sum(f1_raw[k] for k in has_ans_qids) / len(has_ans_qids)
        results['has_ans_exact'] = has_ans_exact
        results['has_ans_f1'] = has_ans_f1
        results['has_ans_total'] = len(has_ans_qids)
    if no_ans_qids:
        no_ans_exact = 100.0 * sum(exact_raw[k] for k in no_ans_qids) / len(no_ans_qids)
        no_ans_f1 = 100.0 * sum(f1_raw[k] for k in no_ans_qids) / len(no_ans_qids)
        results['no_ans_exact'] = no_ans_exact
        results['no_ans_f1'] = no_ans_f1
        results['no_ans_total'] = len(no_ans_qids)
    # Print results
    print("\n" + "="*60)
    print("SQUAD V2 ENHANCED EVALUATION RESULTS")
    print("="*60)
    print(f"Total questions: {results['total']}")
    print(f"Exact Match: {results['exact_match']:.4f}")
    print(f"F1 Score: {results['f1']:.4f}")
    print(f"BERTScore Precision: {results['bertscore_precision']:.4f}")
    print(f"BERTScore Recall: {results['bertscore_recall']:.4f}")
    print(f"BERTScore F1: {results['bertscore_f1']:.4f}")
    if 'has_ans_exact' in results:
        print(f"\nAnswerable Questions ({results['has_ans_total']}):")
        print(f"  Exact Match: {results['has_ans_exact']:.4f}")
        print(f"  F1 Score: {results['has_ans_f1']:.4f}")
    if 'no_ans_exact' in results:
        print(f"\nUnanswerable Questions ({results['no_ans_total']}):")
        print(f"  Exact Match: {results['no_ans_exact']:.4f}")
        print(f"  F1 Score: {results['no_ans_f1']:.4f}")
    print("="*60)
    # Save results if output file specified
    if out_file:
        with open(out_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {out_file}")
    return results

# ==================== SELF-RAG INTEGRATION ====================

class SelfRAGModel:
    """Wrapper class for Self-RAG model."""
    
    def __init__(self, model_path="selfrag/selfrag_llama2_7b", download_dir="/gscratch/h2lab/akari/model_cache", max_tokens=100):
        print("Loading Self-RAG model...")
        self.model = LLM(model_path, download_dir=download_dir, dtype="half")
        self.sampling_params = SamplingParams(
            temperature=0.0, 
            top_p=1.0, 
            max_tokens=max_tokens, 
            skip_special_tokens=False
        )
    
    def format_prompt(self, question, context=None):
        """Format prompt for Self-RAG model."""
        prompt = "### Instruction:\n{0}\n\n### Response:\n".format(question)
        if context is not None:
            prompt += "[Retrieval]<paragraph>{0}</paragraph>".format(context)
        return prompt
    
    def extract_answer(self, raw_output):
        """Extract the actual answer from Self-RAG output."""
        # Self-RAG outputs contain special tokens like [Relevant], [Fully supported], [Utility:X]
        # We need to extract the actual answer text
        text = raw_output
        
        # Remove special tokens
        patterns_to_remove = [
            r'\[Retrieval\]',
            r'\[No Retrieval\]',
            r'\[Relevant\]',
            r'\[Irrelevant\]',
            r'\[Fully supported\]',
            r'\[Partially supported\]',
            r'\[No support / Contradictory\]',
            r'\[Utility:\d+\]',
            r'<paragraph>.*?</paragraph>',
            r'</s>'
        ]
        
        for pattern in patterns_to_remove:
            text = re.sub(pattern, '', text, flags=re.DOTALL)
        
        # Clean up whitespace
        text = ' '.join(text.split())
        return text.strip()
    
    def needs_retrieval(self, initial_output):
        """Check if the model indicates it needs retrieval."""
        return "[Retrieval]" in initial_output
    
    def generate_batch(self, prompts):
        """Generate predictions for a batch of prompts."""
        preds = self.model.generate(prompts, self.sampling_params)
        return [pred.outputs[0].text for pred in preds]

def run_selfrag_on_squad(data_file_or_dataset, output_file=None, batch_size=8, sample_size=None, max_tokens=100):
    """Run Self-RAG model on SQuAD v2 dataset and generate predictions."""
    
    print("="*60)
    print("RUNNING SELF-RAG ON SQUAD V2")
    print("="*60)
    
    # Load the dataset
    if isinstance(data_file_or_dataset, str):
        with open(data_file_or_dataset) as f:
            dataset_json = json.load(f)
            dataset = dataset_json['data']
    else:
        dataset = data_file_or_dataset
    
    # Initialize Self-RAG model
    selfrag = SelfRAGModel(max_tokens=max_tokens)
    
    # Prepare questions and contexts
    questions_data = []
    sample_count = 0
    for article in dataset:
        for p in article['paragraphs']:
            context = p['context']
            for qa in p['qas']:
                if sample_size is not None and sample_count >= sample_size:
                    break
                questions_data.append({
                    'id': qa['id'],
                    'question': qa['question'],
                    'context': context,
                    'is_impossible': qa.get('is_impossible', False)
                })
                sample_count += 1
            if sample_size is not None and sample_count >= sample_size:
                break
        if sample_size is not None and sample_count >= sample_size:
            break
    
    print(f"Total questions to process: {len(questions_data)}")
    if sample_size is not None:
        print(f"Limited to {sample_size} examples")
    
    predictions = {}
    
    # Process in batches for efficiency
    for i in tqdm(range(0, len(questions_data), batch_size), desc="Processing batches"):
        batch = questions_data[i:i+batch_size]
        
        # First pass: Try without context
        initial_prompts = [selfrag.format_prompt(q['question']) for q in batch]
        initial_outputs = selfrag.generate_batch(initial_prompts)
        
        # Second pass: For questions needing retrieval, use context
        final_prompts = []
        needs_context_idx = []
        
        for idx, (q, output) in enumerate(zip(batch, initial_outputs)):
            if selfrag.needs_retrieval(output):
                # Use the context paragraph for retrieval
                final_prompts.append(selfrag.format_prompt(q['question'], q['context']))
                needs_context_idx.append(idx)
            else:
                # Use initial output
                predictions[q['id']] = selfrag.extract_answer(output)
        
        # Generate with context for questions that need it
        if final_prompts:
            final_outputs = selfrag.generate_batch(final_prompts)
            for idx, output in zip(needs_context_idx, final_outputs):
                q = batch[idx]
                answer = selfrag.extract_answer(output)
                # For unanswerable questions, check if model indicates no answer
                if q['is_impossible'] and ('cannot' in answer.lower() or 
                                          'not mentioned' in answer.lower() or 
                                          'no information' in answer.lower()):
                    predictions[q['id']] = ""
                else:
                    predictions[q['id']] = answer
    
    # Save predictions
    if output_file:
        with open(output_file, 'w') as f:
            json.dump(predictions, f, indent=2)
        print(f"Self-RAG predictions saved to {output_file}")
    
    return predictions

def main():
    parser = argparse.ArgumentParser('Enhanced SQuAD v2 evaluation with BERTScore and Self-RAG.')
    parser.add_argument('data_file', nargs='?', help='Input data JSON file (optional if using HuggingFace dataset).')
    parser.add_argument('--pred-file', help='Model predictions JSON file (if not using Self-RAG).')
    parser.add_argument('--use-selfrag', action='store_true', help='Run Self-RAG model on the dataset.')
    parser.add_argument('--use-hf-dataset', action='store_true', help='Load SQuAD v2 from HuggingFace datasets.')
    parser.add_argument('--sample-size', type=int, help='Limit the number of examples to process.')
    parser.add_argument('--max-tokens', type=int, default=100, help='Maximum tokens for Self-RAG generation.')
    parser.add_argument('--selfrag-output', default='selfrag_predictions.json', 
                       help='Output file for Self-RAG predictions.')
    parser.add_argument('--batch-size', type=int, default=8, 
                       help='Batch size for Self-RAG inference.')
    parser.add_argument('--out-file', '-o', help='Output file for evaluation results.')
    args = parser.parse_args()
    
    # Determine data source
    if args.use_hf_dataset:
        dataset = load_squad_v2_dataset(args.sample_size)
        data_source = dataset
    elif args.data_file:
        data_source = args.data_file
    else:
        print("Error: Either --use-hf-dataset or a data_file must be specified.")
        sys.exit(1)
    
    if args.use_selfrag:
        # Run Self-RAG and generate predictions
        print("Running Self-RAG model...")
        predictions = run_selfrag_on_squad(
            data_source, 
            args.selfrag_output,
            args.batch_size,
            args.sample_size,
            args.max_tokens
        )
        # Evaluate the Self-RAG predictions
        results = evaluate_squad_v2_enhanced(
            data_source, 
            args.selfrag_output, 
            args.out_file
        )
        print("\n" + "="*60)
        print("SELF-RAG EVALUATION COMPLETE")
        print("="*60)
    else:
        # Use provided predictions file
        if not args.pred_file:
            print("Error: Either --use-selfrag or --pred-file must be specified.")
            sys.exit(1)
        results = evaluate_squad_v2_enhanced(data_source, args.pred_file, args.out_file)

if __name__ == '__main__':
    main()
