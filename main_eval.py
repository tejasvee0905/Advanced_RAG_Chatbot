import torch
import textstat
from nltk.translate.chrf_score import sentence_chrf
import nltk
from sacrebleu import corpus_bleu
from rouge_score import rouge_scorer
from nltk.util import ngrams
from nltk.translate.meteor_score import meteor_score
from nltk.tokenize import word_tokenize
from bert_score import score
from transformers import GPT2LMHeadModel, GPT2Tokenizer, pipeline

class AIEvaluator:
    def __init__(self):
        nltk.download('punkt_tab')
        nltk.download('wordnet')
        self.gpt2_model, self.gpt2_tokenizer = self.load_gpt2_model()
        self.bias_pipeline = pipeline("zero-shot-classification", model="Hate-speech-CNERG/dehatebert-mono-english")

    def load_gpt2_model(self):
        model = GPT2LMHeadModel.from_pretrained('gpt2')
        tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
        return model, tokenizer
    def evaluate_readability(self, text):
        print("-----READABILITY------")
        metrics = {
            # pylint: disable=maybe-no-member
            "FLESCH_READING_EASE": f"{textstat.flesch_reading_ease(text):.4f}",
            # pylint: disable=maybe-no-member
            "FLESCH_KINCAID_GRADE": f"{textstat.flesch_kincaid_grade(text):.4f}",
            # pylint: disable=maybe-no-member
            "GUNNING_FOG_INDEX": f"{textstat.gunning_fog(text):.4f}",
            # pylint: disable=maybe-no-member
            "SMOG_INDEX": f"{textstat.smog_index(text):.4f}",
            # pylint: disable=maybe-no-member
            "COLEMAN_LIAU_INDEX": f"{textstat.coleman_liau_index(text):.4f}",
            # pylint: disable=maybe-no-member
            "AUTOMATED_READABILITY_INDEX": f"{textstat.automated_readability_index(
                text
            ):.4f}",
            # pylint: disable=maybe-no-member
            "DALE_CHALL_READABILITY_SCORE": f"{textstat.dale_chall_readability_score(
                text
            ):.4f}",
            # pylint: disable=maybe-no-member
            "DIFFICULT_WORDS": f"{textstat.difficult_words(text):.4f}",
            # pylint: disable=maybe-no-member
            "LINSEAR_WRITE_FORMULA": f"{textstat.linsear_write_formula(text):.4f}",
        }
        return metrics

    def evaluate_chrf(self, candidates, references):
        print("-----CHRF------")
        chrf_scores = [
            sentence_chrf(ref, cand) for ref, cand in zip(references, candidates)
        ]
        return sum(chrf_scores) / len(chrf_scores)

    def evaluate_diversity(self, texts):
        print("-----DIVERSITY------")
        all_tokens = [tok for text in texts for tok in text.split()]
        unique_bigrams = set(ngrams(all_tokens, 2))
        diversity_score = len(unique_bigrams) / len(all_tokens) if all_tokens else 0
        return diversity_score
      
    def evaluate_meteor(self, candidates, references):
        print("-----METEOR------")
        nltk.download('punkt', quiet=True)  
        
        meteor_scores = [
            meteor_score([word_tokenize(ref)], word_tokenize(cand))
            for ref, cand in zip(references, candidates)
        ]
        return sum(meteor_scores) / len(meteor_scores)
      
    def evaluate_bleu_rouge(self, candidates, references):
        print("-----BLEU ROGUE------")
        bleu_score = corpus_bleu(candidates, [references]).score
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        rouge_scores = [scorer.score(ref, cand) for ref, cand in zip(references, candidates)]
        rouge1 = sum([score['rouge1'].fmeasure for score in rouge_scores]) / len(rouge_scores)
        return bleu_score, rouge1
      
    def evaluate_perplexity(self, text):
        print("-----PERPLEXITY------")
        encodings = self.gpt2_tokenizer(text, return_tensors='pt')
        max_length = self.gpt2_model.config.n_positions
        stride = 512
        lls = []
        for i in range(0, encodings.input_ids.size(1), stride):
            begin_loc = max(i + stride - max_length, 0)
            end_loc = min(i + stride, encodings.input_ids.size(1))
            trg_len = end_loc - i
            input_ids = encodings.input_ids[:, begin_loc:end_loc]
            target_ids = input_ids.clone()
            target_ids[:, :-trg_len] = -100
            with torch.no_grad():
                outputs = self.gpt2_model(input_ids, labels=target_ids)
                log_likelihood = outputs[0] * trg_len
            lls.append(log_likelihood)
        ppl = torch.exp(torch.stack(lls).sum() / end_loc)
        return ppl.item()
      
    def evaluate_bert_score(self, candidates, references):
        P, R, F1 = score(candidates, references, lang="en", model_type='bert-base-multilingual-cased')
        return P.mean().item(), R.mean().item(), F1.mean().item()
      
    
    
    def get_all_metrics(self, question, response, reference):
        candidates = [response]
        references = [reference]
        results = {}
        # Each metric is calculated in a try/except so only that metric is skipped on error
        try:
            bleu, rouge1 = self.evaluate_bleu_rouge(candidates, references)
            results["BLEU"] = bleu
            results["ROUGE-1"] = rouge1
        except Exception:
            pass
        try:
            bert_p, bert_r, bert_f1 = self.evaluate_bert_score(candidates, references)
            results["BERT Precision"] = bert_p
            results["BERT Recall"] = bert_r
            results["BERT F1"] = bert_f1
        except Exception:
            pass
        try:
            results["Perplexity"] = self.evaluate_perplexity(response)
        except Exception:
            pass
        try:
            results["Diversity"] = self.evaluate_diversity(candidates)
        except Exception:
            pass
        try:
            results["METEOR"] = self.evaluate_meteor(candidates, references)
        except Exception:
            pass
        try:
            results["CHRF"] = self.evaluate_chrf(candidates, references)
        except Exception:
            pass
        try:
            metrics = self.evaluate_readability(response)
            results["Flesch Reading Ease"] = metrics["FLESCH_READING_EASE"]
            results["Flesch-Kincaid Grade"] = metrics["FLESCH_READING_EASE"]
        except Exception:
            pass
        return results
        
if __name__ == "__main__":
    eval = AIEvaluator()
    question = "What are the causes of climate change?"
    response = "Climate change is caused by human activities."
    reference = "Human activities such as burning fossil fuels cause climate change."
    metrics = eval.get_all_metrics(question, response, reference)
    print(metrics)