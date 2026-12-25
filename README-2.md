# LLM Sentiment Benchmark

Which pretrained model is best at telling whether a movie review is positive or negative? I tested 5 Hugging Face models on the same 500 IMDB reviews to find out.

Final project for CNET-144: Introduction to Generative AI (Ohlone College, Fall 2026).

## Results

| Model | Trained on | Accuracy |
|---|---|---|
| `siebert/sentiment-roberta-large-english` | Many review datasets | **94.4%** |
| `textattack/bert-base-uncased-imdb` | IMDB reviews | 91.6% |
| `distilbert-base-uncased-finetuned-sst-2-english` | Movie review sentences | 89.0% |
| `nlptown/bert-base-multilingual-uncased-sentiment` | Product reviews (1 to 5 stars) | 85.6% |
| `cardiffnlp/twitter-roberta-base-sentiment-latest` | Tweets | 78.4% |

*500 randomly sampled reviews from the IMDB test set (seed 42).*

## What I learned

- **Bigger was more accurate, but slower.** RoBERTa-large scored the highest but took about 37 seconds, compared to about 7 seconds for DistilBERT.
- **Training data matters.** The IMDB-trained model did well on IMDB reviews. The Twitter model scored the lowest because tweets are short, while movie reviews are long and often mixed.
- **Every model labels things differently.** Some return "POSITIVE," some return "LABEL_1," and one returns star ratings. I wrote code to convert all of them into the same positive or negative answer.
- **Shuffle before sampling.** The IMDB test set is sorted by label, so taking the first 500 rows would only give negative reviews.

## How to run it

Open `llm_sentiment_benchmark.ipynb` in Google Colab, switch to a GPU runtime, and run all cells.

**Tools:** Python, Hugging Face Transformers, PyTorch, Datasets, Google Colab

*The notebook started from a course template. My work is in the "Open Ended Question" section: choosing and comparing the models, handling the different label formats, and the reflection.*
