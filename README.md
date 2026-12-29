# sentiment-analysis

Tiny sentiment classifier: TF-IDF features and logistic regression.

The training sentences are a hand-written toy set, enough to show the method only.

## How it works

TF-IDF word and word-pair features with logistic regression. Pass your own sentences as arguments.

## Run

```bash
pip install -r requirements.txt
python main.py
python -m unittest
```

## Example output

```
positive (0.58)  wonderful quality, I love it
negative (0.43)  awful and boring
```

## Limitations

Trained on only 20 hand-written sentences. Confidence is low and unfamiliar words are ignored.
