# TODO

- [ ] Use the validation dataset to tune hyperparameters such as learning rate, number of layers, and batch size; keep final test data reserved for evaluation only.
- [ ] Make sure the Transformer uses the same shared `src/vocab.py` vocabulary as the RNN, with no pretrained token matrix or pretrained tokenizer, so the comparison remains fair.
- [ ] Add discussion about BART-style Transformers being strong at summarization because summarization is also a restructuring problem, not just sequence modeling.
