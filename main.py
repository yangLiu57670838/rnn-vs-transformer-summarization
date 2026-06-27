from datasets import load_dataset

# TODO: why choose this summary dataset
# 10% around 28,000 articles, balanced choice for traning purposes
small_train = load_dataset(
    "cnn_dailymail",
    "3.0.0",
    split="train[:1%]" # TODO: 1% for debug locall, 10% for final result
)

