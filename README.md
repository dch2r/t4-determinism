# t4-determinism

Recent work on deterministic LLM inference and RL training makes GPU results bitwise reproducible. All of it was built and tested on Hopper or Blackwell GPUs in BF16.

This project asks whether those techniques still work on an NVIDIA T4. The T4 is a Turing GPU (SM75) with no native BF16 support. It is also the free GPU on Colab and Kaggle, so it is what a lot of people actually use.
