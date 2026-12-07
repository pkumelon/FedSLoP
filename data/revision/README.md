# Benchmark records

[paper_summary.csv](paper_summary.csv) contains the MNIST results for FedSub-CD, FedMuon, and FedMuon-SVD† in Table II and all four CIFAR-10 results in Table VI. Accuracy is recorded as a fraction. The standard deviation is the sample standard deviation over seeds 0, 1, and 2.

| Directory | Records |
|---|---|
| [mnist_original_baselines](mnist_original_baselines/) | FedSub-CD, FedMuon, and FedMuon-SVD† under the original MNIST setting, using the fixed learning rate 0.01839685275139246 |
| [cifar10_formal_steps20_server_momentum](cifar10_formal_steps20_server_momentum/) | FedSLoP, FedAvg-M, FedSub-CD, and FedLoRA-M on CIFAR-10 with ResNet-20 |
| [cifar10_matched_steps20/tune](cifar10_matched_steps20/tune/) | CIFAR-10 validation runs and the selected learning rates |

Formal seed directories contain the configuration, per-round metrics, and a completion marker. The archived CIFAR-10 folder named FedSLoP-rank75-server contains the FedSLoP runs reported in Table VI. For MNIST, the run directory named FedMuon-SVD corresponds to FedMuon-SVD† in the paper. Its momentum ranks are (6, 1) and its model-increment ranks are (10, 5).

See the [main README](../../README.md#matched-benchmarks) for the run commands.

### Transformer benchmarks

| Task | Archived runs | Learning-rate selection (seed 42) | Final evaluation (seeds 13, 21, 87) |
|---|---|---|---|
| [SST-2](sst2/) | [Table VII rows](sst2/summary.csv), [validation](sst2/tune/), [formal](sst2/formal/) | At round 200 of 1,000, maximize internal validation accuracy over {0.0001, 0.0003, 0.001}. Break ties by lower validation NLL, then smaller learning rate. | Accuracy (%) on the official development set (872 examples). The 1,024 internal validation examples are separate from the 1,024 training examples. |
| [WikiText-103](wikitext103/) | [Table VII rows](wikitext103/summary.csv), [validation](wikitext103/tune/), [formal](wikitext103/formal/) | At round 384 of 2,048, minimize validation word-level perplexity over {0.03, 0.1, 0.3, 1, 3, 6}. Exact ties use the smaller learning rate. | Word-level perplexity on the test split (245,569 targets). Each formal run processes 134,217,728 training targets. |

All eight clients participate, with two local steps per round. SST-2 uses batch size 4 and linear learning-rate decay. WikiText-103 uses batch size 8, sequences of 512 words, and a cosine schedule with a 115-round warm-up. Tuning follows the initial portion of the full training schedule. Each of the four methods selected 0.001 on SST-2 and 3 on WikiText-103. Full settings are in the [training configuration](../../code/transformer/protocol.json).

Each validation directory contains the run configuration and its curve through the selection round. Each formal directory also contains the final held-out evaluation in *result.json*. The [SST-2](sst2/fedsub_variant_validation.csv) and [WikiText-103](wikitext103/fedsub_variant_validation.csv) paired validation records compare pure CD with FedSub's SVD-to-CD warm-up variant. Table VII reports pure CD for both tasks.
