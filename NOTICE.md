# Attribution

ER-Train implements the methods described in [GoLore](https://proceedings.mlr.press/v267/he25i.html) and [MeCeFO](https://arxiv.org/abs/2510.16415). The default GoLore variants follow the update conventions of the [authors' reference implementation](https://github.com/pkumelon/Golore/tree/7ee5a8a461f8bc5bfaccf46c54513a783b09bc6b/peft_pretraining). The [MeCeFO reference repository](https://github.com/pkumelon/MeCeFO) provides the original research code.

This distribution contains the framework adapters, optimizer implementations, training launchers and recovery mechanisms. PyTorch, Transformers, DeepSpeed and Megatron Core are installed separately and retain their respective licenses.

The DeepSpeed comparison strategies are independent implementations of selected ideas from [Oobleck](https://github.com/SymbioticLab/Oobleck) and [Bamboo](https://github.com/uclasystem/bamboo). They use this library's training supervisor, optimizer state transfer and DeepSpeed scheduler. The upstream projects are maintained separately.

## Acknowledgments

The development of ER-Train was supported in part by the National Natural Science Foundation of China (Grant No. 124B2017).
