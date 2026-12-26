# EyeQ quality labels

`Label_EyeQ_train.filtered.csv` and `Label_EyeQ_test.filtered.csv` are the EyeQ
quality annotations (Fu et al., MICCAI 2019; https://github.com/HzFu/EyeQ),
columns `image,quality,DR_grade` with `quality` in {0=Good, 1=Usable, 2=Reject}.
The `image` names refer to EyePACS files; `scripts/preprocess_datasets.sh` filters
these against the preprocessed image pool before training.
