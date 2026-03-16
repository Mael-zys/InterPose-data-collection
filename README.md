# Data collection framework for InterPose project


## Introduction
This repository is the data collection framework for [InterPose](https://github.com/Mael-zys/InterPose) project, and the code is built based on [WHAM](https://github.com/yohanshin/WHAM) and [HaMeR](https://github.com/geopavlakos/hamer).


## Installation
<!-- Please see [Installation](docs/INSTALL.md) for details. -->
This environment is tested for cuda 12.4.

```bash
git clone git@github.com:Mael-zys/Data_collection_InterPose.git --recursive
cd Data_collection_InterPose
bash scripts/install.sh
```

## Quick Demo

### Registration

To download SMPL body models (Neutral, Female, and Male), you need to register for [SMPL](https://smpl.is.tue.mpg.de/) and [SMPLify](https://smplify.is.tue.mpg.de/). The username and password for both homepages will be used while fetching the demo data.

Next, run the following script to fetch demo data. This script will download all the required dependencies including trained models and demo videos.

```bash
bash scripts/fetch_demo_data.sh # for wham model
bash scripts/fetch_demo_data_hamer.sh # for hamer model
```

Besides these files, you also need to download the MANO model. Please visit the [MANO website](https://mano.is.tue.mpg.de) and register to get access to the downloads section.  We only require the right hand model. You need to put `MANO_RIGHT.pkl` under the `_DATA/data/mano` folder.

Then also should put SMPLX model to '_DATA/data/SMPLX_NEUTRAL.npz'

### Run demo

Fitst try it with debug mode to check the installation. You can run the following command to test the code with a local video file or a url.

For a local video file, you can run:
```bash
CUDA_VISIBLE_DEVICES=0 python filter_videos.py  \
--input_video_path 'output/test.mp4' --debug 
```

For a url, you can run:
```bash
CUDA_VISIBLE_DEVICES=0 python filter_videos.py  \
--input_video_url 'https://www.youtube.com/watch?v=--GkrdYZ9Tc' --debug 
```

If met "ValueError: numpy.dtype size changed, may indicate binary incompatibility. Expected 96 from C header, got 88 from PyObject", then reinstall xtcocotools
```bash
pip uninstall xtcocotools -y
pip install --no-binary :all: xtcocotools
```

### Collect and annotate data with user query

If works, then you can run the code with a user defined query:

```bash
CUDA_VISIBLE_DEVICES=0 python filter_videos.py --query "SBPressureWashing" \
--max_query_result_num 100 --visualize --text_label --use_smooth  --remove_ori_video --filter_abnormal_data \
--download_dir 'video_datasets/online_video_data' --output_dir 'video_datasets/output_online_video'
```

### Annotate data for local folder

If you want to run it with local folders, you can run:

```bash
CUDA_VISIBLE_DEVICES=0 python filter_videos.py \
--input_video_folder 'video_datasets/online_video_data' --visualize --text_label --use_smooth --remove_ori_video --filter_abnormal_data \
--output_dir 'video_datasets/output_online_video' 
```



## Related Repos
We adapted some code from other repos in data processing, learning, evaluation, etc. Please check these useful repos:
- [WHAM](https://github.com/yohanshin/WHAM)
- [HaMeR](https://github.com/geopavlakos/hamer)
- [ViTPose](https://github.com/ViTAE-Transformer/ViTPose) 
- [DPVO](https://github.com/princeton-vl/DPVO)
- [DROID-SLAM](https://github.com/princeton-vl/DROID-SLAM)