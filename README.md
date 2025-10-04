

## 🔧 Setting up the Environment

Install the required packages and download the checkpoints via:

```bash
bash download_models.sh

bash setup-env.sh

```

If the download is successful, the checkpoints should appear as follows:

```
./checkpoints/
|-- latentsync_unet.pt
|-- whisper
|   `-- tiny.pt
```



## Solve Flah Attention issue 

# Set environment variables to limit parallel compilation
export MAX_JOBS=4
pip install flash-attn==2.8.2 --no-build-isolation



## 🚀 Inference

 VRAM for inference:

- **10 GB** 




## RUN
python main.py 


<!--  -->
in create folder data/ref_videos 
and download this refvideos on it 

gdown --folder https://drive.google.com/drive/folders/16LeMCskKH8UOZnKtQjA7HShdcMqwiZ_o 







