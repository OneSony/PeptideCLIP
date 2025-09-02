model_name="0829_combine_temperature"
compare_data="/data/private/ly/PeptideCLIP/dataset/compare/bcma_all.lmdb"

CUDA_VISIBLE_DEVICES="7" python /data/private/ly/PeptideCLIP/unimol/inference.py \
    --model_path /data/private/ly/CLIP/0813_combine_sort/savedir/checkpoint50.pt \
    --data_path  /data/private/ly/PeptideCLIP/dataset/sort/train_sort.lmdb \
    --dict_path /data/private/ly/new_clip_bidirect/combine/dict_pkt.txt \
    --save_results /data/private/ly/CLIP_results/0813_combine_sort/50/sort/
    #--create_umap \
    #--umap_save_path /data/private/ly/CLIP_results/$model_name/300/$(basename $compare_data .lmdb).jpg

    #--save_results /data/private/ly/CLIP_results/$model_name/50/positive_valid_100/