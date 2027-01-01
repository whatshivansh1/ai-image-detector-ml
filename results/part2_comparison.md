# Part 1 vs. Part 2 Model Comparison

| Model                                  |   Seen Clean AUC |   Seen Deg AUC |   Unseen Clean AUC |   Unseen Deg AUC |   Deg Midjourney |   Deg Flux |   Overall Deg AUC |   Overall Deg Acc |
|----------------------------------------|------------------|----------------|--------------------|------------------|------------------|------------|-------------------|-------------------|
| Prev GitHub MobileNetV3-Large (Part 1) |            0.414 |          0.414 |              0.654 |            0.741 |            0.588 |      0.894 |             0.507 |             0.5   |
| In-Domain MobileNetV3-Small (Part 1)   |            0.935 |          0.923 |              0.817 |            0.748 |            0.847 |      0.65  |             0.873 |             0.814 |
| Idea 1: MobileNetV3-Small + Heavy Aug  |            0.929 |          0.939 |              0.827 |            0.795 |            0.861 |      0.729 |             0.898 |             0.831 |
| Idea 3A: Frequency-Only (2D FFT)       |            0.736 |          0.743 |              0.682 |            0.654 |            0.681 |      0.627 |             0.718 |             0.652 |
| Idea 2B: Frozen DINOv2 ViT-B/14        |            0.912 |          0.892 |              0.684 |            0.642 |            0.777 |      0.507 |             0.82  |             0.746 |
| Idea 3B: Fused CLIP + DINOv2 + FFT     |            0.988 |          0.962 |              0.927 |            0.863 |            0.937 |      0.789 |             0.934 |             0.859 |
| Idea 2A: Frozen CLIP ViT-B-16 (Best)   |            0.986 |          0.948 |              0.965 |            0.913 |            0.951 |      0.874 |             0.938 |             0.865 |
