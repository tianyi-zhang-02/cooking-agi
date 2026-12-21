# 多模态与具身

**中文** · [English](multimodal.en.md)

**周六晚上，你问相册助手：“末班车几点开？”** 它找到了周末时刻表，也答对了 22:40。可它会不会只是每次都念最下面一行？

[拿这张时刻表试一试](../03-multimodal-learning/vit.md#timetable-case)。前三步从一个像素读到一个时间，后三步再看怎么训练和验收。也可以挑一篇直接读：

1. [ViT：图片怎么变成一串向量？](../03-multimodal-learning/vit.md#timetable-patches) 一张 224 × 224 的图切成 196 块。拿末班时间里的一个像素，算算它进了哪一块。
2. [CLIP：怎么在相册里找到时刻表？](../03-multimodal-learning/clip.md#timetable-match) 用一句话给时刻表和线路图打分。再放进一张工作日时刻表，看看为什么图片没变，分数占比却变了。
3. [视觉问答：模型读的是哪一行？](../03-multimodal-learning/vision-to-language.md#timetable-answer) 只把末班时间从 22:40 改成 23:10，首班不动。什么情况下，模型才应该换答案？

想换个角度，可以比较 [CLIP 和 SigLIP 的训练目标](../03-multimodal-learning/siglip.md)，或看 [Q-Former 怎样用少量向量读图](../03-multimodal-learning/blip-and-q-former.md)。如果你关心的是三维空间或动作，从[相机几何](../13-embodied/perception/camera-geometry.md)或[机器人学习](../13-embodied/robot-learning/README.md)开始即可。

<!-- widget:topic-index -->
