# Multimodal and embodied

[中文](multimodal.md) · **English**

**It’s Saturday night. You ask your photo assistant, “When’s the last train?”** It finds the weekend timetable and gets the time right: 22:40. Would it still get it right if the last train weren’t on the bottom row?

[Try it with the timetable](../03-multimodal-learning/vit.en.md#timetable-case). The first three steps take you from a pixel to an answer. The next three cover training and testing. Or start with any of these notes:

1. [ViT: where does a pixel go?](../03-multimodal-learning/vit.en.md#timetable-patches) A 224 × 224 image has 196 patches in this example. Trace one pixel in the departure time to its place in the sequence.
2. [CLIP: which photo is the timetable?](../03-multimodal-learning/clip.en.md#timetable-match) Rank the timetable against a route map. Add a weekday timetable and see why the weekend photo's share changes even though the photo hasn't.
3. [Visual question answering: which row did the model read?](../03-multimodal-learning/vision-to-language.en.md#timetable-answer) Change the last departure from 22:40 to 23:10 but leave the first train alone. Which answer should change?

For a closer look at training, [compare CLIP's loss with SigLIP's](../03-multimodal-learning/siglip.en.md). For a different way of passing visual features to a language model, try [Q-Former](../03-multimodal-learning/blip-and-q-former.en.md). Interested in space or movement instead? Start with [camera geometry](../13-embodied/perception/camera-geometry.en.md) or [robot learning](../13-embodied/robot-learning/README.en.md).

<!-- widget:topic-index -->
