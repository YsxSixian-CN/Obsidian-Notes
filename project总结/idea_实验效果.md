

| 实验序号  | latent训练回填 | latent推理使用 | AR  | 效果  |
| ----- | ---------- | ---------- | --- | --- |
| 1     | √          | ×          | ×   |     |
| 2     | √          | √          | ×   |     |
| 3     | ×          | ×          | ×   |     |
| 5（基线） |            |            |     |     |
#### 实验序号1
训练使用latent，回填至VLM作为辅助图像进行下一步输出，推理不使用latent（这个实现起来有问题，因为在训练的cot当中如果使用了latent start和end的起止符并让模型训练的模式就是在产生起止符之后先生成latent再塞回去的话，推理的时候就需要再重新塞回去，如果不输入到vlm，准确率极差（10%-20%），如果输入的是高斯噪声或者数值呢？其实之前已经有很多诊断实验的文章（What's Holding Back Latent Visual Reasoning/Imagination Helps Visual Reasoning, But Not Yet in Latent Space）已经做过了）
8latent输出非自回归，一次性输出


#### ==实验序号2==
训练使用latent，回填至VLM作为辅助图像进行下一步输出，推理使用latent并进行回填，
8latent输出非自回归，一次性输出
34.46%

#### ==实验序号3==
训练只进行预测latent，推理不使用latent，
8latent输出非自回归，一次性输出
35.15%
#### 实验序号5
基线，不进行任何的训练，直接测试，关闭thinking模式
20.54%


实验过程纠正
![[photo/idea_实验效果/4ebc2241fd99f60b5ee25529755e9db6.png]]![[photo/idea_实验效果/Pasted image 20261120172644.png]]![[photo/idea_实验效果/Pasted image 20261120172703.png]]![[photo/idea_实验效果/Pasted image 20261120172711.png]]![[photo/idea_实验效果/Pasted image 20261120172726.png]]![[photo/idea_实验效果/Pasted image 20261120172915.png]]![[photo/idea_实验效果/Pasted image 20261120173121.png]]

34.38%